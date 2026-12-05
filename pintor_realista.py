import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance


class PintorRealista:
    """
    Motor de Pintura Ultra-Realista Multiescala com Auto-Visão Direcionada:
    - Elimina o aspecto de 'bolinhas/carimbos' usando pinceladas alongadas orientadas
      pelo fluxo real de luz/borda e transições contínuas (blending).
    - Integra suavemente o assunto ao ambiente sem bordas quadradas artificiais.
    - Usa o mapa espacial de erro da Auto-Visão do CerebroIA para concentrar
      micro-pinceladas de alta precisão (1px-2px) nas áreas de maior detalhe.
    """

    def __init__(self, largura: int = 1024, altura: int = 768):
        self.W = largura
        self.H = altura

    def _escolher_paleta_realista(self, params: np.ndarray, dados_visuais: dict = None):
        if dados_visuais and "cor_media_rgb" in dados_visuais:
            cor_v = np.asarray(dados_visuais["cor_media_rgb"], dtype=np.float64)
            base = np.clip(cor_v * 0.82 + 18.0, 18.0, 210.0)
            luz = np.clip(base * 1.48 + 32.0, 65.0, 255.0)
            sombra = np.clip(base * 0.32, 6.0, 85.0)
            return {
                "ceu_topo": np.clip(luz * 0.58 + np.array([18.0, 28.0, 44.0]), 15.0, 215.0),
                "ceu_baixo": np.clip(sombra * 0.75 + np.array([6.0, 10.0, 16.0]), 4.0, 72.0),
                "base": base,
                "luz": luz,
                "sombra": sombra,
            }

        pesos_cor = params[40:46]
        idx_dominante = int(np.argmax(pesos_cor)) if len(pesos_cor) >= 6 else 0
        paletas = {
            0: {"ceu_topo": np.array([35.0, 105.0, 155.0]), "ceu_baixo": np.array([10.0, 32.0, 58.0]), "base": np.array([48.0, 74.0, 102.0]), "luz": np.array([155.0, 205.0, 235.0]), "sombra": np.array([14.0, 24.0, 38.0])},
            1: {"ceu_topo": np.array([95.0, 155.0, 195.0]), "ceu_baixo": np.array([32.0, 68.0, 48.0]), "base": np.array([58.0, 112.0, 64.0]), "luz": np.array([185.0, 225.0, 155.0]), "sombra": np.array([18.0, 38.0, 24.0])},
            2: {"ceu_topo": np.array([185.0, 95.0, 55.0]), "ceu_baixo": np.array([45.0, 22.0, 32.0]), "base": np.array([165.0, 58.0, 46.0]), "luz": np.array([250.0, 205.0, 125.0]), "sombra": np.array([48.0, 16.0, 22.0])},
            3: {"ceu_topo": np.array([125.0, 145.0, 165.0]), "ceu_baixo": np.array([58.0, 46.0, 36.0]), "base": np.array([118.0, 84.0, 56.0]), "luz": np.array([218.0, 188.0, 148.0]), "sombra": np.array([34.0, 24.0, 18.0])},
            4: {"ceu_topo": np.array([130.0, 175.0, 215.0]), "ceu_baixo": np.array([45.0, 75.0, 105.0]), "base": np.array([185.0, 205.0, 222.0]), "luz": np.array([245.0, 250.0, 255.0]), "sombra": np.array([68.0, 92.0, 118.0])},
            5: {"ceu_topo": np.array([65.0, 75.0, 95.0]), "ceu_baixo": np.array([12.0, 14.0, 20.0]), "base": np.array([52.0, 58.0, 68.0]), "luz": np.array([210.0, 215.0, 225.0]), "sombra": np.array([10.0, 12.0, 16.0])},
        }
        return paletas[idx_dominante]

    def _desenhar_fundo_realista(self, img: Image.Image, paleta: dict, luz_intensidade: float):
        W, H = self.W, self.H
        y = np.linspace(0, 1, H)[:, None, None]
        x = np.linspace(0, 1, W)[None, :, None]

        topo = paleta["ceu_topo"][None, None, :]
        baixo = paleta["ceu_baixo"][None, None, :]

        grad = topo * (1.0 - (y ** 0.85)) + baixo * (y ** 0.85)
        halo_luz = np.exp(-((x - 0.25) ** 2 + (y - 0.20) ** 2) / 0.32)
        grad = grad + paleta["luz"][None, None, :] * halo_luz * (0.22 * luz_intensidade)

        vinheta = 1.0 - 0.38 * (((x - 0.5) * 1.35) ** 2 + ((y - 0.5) * 1.35) ** 2)
        vinheta = np.clip(vinheta, 0.50, 1.05)
        grad = np.broadcast_to(grad * vinheta, (H, W, 3)).copy()

        arr = np.clip(grad, 0, 255).astype(np.uint8)
        bg = Image.fromarray(arr, mode="RGB").filter(ImageFilter.GaussianBlur(radius=3.0))
        img.paste(bg)

    def _calcular_campo_orientacao(self, ref_gray_arr: np.ndarray):
        """
        Calcula o ângulo tangente aos contornos reais da imagem (estrutura tensorial simples),
        para que cada pincelada acompanhe a anatomia/forma do objeto em vez de ângulos aleatórios.
        """
        gy, gx = np.gradient(ref_gray_arr)
        angulos = np.arctan2(gy, gx) + (math.pi * 0.5)
        magnitude = np.hypot(gx, gy)
        return angulos, magnitude

    def _pinceladas_direcionais_escala(
        self,
        ref_pil: Image.Image,
        mapa_bordas: np.ndarray,
        area_box: tuple,
        num_tracos: int,
        comp_min: float,
        comp_max: float,
        largura_px: int,
        alfa_base: int,
        seed: int,
        mapa_prioridade: np.ndarray = None,
        blur_suave: float = 0.0,
    ) -> Image.Image:
        """
        Renderiza uma camada de pinceladas alongadas, orientadas pela direção real
        dos contornos da referência e amostradas nas regiões de maior erro/detalhe.
        """
        W, H = self.W, self.H
        x0, y0, area_w, area_h = area_box
        camada = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(camada)
        rng = np.random.default_rng(seed)

        gh, gw = 256, 256
        ref_256 = ref_pil.resize((gw, gh), Image.Resampling.LANCZOS)
        arr_rgb = np.asarray(ref_256, dtype=np.float32)
        arr_gray = np.asarray(ref_256.convert("L"), dtype=np.float32) / 255.0

        angulos, magnitude = self._calcular_campo_orientacao(arr_gray)
        bordas_256 = np.asarray(
            Image.fromarray(np.clip(mapa_bordas * 255, 0, 255).astype(np.uint8)).resize((gw, gh)),
            dtype=np.float32,
        ) / 255.0

        if mapa_prioridade is not None:
            prio_256 = np.asarray(
                Image.fromarray(np.clip(mapa_prioridade * 255, 0, 255).astype(np.uint8)).resize((gw, gh)),
                dtype=np.float32,
            ) / 255.0
            pesos = (0.15 + 0.45 * bordas_256 + 0.85 * prio_256).flatten()
        else:
            pesos = (0.25 + 0.75 * bordas_256).flatten()

        # Suaviza levemente as bordas externas da área de pintura (feathering orgânico)
        yy, xx = np.mgrid[0:gh, 0:gw]
        dist_centro = ((xx - gw * 0.5) / (gw * 0.52)) ** 2 + ((yy - gh * 0.5) / (gh * 0.52)) ** 2
        mascara_organica = np.clip(1.18 - dist_centro * 0.65, 0.08, 1.0)
        pesos = pesos * mascara_organica.flatten()
        pesos /= pesos.sum()

        indices = rng.choice(gh * gw, size=num_tracos, replace=True, p=pesos)

        for idx in indices:
            r_idx = idx // gw
            c_idx = idx % gw

            sx = x0 + (c_idx / gw) * area_w
            sy = y0 + (r_idx / gh) * area_h

            b_val = float(bordas_256[r_idx, c_idx])
            ang = float(angulos[r_idx, c_idx]) + rng.normal(0, 0.08)

            # Em regiões de borda nítida, o traço fica mais curto e preciso; em áreas lisas, mais longo e fluido
            fator_borda = 1.0 - 0.55 * min(1.0, b_val * 2.2)
            comp = comp_min + (comp_max - comp_min) * fator_borda * rng.uniform(0.7, 1.15)

            dx = math.cos(ang) * comp * 0.5
            dy = math.sin(ang) * comp * 0.5

            # Ponto intermediário levemente curvo para naturalidade orgânica
            mx = sx + rng.normal(0, comp * 0.06)
            my = sy + rng.normal(0, comp * 0.06)

            cor_px = tuple(int(v) for v in arr_rgb[r_idx, c_idx])
            fade_borda = float(mascara_organica[r_idx, c_idx])
            alfa = int(np.clip(alfa_base * fade_borda * (0.75 + 0.45 * b_val), 25, 245))

            draw.line([(sx - dx, sy - dy), (mx, my), (sx + dx, sy + dy)], fill=(*cor_px, alfa), width=largura_px)

        if blur_suave > 0:
            camada = camada.filter(ImageFilter.GaussianBlur(radius=blur_suave))
        return camada

    def desenhar_tema_realista(
        self,
        tema: str,
        params: np.ndarray,
        pasta_saida: str = "desenhos_gerados",
        dados_visuais: dict = None,
        cerebro=None,
    ) -> str:
        os.makedirs(pasta_saida, exist_ok=True)
        W, H = self.W, self.H
        img = Image.new("RGB", (W, H), (20, 30, 45))

        luz = float(np.mean(params[16:21]))
        suavidade = float(np.mean(params[21:26]))
        volume = float(np.mean(params[31:36]))

        paleta = self._escolher_paleta_realista(params, dados_visuais=dados_visuais)
        self._desenhar_fundo_realista(img, paleta, luz)

        ref_pil = dados_visuais.get("imagem_referencia_pil") if dados_visuais else None
        mapa_bordas = dados_visuais.get("mapa_bordas") if dados_visuais else None

        # Ajusta proporção da área de pintura conforme a proporção real da imagem vista
        if ref_pil is not None:
            aspect = ref_pil.width / max(1, ref_pil.height)
            area_h = H * 0.72
            area_w = min(W * 0.76, area_h * aspect)
        else:
            area_w = W * 0.62
            area_h = H * 0.68

        cx, cy = W * 0.5, H * 0.50
        x0, y0 = cx - area_w * 0.5, cy - area_h * 0.5
        area_box = (x0, y0, area_w, area_h)

        # Sombra ambiente suave atrás do assunto
        sombra_base = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_sb = ImageDraw.Draw(sombra_base)
        draw_sb.ellipse(
            [cx - area_w * 0.48, cy - area_h * 0.45, cx + area_w * 0.48, cy + area_h * 0.50],
            fill=(*tuple(int(c) for c in paleta["sombra"]), int(125 + 45 * volume)),
        )
        sombra_base = sombra_base.filter(ImageFilter.GaussianBlur(radius=24 + 10 * suavidade))
        img_rgba = Image.alpha_composite(img.convert("RGBA"), sombra_base)

        seed_base = abs(hash(tema.lower())) % 10000

        if ref_pil is not None and mapa_bordas is not None:
            # ESTÁGIO 1: Subpintura (Underpainting) — blocos contínuos suaves com bordas dissolvidas
            sub = ref_pil.resize((int(area_w), int(area_h)), Image.Resampling.BICUBIC).filter(
                ImageFilter.GaussianBlur(radius=10.0)
            )
            # Máscara elíptica suave para fundir a subpintura ao fundo sem borda quadrada!
            mask_sub = Image.new("L", (int(area_w), int(area_h)), 0)
            draw_ms = ImageDraw.Draw(mask_sub)
            draw_ms.ellipse(
                [area_w * 0.04, area_h * 0.04, area_w * 0.96, area_h * 0.96],
                fill=220,
            )
            mask_sub = mask_sub.filter(ImageFilter.GaussianBlur(radius=26))
            camada_sub = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            camada_sub.paste(sub.convert("RGBA"), (int(x0), int(y0)), mask_sub)
            img_rgba = Image.alpha_composite(img_rgba, camada_sub)

            # ESTÁGIO 2: Pinceladas médias direcionais para construir volume, luz e sombra (sem bolinhas!)
            camada_media = self._pinceladas_direcionais_escala(
                ref_pil=ref_pil,
                mapa_bordas=mapa_bordas,
                area_box=area_box,
                num_tracos=2600,
                comp_min=12.0,
                comp_max=34.0,
                largura_px=5,
                alfa_base=115,
                seed=seed_base + 11,
                blur_suave=1.2,
            )
            img_rgba = Image.alpha_composite(img_rgba, camada_media)

            # ESTÁGIO 3: Pinceladas finas de definição estrutural
            camada_fina = self._pinceladas_direcionais_escala(
                ref_pil=ref_pil,
                mapa_bordas=mapa_bordas,
                area_box=area_box,
                num_tracos=3400,
                comp_min=5.0,
                comp_max=15.0,
                largura_px=2,
                alfa_base=155,
                seed=seed_base + 22,
                blur_suave=0.0,
            )
            img_rgba = Image.alpha_composite(img_rgba, camada_fina)

            # ESTÁGIO 4: Auto-Visão em Alta Definição + Micro-detalhamento onde o erro espacial for maior!
            if cerebro is not None and hasattr(cerebro, "ver_e_avaliar_proprio_desenho"):
                # Recorta apenas a região do desenho para a IA inspecionar com precisão
                recorte_atual = img_rgba.convert("RGB").crop((int(x0), int(y0), int(x0 + area_w), int(y0 + area_h)))
                aval_1 = cerebro.ver_e_avaliar_proprio_desenho(
                    desenho_pil=recorte_atual,
                    imagem_referencia_pil=ref_pil,
                    tema=tema,
                    etapa="estagio_3_estrutural",
                    retornar_mapa_erro=True,
                )
                print(
                    f"  -> [Auto-Visão IA] Inspeção estrutural: similaridade={aval_1.get('similaridade_visual_pct')}% "
                    f"| erro_cor={aval_1.get('mae_cor')} | erro_bordas={aval_1.get('erro_bordas')}"
                )

                mapa_erro = aval_1.get("mapa_erro_espacial")
                # Aplica 4.200 micro-pinceladas de 1px-2px guiadas diretamente pelo mapa de erro espacial
                camada_micro = self._pinceladas_direcionais_escala(
                    ref_pil=ref_pil,
                    mapa_bordas=mapa_bordas,
                    area_box=area_box,
                    num_tracos=4200,
                    comp_min=2.5,
                    comp_max=8.0,
                    largura_px=1,
                    alfa_base=185,
                    seed=seed_base + 33,
                    mapa_prioridade=mapa_erro,
                    blur_suave=0.0,
                )
                img_rgba = Image.alpha_composite(img_rgba, camada_micro)

                recorte_final = img_rgba.convert("RGB").crop((int(x0), int(y0), int(x0 + area_w), int(y0 + area_h)))
                aval_2 = cerebro.ver_e_avaliar_proprio_desenho(
                    desenho_pil=recorte_final,
                    imagem_referencia_pil=ref_pil,
                    tema=tema,
                    etapa="estagio_4_ultra_realista",
                )
                print(
                    f"  -> [Auto-Visão IA] Após micro-detalhamento: similaridade={aval_2.get('similaridade_visual_pct')}% "
                    f"| erro_cor={aval_2.get('mae_cor')} | erro_bordas={aval_2.get('erro_bordas')}"
                )

        # Acabamento fotográfico sutil de nitidez e contraste
        final_rgb = img_rgba.convert("RGB")
        final_rgb = ImageEnhance.Sharpness(final_rgb).enhance(1.18)
        final_rgb = ImageEnhance.Contrast(final_rgb).enhance(1.06)

        nome_seguro = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in tema.strip().lower())[:40] or "desenho"
        caminho_arquivo = os.path.join(pasta_saida, f"realista_{nome_seguro}.png")
        final_rgb.save(caminho_arquivo, quality=96)
        print(f"[PINTOR ULTRA-REALISTA] Obra '{tema}' finalizada e salva em: {caminho_arquivo}")
        return caminho_arquivo
