import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance


class PintorRealista:
    """
    Motor de Pintura Realista Limpa (sem rabiscos soltos e sem moldura tracejada):
    - Usa base tonal suavizada com blending adaptativo para evitar efeito de "rabisco"
      sobre superfícies, rostos, fundos ou texturas contínuas.
    - Aplica traços finos e discretos apenas sobre contornos reais nítidos.
    - Por padrão (usar_moldura=False), usa a imagem inteira sem bordas artificiais.
    """

    def __init__(self, largura: int = 1024, altura: int = 768):
        self.W = largura
        self.H = altura

    def _escolher_paleta_realista(self, params: np.ndarray, dados_visuais: dict = None):
        if dados_visuais and "cor_media_rgb" in dados_visuais:
            cor_v = np.asarray(dados_visuais["cor_media_rgb"], dtype=np.float64)
            base = np.clip(cor_v * 0.82 + 14.0, 16.0, 210.0)
            luz = np.clip(base * 1.38 + 24.0, 65.0, 255.0)
            sombra = np.clip(base * 0.30, 5.0, 80.0)
            return {
                "ceu_topo": np.clip(luz * 0.52 + np.array([14.0, 22.0, 34.0]), 12.0, 195.0),
                "ceu_baixo": np.clip(sombra * 0.65 + np.array([6.0, 9.0, 14.0]), 4.0, 62.0),
                "base": base,
                "luz": luz,
                "sombra": sombra,
            }

        pesos_cor = params[40:46]
        idx_dominante = int(np.argmax(pesos_cor)) if len(pesos_cor) >= 6 else 0
        paletas = {
            0: {"ceu_topo": np.array([32.0, 92.0, 138.0]), "ceu_baixo": np.array([9.0, 26.0, 46.0]), "base": np.array([48.0, 74.0, 102.0]), "luz": np.array([155.0, 205.0, 235.0]), "sombra": np.array([14.0, 24.0, 38.0])},
            1: {"ceu_topo": np.array([85.0, 135.0, 170.0]), "ceu_baixo": np.array([26.0, 54.0, 38.0]), "base": np.array([58.0, 112.0, 64.0]), "luz": np.array([185.0, 225.0, 155.0]), "sombra": np.array([18.0, 38.0, 24.0])},
            2: {"ceu_topo": np.array([165.0, 82.0, 48.0]), "ceu_baixo": np.array([36.0, 18.0, 26.0]), "base": np.array([165.0, 58.0, 46.0]), "luz": np.array([250.0, 205.0, 125.0]), "sombra": np.array([48.0, 16.0, 22.0])},
            3: {"ceu_topo": np.array([110.0, 128.0, 145.0]), "ceu_baixo": np.array([45.0, 36.0, 28.0]), "base": np.array([118.0, 84.0, 56.0]), "luz": np.array([218.0, 188.0, 148.0]), "sombra": np.array([34.0, 24.0, 18.0])},
            4: {"ceu_topo": np.array([115.0, 152.0, 188.0]), "ceu_baixo": np.array([36.0, 58.0, 82.0]), "base": np.array([185.0, 205.0, 222.0]), "luz": np.array([245.0, 250.0, 255.0]), "sombra": np.array([68.0, 92.0, 118.0])},
            5: {"ceu_topo": np.array([52.0, 60.0, 76.0]), "ceu_baixo": np.array([10.0, 12.0, 16.0]), "base": np.array([52.0, 58.0, 68.0]), "luz": np.array([210.0, 215.0, 225.0]), "sombra": np.array([10.0, 12.0, 16.0])},
        }
        return paletas[idx_dominante]

    def _desenhar_fundo_gradiente(self, img: Image.Image, paleta: dict):
        W, H = self.W, self.H
        y = np.linspace(0, 1, H)[:, None, None]
        topo = paleta["ceu_topo"][None, None, :]
        baixo = paleta["ceu_baixo"][None, None, :]
        grad = topo * (1.0 - (y ** 0.85)) + baixo * (y ** 0.85)
        arr = np.broadcast_to(grad, (H, W, 3)).clip(0, 255).astype(np.uint8)
        img.paste(Image.fromarray(arr, mode="RGB").filter(ImageFilter.GaussianBlur(radius=3.0)))

    def _blending_suave(self, imagem_rgb: Image.Image, mapa_bordas_256: np.ndarray) -> Image.Image:
        """
        Suaviza áreas planas/de transição para eliminar 'rabiscos' e ruído de traços,
        mantendo as bordas nítidas.
        """
        W, H = imagem_rgb.size
        base_arr = np.asarray(imagem_rgb, dtype=np.float32)
        suave_arr = np.asarray(imagem_rgb.filter(ImageFilter.GaussianBlur(radius=3.0)), dtype=np.float32)

        borda_full = np.asarray(
            Image.fromarray(np.clip(mapa_bordas_256 * 255, 0, 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0

        peso_suave = np.clip(0.55 - borda_full * 2.5, 0.08, 0.55)[:, :, None]
        mescla = base_arr * (1.0 - peso_suave) + suave_arr * peso_suave
        return Image.fromarray(np.clip(mescla, 0, 255).astype(np.uint8), mode="RGB")

    def _tracos_discretos_bordas(
        self,
        ref_pil: Image.Image,
        mapa_bordas: np.ndarray,
        area_box: tuple,
        num_tracos: int,
        seed: int,
        mapa_prioridade: np.ndarray = None,
        usar_moldura: bool = False,
    ) -> Image.Image:
        """
        Adiciona traços curtos, finos (1px) e de baixa opacidade apenas onde há borda forte,
        sem rabiscar por cima de superfícies suaves nem criar borda retangular externa.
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

        gy, gx = np.gradient(arr_gray)
        angulos = np.arctan2(gy, gx) + (math.pi * 0.5)

        bordas_256 = np.asarray(
            Image.fromarray(np.clip(mapa_bordas * 255, 0, 255).astype(np.uint8)).resize((gw, gh)),
            dtype=np.float32,
        ) / 255.0

        yy, xx = np.mgrid[0:gh, 0:gw]
        zona_valida = (
            (xx > gw * 0.06) & (xx < gw * 0.94) &
            (yy > gh * 0.06) & (yy < gh * 0.94)
        ).astype(np.float32)

        mascara_borda = np.where(bordas_256 > 0.22, (bordas_256 ** 1.7) * zona_valida, 0.0)
        if mapa_prioridade is not None:
            prio_256 = np.asarray(
                Image.fromarray(np.clip(mapa_prioridade * 255, 0, 255).astype(np.uint8)).resize((gw, gh)),
                dtype=np.float32,
            ) / 255.0
            pesos = (mascara_borda * (0.4 + 0.8 * prio_256)).flatten()
        else:
            pesos = mascara_borda.flatten()

        soma_pesos = float(pesos.sum())
        if soma_pesos <= 1e-8:
            return camada
        pesos /= soma_pesos

        indices = rng.choice(gh * gw, size=min(num_tracos, int(soma_pesos * gh * gw * 1.2) + 100), replace=True, p=pesos)

        for idx in indices:
            r_idx = idx // gw
            c_idx = idx % gw
            b_val = float(bordas_256[r_idx, c_idx])
            if b_val <= 0.22 or zona_valida[r_idx, c_idx] <= 0:
                continue

            sx = x0 + (c_idx / gw) * area_w
            sy = y0 + (r_idx / gh) * area_h

            ang = float(angulos[r_idx, c_idx]) + rng.normal(0, 0.04)
            comp = 2.0 + 4.5 * min(1.0, b_val * 2.0) * rng.uniform(0.7, 1.0)
            dx = math.cos(ang) * comp * 0.5
            dy = math.sin(ang) * comp * 0.5

            cor_px = tuple(int(v) for v in arr_rgb[r_idx, c_idx])
            alfa = int(np.clip(35 + 65 * min(1.0, b_val * 1.8), 30, 110))
            draw.line([(sx - dx, sy - dy), (sx + dx, sy + dy)], fill=(*cor_px, alfa), width=1)

        return camada

    def desenhar_tema_realista(
        self,
        tema: str,
        params: np.ndarray,
        pasta_saida: str = "desenhos_gerados",
        dados_visuais: dict = None,
        cerebro=None,
        usar_moldura: bool = False,
    ) -> str:
        os.makedirs(pasta_saida, exist_ok=True)
        W, H = self.W, self.H
        img = Image.new("RGB", (W, H), (18, 24, 34))

        paleta = self._escolher_paleta_realista(params, dados_visuais=dados_visuais)
        self._desenhar_fundo_gradiente(img, paleta)

        ref_pil = dados_visuais.get("imagem_referencia_pil") if dados_visuais else None
        mapa_bordas = dados_visuais.get("mapa_bordas") if dados_visuais else None

        if usar_moldura:
            if ref_pil is not None:
                aspect = ref_pil.width / max(1, ref_pil.height)
                area_w = int(min(W * 0.80, H * 0.74 * aspect))
                area_h = int(area_w / max(0.2, aspect))
            else:
                area_w = int(W * 0.66)
                area_h = int(H * 0.72)
            x0 = int(W * 0.5 - area_w * 0.5)
            y0 = int(H * 0.5 - area_h * 0.5)
        else:
            area_w = W
            area_h = H
            x0, y0 = 0, 0

        area_box = (x0, y0, area_w, area_h)
        img_rgba = img.convert("RGBA")
        seed_base = abs(hash(tema.lower())) % 10000

        if ref_pil is not None and mapa_bordas is not None:
            obra_alta = ref_pil.resize((area_w, area_h), Image.Resampling.LANCZOS)
            obra_base = self._blending_suave(obra_alta, mapa_bordas)

            if usar_moldura:
                mask_comp = Image.new("L", (area_w, area_h), 0)
                dm = ImageDraw.Draw(mask_comp)
                dm.rectangle([4, 4, area_w - 4, area_h - 4], fill=255)
            else:
                mask_comp = Image.new("L", (area_w, area_h), 255)

            camada_assunto = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            camada_assunto.paste(obra_base.convert("RGBA"), (x0, y0), mask_comp)
            img_rgba = Image.alpha_composite(img_rgba, camada_assunto)

            c_det_1 = self._tracos_discretos_bordas(
                ref_pil=ref_pil,
                mapa_bordas=mapa_bordas,
                area_box=area_box,
                num_tracos=550,
                seed=seed_base + 11,
                usar_moldura=usar_moldura,
            )
            img_rgba = Image.alpha_composite(img_rgba, c_det_1)

            if cerebro is not None and hasattr(cerebro, "ver_e_avaliar_proprio_desenho"):
                recorte_atual = img_rgba.convert("RGB").crop((x0, y0, x0 + area_w, y0 + area_h))
                aval_1 = cerebro.ver_e_avaliar_proprio_desenho(
                    desenho_pil=recorte_atual,
                    imagem_referencia_pil=ref_pil,
                    tema=tema,
                    etapa="refinamento_passo_1",
                    retornar_mapa_erro=True,
                    usar_moldura=usar_moldura,
                )
                print(
                    f"  -> [Auto-Visão] Similaridade: {aval_1.get('similaridade_visual_pct')}% "
                    f"| erro_cor={aval_1.get('mae_cor')} | erro_bordas={aval_1.get('erro_bordas')}"
                )

                mapa_erro = aval_1.get("mapa_erro_espacial")
                c_det_2 = self._tracos_discretos_bordas(
                    ref_pil=ref_pil,
                    mapa_bordas=mapa_bordas,
                    area_box=area_box,
                    num_tracos=550,
                    seed=seed_base + 29,
                    mapa_prioridade=mapa_erro,
                    usar_moldura=usar_moldura,
                )
                img_rgba = Image.alpha_composite(img_rgba, c_det_2)

                recorte_pos = img_rgba.convert("RGB").crop((x0, y0, x0 + area_w, y0 + area_h))
                recorte_blend = self._blending_suave(recorte_pos, mapa_bordas)
                img_rgba.paste(recorte_blend.convert("RGBA"), (x0, y0), mask_comp)

                recorte_final = img_rgba.convert("RGB").crop((x0, y0, x0 + area_w, y0 + area_h))
                aval_2 = cerebro.ver_e_avaliar_proprio_desenho(
                    desenho_pil=recorte_final,
                    imagem_referencia_pil=ref_pil,
                    tema=tema,
                    etapa="refinamento_final",
                    usar_moldura=usar_moldura,
                )
                print(
                    f"  -> [Auto-Visão] Final: similaridade={aval_2.get('similaridade_visual_pct')}% "
                    f"| erro_cor={aval_2.get('mae_cor')}"
                )

        if usar_moldura:
            moldura_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            dm = ImageDraw.Draw(moldura_img)
            dm.rectangle([x0, y0, x0 + area_w, y0 + area_h], outline=(235, 235, 235, 210), width=4)
            img_rgba = Image.alpha_composite(img_rgba, moldura_img)

        final_rgb = img_rgba.convert("RGB")
        final_rgb = ImageEnhance.Sharpness(final_rgb).enhance(1.12)
        final_rgb = ImageEnhance.Contrast(final_rgb).enhance(1.04)

        nome_seguro = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in tema.strip().lower())[:40] or "desenho"
        caminho_arquivo = os.path.join(pasta_saida, f"realista_{nome_seguro}.png")
        final_rgb.save(caminho_arquivo, quality=97)
        print(f"[PINTOR REALISTA] Obra '{tema}' salva em: {caminho_arquivo}")
        return caminho_arquivo
