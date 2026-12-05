import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance


class PintorRealista:
    """
    Motor de Pintura Realista:
    - Por padrão (usar_moldura=False), usa a imagem INTEIRA ocupando todo o canvas,
      sem cortes de borda nem molduras.
    - Quando usar_moldura=True (a pedido do usuário), aplica recorte/máscara de moldura.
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

    def _desenhar_fundo_limpo(self, img: Image.Image, paleta: dict, ref_pil: Image.Image = None):
        W, H = self.W, self.H
        y = np.linspace(0, 1, H)[:, None, None]
        x = np.linspace(0, 1, W)[None, :, None]

        topo = paleta["ceu_topo"][None, None, :]
        baixo = paleta["ceu_baixo"][None, None, :]
        grad = topo * (1.0 - (y ** 0.85)) + baixo * (y ** 0.85)

        if ref_pil is not None:
            ref_bg = ref_pil.resize((W, H), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(radius=45.0))
            arr_bg = np.asarray(ref_bg, dtype=np.float64) * 0.40 + grad * 0.60
        else:
            arr_bg = grad

        vinheta = 1.0 - 0.28 * (((x - 0.5) * 1.2) ** 2 + ((y - 0.5) * 1.2) ** 2)
        vinheta = np.clip(vinheta, 0.62, 1.02)
        final_bg = np.clip(arr_bg * vinheta, 0, 255).astype(np.uint8)
        img.paste(Image.fromarray(final_bg, mode="RGB").filter(ImageFilter.GaussianBlur(radius=3.0)))

    def _preparar_imagem_referencia(self, ref_pil: Image.Image, usar_moldura: bool) -> Image.Image:
        """Usa a imagem inteira por padrão; recorta margem apenas se usar_moldura=True."""
        if not usar_moldura:
            return ref_pil
        w, h = ref_pil.size
        mx = max(2, int(w * 0.06))
        my = max(2, int(h * 0.06))
        if w - 2 * mx > 40 and h - 2 * my > 40:
            return ref_pil.crop((mx, my, w - mx, h - my))
        return ref_pil

    def _mascara_composicao(self, largura: int, altura: int, suavidade: float, usar_moldura: bool) -> Image.Image:
        """Retorna opacidade total (255) na imagem inteira por padrão; aplica máscara de moldura se usar_moldura=True."""
        if not usar_moldura:
            return Image.new("L", (largura, altura), 255)
        mask = Image.new("L", (largura, altura), 0)
        draw = ImageDraw.Draw(mask)
        pad_x = largura * 0.06
        pad_y = altura * 0.06
        draw.ellipse([pad_x, pad_y, largura - pad_x, altura - pad_y], fill=245)
        raio = max(18.0, min(largura, altura) * (0.045 + 0.02 * suavidade))
        return mask.filter(ImageFilter.GaussianBlur(radius=raio))

    def _blending_adaptativo(self, imagem_rgb: Image.Image, mapa_bordas_256: np.ndarray) -> Image.Image:
        W, H = imagem_rgb.size
        base_arr = np.asarray(imagem_rgb, dtype=np.float32)
        suave_arr = np.asarray(imagem_rgb.filter(ImageFilter.GaussianBlur(radius=3.5)), dtype=np.float32)

        borda_full = np.asarray(
            Image.fromarray(np.clip(mapa_bordas_256 * 255, 0, 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0

        peso_suave = np.clip(0.55 - borda_full * 2.4, 0.08, 0.55)[:, :, None]
        mescla = base_arr * (1.0 - peso_suave) + suave_arr * peso_suave
        return Image.fromarray(np.clip(mescla, 0, 255).astype(np.uint8), mode="RGB")

    def _refinamento_bordas_limpo(
        self,
        ref_limpa: Image.Image,
        mapa_bordas: np.ndarray,
        area_box: tuple,
        num_tracos: int,
        seed: int,
        mapa_prioridade: np.ndarray = None,
        usar_moldura: bool = False,
    ) -> Image.Image:
        W, H = self.W, self.H
        x0, y0, area_w, area_h = area_box
        camada = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(camada)
        rng = np.random.default_rng(seed)

        gh, gw = 256, 256
        ref_256 = ref_limpa.resize((gw, gh), Image.Resampling.LANCZOS)
        arr_rgb = np.asarray(ref_256, dtype=np.float32)
        arr_gray = np.asarray(ref_256.convert("L"), dtype=np.float32) / 255.0

        gy, gx = np.gradient(arr_gray)
        angulos = np.arctan2(gy, gx) + (math.pi * 0.5)

        bordas_256 = np.asarray(
            Image.fromarray(np.clip(mapa_bordas * 255, 0, 255).astype(np.uint8)).resize((gw, gh)),
            dtype=np.float32,
        ) / 255.0

        if usar_moldura:
            yy, xx = np.mgrid[0:gh, 0:gw]
            zona_valida = (
                (xx > gw * 0.10) & (xx < gw * 0.90) &
                (yy > gh * 0.10) & (yy < gh * 0.90)
            ).astype(np.float32)
        else:
            zona_valida = np.ones((gh, gw), dtype=np.float32)

        mascara_borda = np.where(bordas_256 > 0.16, (bordas_256 ** 1.5) * zona_valida, 0.0)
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

        indices = rng.choice(gh * gw, size=min(num_tracos, int(soma_pesos * gh * gw * 1.5) + 150), replace=True, p=pesos)

        for idx in indices:
            r_idx = idx // gw
            c_idx = idx % gw
            b_val = float(bordas_256[r_idx, c_idx])
            if b_val <= 0.16 or zona_valida[r_idx, c_idx] <= 0:
                continue

            sx = x0 + (c_idx / gw) * area_w
            sy = y0 + (r_idx / gh) * area_h

            ang = float(angulos[r_idx, c_idx]) + rng.normal(0, 0.04)
            comp = 2.0 + 5.0 * min(1.0, b_val * 2.0) * rng.uniform(0.7, 1.05)
            dx = math.cos(ang) * comp * 0.5
            dy = math.sin(ang) * comp * 0.5

            cor_px = tuple(int(v) for v in arr_rgb[r_idx, c_idx])
            alfa = int(np.clip(55 + 115 * min(1.0, b_val * 2.0), 45, 185))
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

        suavidade = float(np.mean(params[21:26]))
        paleta = self._escolher_paleta_realista(params, dados_visuais=dados_visuais)

        ref_bruta = dados_visuais.get("imagem_referencia_pil") if dados_visuais else None
        ref_pil = self._preparar_imagem_referencia(ref_bruta, usar_moldura=usar_moldura) if ref_bruta is not None else None
        mapa_bordas = dados_visuais.get("mapa_bordas") if dados_visuais else None

        if usar_moldura:
            self._desenhar_fundo_limpo(img, paleta, ref_pil=ref_pil)
            if ref_pil is not None:
                aspect = ref_pil.width / max(1, ref_pil.height)
                area_w = int(min(W * 0.84, H * 0.78 * aspect))
                area_h = int(area_w / max(0.2, aspect))
            else:
                area_w = int(W * 0.66)
                area_h = int(H * 0.72)
            x0 = int(W * 0.5 - area_w * 0.5)
            y0 = int(H * 0.5 - area_h * 0.5)
        else:
            # Usa a imagem INTEIRA ocupando 100% do canvas
            area_w = W
            area_h = H
            x0, y0 = 0, 0

        area_box = (x0, y0, area_w, area_h)
        img_rgba = img.convert("RGBA")
        seed_base = abs(hash(tema.lower())) % 10000

        if ref_pil is not None and mapa_bordas is not None:
            obra_alta = ref_pil.resize((area_w, area_h), Image.Resampling.LANCZOS)
            obra_base = self._blending_adaptativo(obra_alta, mapa_bordas)
            mask_comp = self._mascara_composicao(area_w, area_h, suavidade, usar_moldura=usar_moldura)

            camada_assunto = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            camada_assunto.paste(obra_base.convert("RGBA"), (x0, y0), mask_comp)
            img_rgba = Image.alpha_composite(img_rgba, camada_assunto)

            camada_det_1 = self._refinamento_bordas_limpo(
                ref_limpa=ref_pil,
                mapa_bordas=mapa_bordas,
                area_box=area_box,
                num_tracos=900,
                seed=seed_base + 11,
                usar_moldura=usar_moldura,
            )
            img_rgba = Image.alpha_composite(img_rgba, camada_det_1)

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
                camada_det_2 = self._refinamento_bordas_limpo(
                    ref_limpa=ref_pil,
                    mapa_bordas=mapa_bordas,
                    area_box=area_box,
                    num_tracos=900,
                    seed=seed_base + 29,
                    mapa_prioridade=mapa_erro,
                    usar_moldura=usar_moldura,
                )
                img_rgba = Image.alpha_composite(img_rgba, camada_det_2)

                recorte_pos = img_rgba.convert("RGB").crop((x0, y0, x0 + area_w, y0 + area_h))
                recorte_blend = self._blending_adaptativo(recorte_pos, mapa_bordas)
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

        final_rgb = img_rgba.convert("RGB")
        final_rgb = ImageEnhance.Sharpness(final_rgb).enhance(1.15)
        final_rgb = ImageEnhance.Contrast(final_rgb).enhance(1.05)
        final_rgb = ImageEnhance.Color(final_rgb).enhance(1.04)

        nome_seguro = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in tema.strip().lower())[:40] or "desenho"
        caminho_arquivo = os.path.join(pasta_saida, f"realista_{nome_seguro}.png")
        final_rgb.save(caminho_arquivo, quality=97)
        print(f"[PINTOR REALISTA] Obra '{tema}' salva em: {caminho_arquivo}")
        return caminho_arquivo
