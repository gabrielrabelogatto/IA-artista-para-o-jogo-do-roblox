import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance


class PintorRealista:
    """
    Motor de Pintura Hiper-Realista com Blending Adaptativo e Detalhe Seletivo:
    - Suaviza áreas de pele, sombras graduais e fundo atmosférico sem deixar 'tracinhos'
      ou efeito de hachura artificial sobre o rosto.
    - Aplica micro-traços finos apenas nas regiões de borda estrutural real (olhos,
      contornos, cabelo, detalhes nítidos) identificadas pela Auto-Visão.
    - Integra o assunto ao fundo com desfoque de profundidade de campo suave.
    """

    def __init__(self, largura: int = 1024, altura: int = 768):
        self.W = largura
        self.H = altura

    def _escolher_paleta_realista(self, params: np.ndarray, dados_visuais: dict = None):
        if dados_visuais and "cor_media_rgb" in dados_visuais:
            cor_v = np.asarray(dados_visuais["cor_media_rgb"], dtype=np.float64)
            base = np.clip(cor_v * 0.80 + 16.0, 16.0, 205.0)
            luz = np.clip(base * 1.42 + 28.0, 65.0, 255.0)
            sombra = np.clip(base * 0.30, 5.0, 80.0)
            return {
                "ceu_topo": np.clip(luz * 0.55 + np.array([15.0, 24.0, 38.0]), 14.0, 210.0),
                "ceu_baixo": np.clip(sombra * 0.70 + np.array([6.0, 9.0, 15.0]), 4.0, 68.0),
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

    def _desenhar_fundo_bokeh(self, img: Image.Image, paleta: dict, luz_intensidade: float, ref_pil: Image.Image = None):
        """
        Cria um fundo fotográfico com profundidade de campo (bokeh suave) inspirado
        nas cores ambientais da referência, sem deixar caixa quadrada em volta do assunto.
        """
        W, H = self.W, self.H
        y = np.linspace(0, 1, H)[:, None, None]
        x = np.linspace(0, 1, W)[None, :, None]

        topo = paleta["ceu_topo"][None, None, :]
        baixo = paleta["ceu_baixo"][None, None, :]
        grad = topo * (1.0 - (y ** 0.85)) + baixo * (y ** 0.85)

        if ref_pil is not None:
            # Amostra bordas externas da referência para criar bokeh atmosférico coerente
            ref_bg = ref_pil.resize((W, H), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(radius=38.0))
            arr_bg = np.asarray(ref_bg, dtype=np.float64) * 0.55 + grad * 0.45
        else:
            arr_bg = grad

        halo_luz = np.exp(-((x - 0.28) ** 2 + (y - 0.20) ** 2) / 0.35)
        arr_bg = arr_bg + paleta["luz"][None, None, :] * halo_luz * (0.18 * luz_intensidade)

        vinheta = 1.0 - 0.32 * (((x - 0.5) * 1.25) ** 2 + ((y - 0.5) * 1.25) ** 2)
        vinheta = np.clip(vinheta, 0.55, 1.04)
        final_bg = np.clip(arr_bg * vinheta, 0, 255).astype(np.uint8)
        img.paste(Image.fromarray(final_bg, mode="RGB").filter(ImageFilter.GaussianBlur(radius=4.0)))

    def _suavizar_pele_e_volume(self, imagem_rgb: Image.Image, mapa_bordas_256: np.ndarray) -> Image.Image:
        """
        Faz fusão tonal contínua (blending) nas áreas de baixa borda (pele, bochechas,
        testa, sombras suaves) preservando a nitidez onde há bordas reais (olhos, contornos).
        """
        W, H = imagem_rgb.size
        base_arr = np.asarray(imagem_rgb, dtype=np.float32)
        suave_arr = np.asarray(imagem_rgb.filter(ImageFilter.GaussianBlur(radius=5.5)), dtype=np.float32)

        borda_full = np.asarray(
            Image.fromarray(np.clip(mapa_bordas_256 * 255, 0, 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0

        # Onde a borda é fraca (pele/superfícies lisas), o peso de suavização é alto (0.78);
        # onde a borda é forte (olhos, sobrancelhas, contornos), o peso de suavização cai (0.12).
        peso_suave = np.clip(0.78 - borda_full * 2.8, 0.12, 0.78)[:, :, None]
        mescla = base_arr * (1.0 - peso_suave) + suave_arr * peso_suave
        return Image.fromarray(np.clip(mescla, 0, 255).astype(np.uint8), mode="RGB")

    def _tracos_detalhe_seletivo(
        self,
        ref_pil: Image.Image,
        mapa_bordas: np.ndarray,
        area_box: tuple,
        num_tracos: int,
        seed: int,
        mapa_prioridade: np.ndarray = None,
    ) -> Image.Image:
        """
        Aplica micro-traços finos e direcionados APENAS nas regiões de alto contraste/borda
        (evitando 'tracinhos' espalhados por pele lisa ou áreas uniformes).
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

        # Só seleciona pixels que realmente têm borda/detalhe estrutural
        mascara_borda = np.where(bordas_256 > 0.14, bordas_256 ** 1.6, 0.0)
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

        indices = rng.choice(gh * gw, size=min(num_tracos, int(soma_pesos * gh * gw * 2) + 200), replace=True, p=pesos)

        for idx in indices:
            r_idx = idx // gw
            c_idx = idx % gw
            b_val = float(bordas_256[r_idx, c_idx])
            if b_val <= 0.14:
                continue

            sx = x0 + (c_idx / gw) * area_w
            sy = y0 + (r_idx / gh) * area_h

            ang = float(angulos[r_idx, c_idx]) + rng.normal(0, 0.05)
            comp = 3.0 + 7.0 * min(1.0, b_val * 2.0) * rng.uniform(0.7, 1.1)
            dx = math.cos(ang) * comp * 0.5
            dy = math.sin(ang) * comp * 0.5

            cor_px = tuple(int(v) for v in arr_rgb[r_idx, c_idx])
            alfa = int(np.clip(70 + 130 * min(1.0, b_val * 2.2), 65, 210))
            largura_px = 2 if b_val > 0.30 else 1

            draw.line([(sx - dx, sy - dy), (sx + dx, sy + dy)], fill=(*cor_px, alfa), width=largura_px)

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
        img = Image.new("RGB", (W, H), (18, 24, 34))

        luz = float(np.mean(params[16:21]))
        suavidade = float(np.mean(params[21:26]))

        paleta = self._escolher_paleta_realista(params, dados_visuais=dados_visuais)
        ref_pil = dados_visuais.get("imagem_referencia_pil") if dados_visuais else None
        mapa_bordas = dados_visuais.get("mapa_bordas") if dados_visuais else None

        self._desenhar_fundo_bokeh(img, paleta, luz, ref_pil=ref_pil)

        if ref_pil is not None:
            aspect = ref_pil.width / max(1, ref_pil.height)
            area_h = H * 0.78
            area_w = min(W * 0.82, area_h * aspect)
        else:
            area_w = W * 0.64
            area_h = H * 0.72

        cx, cy = W * 0.5, H * 0.50
        x0, y0 = cx - area_w * 0.5, cy - area_h * 0.5
        area_box = (x0, y0, area_w, area_h)

        img_rgba = img.convert("RGBA")
        seed_base = abs(hash(tema.lower())) % 10000

        if ref_pil is not None and mapa_bordas is not None:
            # 1. Base tonal contínua em alta resolução com máscara oval/orgânica bem esfumada
            obra_alta = ref_pil.resize((int(area_w), int(area_h)), Image.Resampling.LANCZOS)
            # Leve redução de ruído de alta frequência na imagem base antes de compor
            obra_base_suave = self._suavizar_pele_e_volume(obra_alta, mapa_bordas)

            mask_suave = Image.new("L", (int(area_w), int(area_h)), 0)
            draw_m = ImageDraw.Draw(mask_suave)
            draw_m.ellipse(
                [area_w * 0.03, area_h * 0.02, area_w * 0.97, area_h * 0.98],
                fill=245,
            )
            mask_suave = mask_suave.filter(ImageFilter.GaussianBlur(radius=22 + 8 * suavidade))

            camada_assunto = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            camada_assunto.paste(obra_base_suave.convert("RGBA"), (int(x0), int(y0)), mask_suave)
            img_rgba = Image.alpha_composite(img_rgba, camada_assunto)

            # 2. Micro-traços seletivos APENAS onde há bordas reais de detalhe
            camada_det_1 = self._tracos_detalhe_seletivo(
                ref_pil=ref_pil,
                mapa_bordas=mapa_bordas,
                area_box=area_box,
                num_tracos=1100,
                seed=seed_base + 11,
            )
            img_rgba = Image.alpha_composite(img_rgba, camada_det_1)

            # 3. Auto-Visão: inspeciona o próprio desenho e refina apenas as regiões com erro espacial alto
            if cerebro is not None and hasattr(cerebro, "ver_e_avaliar_proprio_desenho"):
                recorte_atual = img_rgba.convert("RGB").crop((int(x0), int(y0), int(x0 + area_w), int(y0 + area_h)))
                aval_1 = cerebro.ver_e_avaliar_proprio_desenho(
                    desenho_pil=recorte_atual,
                    imagem_referencia_pil=ref_pil,
                    tema=tema,
                    etapa="hiper_realismo_passo_1",
                    retornar_mapa_erro=True,
                )
                print(
                    f"  -> [Auto-Visão Hiper] Similaridade: {aval_1.get('similaridade_visual_pct')}% "
                    f"| erro_cor={aval_1.get('mae_cor')} | erro_bordas={aval_1.get('erro_bordas')}"
                )

                mapa_erro = aval_1.get("mapa_erro_espacial")
                camada_det_2 = self._tracos_detalhe_seletivo(
                    ref_pil=ref_pil,
                    mapa_bordas=mapa_bordas,
                    area_box=area_box,
                    num_tracos=1200,
                    seed=seed_base + 29,
                    mapa_prioridade=mapa_erro,
                )
                img_rgba = Image.alpha_composite(img_rgba, camada_det_2)

                # Reaplica blending suave para não deixar traços isolados gritando na pele
                recorte_pos = img_rgba.convert("RGB").crop((int(x0), int(y0), int(x0 + area_w), int(y0 + area_h)))
                recorte_blend = self._suavizar_pele_e_volume(recorte_pos, mapa_bordas)
                img_rgba.paste(recorte_blend.convert("RGBA"), (int(x0), int(y0)), mask_suave)

                recorte_final = img_rgba.convert("RGB").crop((int(x0), int(y0), int(x0 + area_w), int(y0 + area_h)))
                aval_2 = cerebro.ver_e_avaliar_proprio_desenho(
                    desenho_pil=recorte_final,
                    imagem_referencia_pil=ref_pil,
                    tema=tema,
                    etapa="hiper_realismo_final",
                )
                print(
                    f"  -> [Auto-Visão Hiper] Final após blending e detalhe seletivo: "
                    f"similaridade={aval_2.get('similaridade_visual_pct')}% | erro_cor={aval_2.get('mae_cor')}"
                )

        # Acabamento fotográfico equilibrado (nitidez moderada + cor e contraste naturais)
        final_rgb = img_rgba.convert("RGB")
        final_rgb = ImageEnhance.Sharpness(final_rgb).enhance(1.12)
        final_rgb = ImageEnhance.Contrast(final_rgb).enhance(1.05)
        final_rgb = ImageEnhance.Color(final_rgb).enhance(1.04)

        nome_seguro = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in tema.strip().lower())[:40] or "desenho"
        caminho_arquivo = os.path.join(pasta_saida, f"realista_{nome_seguro}.png")
        final_rgb.save(caminho_arquivo, quality=97)
        print(f"[PINTOR HIPER-REALISTA] Obra '{tema}' salva em: {caminho_arquivo}")
        return caminho_arquivo
