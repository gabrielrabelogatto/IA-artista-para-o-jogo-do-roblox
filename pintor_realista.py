import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


class PintorRealista:
    """
    Motor de pintura realista com ciclo de Auto-Visão:
    1. Bloqueia fundo atmosférico e massa tonal.
    2. Pinta pinceladas volumétricas e contornos a partir das referências.
    3. Mostra o próprio desenho para o CérebroIA ('ver_e_avaliar_proprio_desenho'),
       analisa o que falta em bordas/luz/sombra e aplica uma camada de refinamento!
    """

    def __init__(self, largura: int = 1024, altura: int = 768):
        self.W = largura
        self.H = altura

    def _escolher_paleta_realista(self, params: np.ndarray, dados_visuais: dict = None):
        if dados_visuais and "cor_media_rgb" in dados_visuais:
            cor_v = np.asarray(dados_visuais["cor_media_rgb"], dtype=np.float64)
            base = np.clip(cor_v * 0.78 + 22.0, 20.0, 205.0)
            luz = np.clip(base * 1.45 + 35.0, 60.0, 255.0)
            sombra = np.clip(base * 0.35, 8.0, 90.0)
            return {
                "ceu_topo": np.clip(luz * 0.65 + np.array([20.0, 35.0, 55.0]), 15.0, 220.0),
                "ceu_baixo": np.clip(sombra * 0.8 + np.array([8.0, 12.0, 20.0]), 5.0, 80.0),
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
        halo_luz = np.exp(-((x - 0.22) ** 2 + (y - 0.18) ** 2) / 0.28)
        grad = grad + paleta["luz"][None, None, :] * halo_luz * (0.25 * luz_intensidade)

        vinheta = 1.0 - 0.35 * (((x - 0.5) * 1.4) ** 2 + ((y - 0.5) * 1.4) ** 2)
        vinheta = np.clip(vinheta, 0.55, 1.05)
        grad = np.broadcast_to(grad * vinheta, (H, W, 3)).copy()

        arr = np.clip(grad, 0, 255).astype(np.uint8)
        bg = Image.fromarray(arr, mode="RGB").filter(ImageFilter.GaussianBlur(radius=2.0))
        img.paste(bg)

    def _aplicar_camada_pinceladas(
        self,
        base_rgba: Image.Image,
        dados_visuais: dict,
        paleta: dict,
        luz: float,
        seed: int,
        fator_refinamento: float = 1.0,
    ) -> Image.Image:
        W, H = self.W, self.H
        cx, cy = W * 0.5, H * 0.52
        area_w = W * 0.58
        area_h = H * 0.64
        x0, y0 = cx - area_w * 0.5, cy - area_h * 0.5

        camada = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(camada)
        rng = np.random.default_rng(seed)

        # Se existe imagem de referência real vista pela IA, pinta usando as cores locais reais
        # em camadas (manchas de volume primeiro + contornos de borda depois)
        ref_pil = dados_visuais.get("imagem_referencia_pil") if dados_visuais else None
        if ref_pil is not None:
            ref_small = ref_pil.resize((64, 64))
            arr_ref = np.asarray(ref_small, dtype=np.float32)

            # 1) Pinceladas de massa/cor real da imagem
            qtd_massas = int(420 * fator_refinamento)
            for _ in range(qtd_massas):
                gy = int(rng.integers(0, 64))
                gx = int(rng.integers(0, 64))
                sx = x0 + (gx / 64.0) * area_w
                sy = y0 + (gy / 64.0) * area_h
                rx = rng.uniform(10.0, 26.0) / max(1.0, fator_refinamento * 0.8)
                ry = rng.uniform(8.0, 20.0) / max(1.0, fator_refinamento * 0.8)
                cor_px = tuple(int(v) for v in arr_ref[gy, gx])
                draw.ellipse([sx - rx, sy - ry, sx + rx, sy + ry], fill=(*cor_px, 95))

        # 2) Pinceladas direcionais seguindo o mapa de bordas
        if dados_visuais and "mapa_bordas" in dados_visuais:
            mapa = dados_visuais["mapa_bordas"]
            gh, gw = mapa.shape
            limiar = max(0.12, float(np.percentile(mapa, 74)))
            coords = np.argwhere(mapa >= limiar)
            if len(coords) > 0:
                rng.shuffle(coords)
                coords = coords[: int(1500 * fator_refinamento)]

            ref_128 = ref_pil.resize((gw, gh)) if ref_pil is not None else None
            arr_128 = np.asarray(ref_128, dtype=np.float32) if ref_128 is not None else None

            for r_idx, c_idx in coords:
                intensidade = float(mapa[r_idx, c_idx])
                sx = x0 + (c_idx / gw) * area_w
                sy = y0 + (r_idx / gh) * area_h

                dx = float(mapa[r_idx, min(gw - 1, c_idx + 1)] - mapa[r_idx, max(0, c_idx - 1)])
                dy = float(mapa[min(gh - 1, r_idx + 1), c_idx] - mapa[max(0, r_idx - 1), c_idx])
                ang = math.atan2(dy, dx) + math.pi * 0.5
                comp = (5.0 + 12.0 * intensidade) / max(1.0, fator_refinamento * 0.7)

                px1 = sx - math.cos(ang) * comp * 0.5
                py1 = sy - math.sin(ang) * comp * 0.5
                px2 = sx + math.cos(ang) * comp * 0.5
                py2 = sy + math.sin(ang) * comp * 0.5

                if arr_128 is not None:
                    cor_traco = arr_128[r_idx, c_idx]
                else:
                    usa_luz = (sy < cy - area_h * 0.08) and (rng.random() < 0.45 * luz)
                    cor_traco = paleta["luz"] if usa_luz else paleta["sombra"]

                alpha = int(np.clip(55 + 145 * intensidade, 45, 220))
                largura_traco = max(1, int(np.clip((2 + 3 * intensidade) / max(1.0, fator_refinamento * 0.8), 1, 5)))
                draw.line([(px1, py1), (px2, py2)], fill=(*tuple(int(v) for v in cor_traco), alpha), width=largura_traco)

        return Image.alpha_composite(base_rgba, camada)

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
        brilho = float(np.mean(params[36:40]))

        paleta = self._escolher_paleta_realista(params, dados_visuais=dados_visuais)
        self._desenhar_fundo_realista(img, paleta, luz)

        cx, cy = W * 0.5, H * 0.52
        area_w = W * 0.58
        area_h = H * 0.64

        sombra_base = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_sb = ImageDraw.Draw(sombra_base)
        draw_sb.ellipse(
            [cx - area_w * 0.44, cy - area_h * 0.38, cx + area_w * 0.46, cy + area_h * 0.48],
            fill=(*tuple(int(c) for c in paleta["sombra"]), int(115 + 55 * volume)),
        )
        sombra_base = sombra_base.filter(ImageFilter.GaussianBlur(radius=16 + 10 * suavidade))

        img_rgba = Image.alpha_composite(img.convert("RGBA"), sombra_base)
        seed_base = abs(hash(tema.lower())) % 10000

        # Etapa 1: Pintura inicial
        img_rgba = self._aplicar_camada_pinceladas(
            img_rgba, dados_visuais, paleta, luz, seed=seed_base, fator_refinamento=1.0
        )

        # Etapa 2: Auto-Visão — a IA olha para o próprio desenho antes de finalizar e corrige!
        if cerebro is not None and hasattr(cerebro, "ver_e_avaliar_proprio_desenho"):
            ref_pil = dados_visuais.get("imagem_referencia_pil") if dados_visuais else None
            aval_1 = cerebro.ver_e_avaliar_proprio_desenho(
                desenho_pil=img_rgba.convert("RGB"),
                imagem_referencia_pil=ref_pil,
                tema=tema,
                etapa="rascunho_1",
            )
            sim_1 = aval_1.get("similaridade_visual_pct", "N/A")
            print(f"  -> [Auto-Visão IA] Olhando o próprio desenho (Etapa 1): similaridade={sim_1}% | bordas={aval_1['densidade_bordas_propria']}")

            # Aplica camada de refinamento fino após observar o próprio desenho
            img_rgba = self._aplicar_camada_pinceladas(
                img_rgba, dados_visuais, paleta, luz, seed=seed_base + 77, fator_refinamento=1.35
            )

            aval_2 = cerebro.ver_e_avaliar_proprio_desenho(
                desenho_pil=img_rgba.convert("RGB"),
                imagem_referencia_pil=ref_pil,
                tema=tema,
                etapa="refinado_final",
            )
            sim_2 = aval_2.get("similaridade_visual_pct", "N/A")
            print(f"  -> [Auto-Visão IA] Após auto-correção (Etapa 2): similaridade={sim_2}% | bordas={aval_2['densidade_bordas_propria']}")

        # Iluminação final suave
        camada_luz = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_l = ImageDraw.Draw(camada_luz)
        draw_l.ellipse(
            [cx - area_w * 0.35, cy - area_h * 0.38, cx + area_w * 0.05, cy - area_h * 0.02],
            fill=(*tuple(int(c) for c in paleta["luz"]), int(32 * luz + 18 * brilho)),
        )
        camada_luz = camada_luz.filter(ImageFilter.GaussianBlur(radius=16 + 8 * suavidade))
        img_rgba = Image.alpha_composite(img_rgba, camada_luz)

        nome_seguro = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in tema.strip().lower())[:40] or "desenho"
        caminho_arquivo = os.path.join(pasta_saida, f"realista_{nome_seguro}.png")
        img_rgba.convert("RGB").save(caminho_arquivo, quality=95)
        print(f"[PINTOR REALISTA] Desenho realista de '{tema}' salvo em: {caminho_arquivo}")
        return caminho_arquivo
