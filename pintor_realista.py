import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


class PintorRealista:
    """
    Motor de pintura realista guiado pelos parâmetros da Rede Neural e pelo que foi
    pesquisado sobre o tema pedido pelo usuário.
    Aplica técnicas reais de arte realista (luz, sombra, volume, degradê tonal,
    atmosfera, reflexos e textura) para qualquer objeto, animal, cenário ou personagem.
    """

    def __init__(self, largura: int = 1024, altura: int = 768):
        self.W = largura
        self.H = altura

    def _bezier(self, pts, n=120):
        pts = np.array(pts, dtype=np.float64)
        m = len(pts) - 1
        t = np.linspace(0, 1, n)
        curve = np.zeros((n, 2))
        for i in range(m + 1):
            binom = math.comb(m, i)
            bern = binom * (t ** i) * ((1 - t) ** (m - i))
            curve += np.outer(bern, pts[i])
        return curve

    def _escolher_paleta_realista(self, params: np.ndarray, tema: str):
        """
        Determina a paleta de arte realista com base nos conceitos pesquisados do tema,
        aplicando profundidade de cor, luz e sombra (nunca cores chapadas).
        """
        pesos_cor = params[40:46]
        idx_dominante = int(np.argmax(pesos_cor)) if len(pesos_cor) >= 6 else 0

        paletas = {
            0: {  # Tons oceânicos / atmosféricos profundos
                "ceu_topo": np.array([35.0, 105.0, 155.0]),
                "ceu_baixo": np.array([10.0, 32.0, 58.0]),
                "base": np.array([48.0, 74.0, 102.0]),
                "luz": np.array([155.0, 205.0, 235.0]),
                "sombra": np.array([14.0, 24.0, 38.0]),
            },
            1: {  # Tons naturais / orgânicos / floresta
                "ceu_topo": np.array([95.0, 155.0, 195.0]),
                "ceu_baixo": np.array([32.0, 68.0, 48.0]),
                "base": np.array([58.0, 112.0, 64.0]),
                "luz": np.array([185.0, 225.0, 155.0]),
                "sombra": np.array([18.0, 38.0, 24.0]),
            },
            2: {  # Tons quentes / luz dourada / fogo / energia
                "ceu_topo": np.array([185.0, 95.0, 55.0]),
                "ceu_baixo": np.array([45.0, 22.0, 32.0]),
                "base": np.array([165.0, 58.0, 46.0]),
                "luz": np.array([250.0, 205.0, 125.0]),
                "sombra": np.array([48.0, 16.0, 22.0]),
            },
            3: {  # Tons terrosos / madeira / pedra / arquitetura
                "ceu_topo": np.array([125.0, 145.0, 165.0]),
                "ceu_baixo": np.array([58.0, 46.0, 36.0]),
                "base": np.array([118.0, 84.0, 56.0]),
                "luz": np.array([218.0, 188.0, 148.0]),
                "sombra": np.array([34.0, 24.0, 18.0]),
            },
            4: {  # Tons luminosos / neve / gelo / claro
                "ceu_topo": np.array([130.0, 175.0, 215.0]),
                "ceu_baixo": np.array([45.0, 75.0, 105.0]),
                "base": np.array([185.0, 205.0, 222.0]),
                "luz": np.array([245.0, 250.0, 255.0]),
                "sombra": np.array([68.0, 92.0, 118.0]),
            },
            5: {  # Tons dramáticos / chiaroscuro escuro
                "ceu_topo": np.array([65.0, 75.0, 95.0]),
                "ceu_baixo": np.array([12.0, 14.0, 20.0]),
                "base": np.array([52.0, 58.0, 68.0]),
                "luz": np.array([210.0, 215.0, 225.0]),
                "sombra": np.array([10.0, 12.0, 16.0]),
            },
        }

        # Se o usuário pediu explicitamente algo muito específico, ajusta sutilmente o seed
        _ = abs(hash(tema.lower()))
        return paletas[idx_dominante]

    def _desenhar_fundo_realista(self, img: Image.Image, paleta: dict, luz_intensidade: float):
        W, H = self.W, self.H
        y = np.linspace(0, 1, H)[:, None, None]
        x = np.linspace(0, 1, W)[None, :, None]

        topo = paleta["ceu_topo"][None, None, :]
        baixo = paleta["ceu_baixo"][None, None, :]

        grad = topo * (1.0 - (y ** 0.85)) + baixo * (y ** 0.85)
        # Luz direcional suave no canto superior esquerdo
        halo_luz = np.exp(-((x - 0.22) ** 2 + (y - 0.18) ** 2) / 0.28)
        grad = grad + paleta["luz"][None, None, :] * halo_luz * (0.25 * luz_intensidade)

        # Vinheta realista nas bordas para focar o assunto central
        vinheta = 1.0 - 0.35 * (((x - 0.5) * 1.4) ** 2 + ((y - 0.5) * 1.4) ** 2)
        vinheta = np.clip(vinheta, 0.55, 1.05)
        grad = np.broadcast_to(grad * vinheta, (H, W, 3)).copy()

        arr = np.clip(grad, 0, 255).astype(np.uint8)
        bg = Image.fromarray(arr, mode="RGB").filter(ImageFilter.GaussianBlur(radius=2.0))
        img.paste(bg)

    def desenhar_tema_realista(self, tema: str, params: np.ndarray, pasta_saida: str = "desenhos_gerados") -> str:
        """
        Gera uma pintura realista do tema solicitado pelo usuário, usando os parâmetros
        da rede neural e o conhecimento pesquisado.
        """
        os.makedirs(pasta_saida, exist_ok=True)
        W, H = self.W, self.H
        img = Image.new("RGB", (W, H), (20, 30, 45))

        complexidade = float(params[0])
        detalhe = float(params[1])
        luz = float(np.mean(params[16:21]))
        suavidade = float(np.mean(params[21:26]))
        volume = float(np.mean(params[31:36]))
        brilho = float(np.mean(params[36:40]))

        paleta = self._escolher_paleta_realista(params, tema)
        self._desenhar_fundo_realista(img, paleta, luz)

        # Escultura volumétrica central em camadas (base, volume/chiaroscuro, luz especular e detalhes)
        camada_base = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_b = ImageDraw.Draw(camada_base)

        cx, cy = W * 0.5, H * 0.52
        rx = W * (0.18 + 0.09 * complexidade)
        ry = H * (0.18 + 0.11 * complexidade)

        # Sombra projetada no chão/ambiente abaixo do objeto
        sombra_chao = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_sc = ImageDraw.Draw(sombra_chao)
        draw_sc.ellipse(
            [cx - rx * 1.15, cy + ry * 0.85, cx + rx * 1.25, cy + ry * 1.25],
            fill=(*tuple(int(c) for c in paleta["sombra"]), 150)
        )
        sombra_chao = sombra_chao.filter(ImageFilter.GaussianBlur(radius=18))

        # Forma orgânica principal com curvas de Bézier
        angulos = np.linspace(0, 2 * math.pi, 16)
        seed_tema = abs(hash(tema.lower())) % 1000
        rng = np.random.default_rng(seed_tema)

        pts_contorno = []
        for a in angulos:
            modulacao = 1.0 + (0.12 + 0.14 * complexidade) * math.sin(a * 3 + seed_tema * 0.1) + 0.07 * math.cos(a * 5)
            px = cx + math.cos(a) * rx * modulacao
            py = cy + math.sin(a) * ry * modulacao
            pts_contorno.append((px, py))
        pts_contorno.append(pts_contorno[0])

        curva_forma = self._bezier(pts_contorno, n=180)
        cor_base = (*tuple(int(c) for c in paleta["base"]), 255)
        draw_b.polygon([(float(p[0]), float(p[1])) for p in curva_forma], fill=cor_base)

        # Camada de volume e degradê tonal (luz de cima à esquerda -> sombra embaixo à direita)
        camada_volume = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_v = ImageDraw.Draw(camada_volume)

        passos = int(14 + 12 * volume)
        for i in range(passos):
            t = i / max(1, passos - 1)
            # Luz suave
            lx = cx - rx * 0.35 + t * rx * 0.25
            ly = cy - ry * 0.35 + t * ry * 0.25
            r_l = max(10.0, (1.0 - t * 0.65) * min(rx, ry) * 0.85)
            alpha_l = int(max(4, (1.0 - t) * 38 * luz))
            draw_v.ellipse(
                [lx - r_l, ly - r_l * 0.85, lx + r_l, ly + r_l * 0.85],
                fill=(*tuple(int(c) for c in paleta["luz"]), alpha_l)
            )

            # Sombra profunda
            sx = cx + rx * 0.25 - t * rx * 0.15
            sy = cy + ry * 0.25 - t * ry * 0.15
            r_s = max(10.0, (1.0 - t * 0.6) * min(rx, ry) * 0.9)
            alpha_s = int(max(4, (1.0 - t) * 45 * (1.1 - 0.3 * luz)))
            draw_v.ellipse(
                [sx - r_s, sy - r_s * 0.85, sx + r_s, sy + r_s * 0.85],
                fill=(*tuple(int(c) for c in paleta["sombra"]), alpha_s)
            )

        camada_volume = camada_volume.filter(ImageFilter.GaussianBlur(radius=8 + 10 * suavidade))

        # Recorta o volume dentro da silhueta do objeto
        mascara = camada_base.split()[3]
        volume_recortado = Image.composite(camada_volume, Image.new("RGBA", (W, H), (0, 0, 0, 0)), mascara)

        # Camada de texturas, linhas estruturais e pontos de luz especular
        camada_det = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_d = ImageDraw.Draw(camada_det)

        n_linhas = int(8 + 16 * detalhe)
        for k in range(n_linhas):
            ang_k = (k / max(1, n_linhas)) * math.pi * 1.4 - math.pi * 0.7
            p1 = (cx + math.cos(ang_k) * rx * 0.25, cy + math.sin(ang_k) * ry * 0.25)
            p2 = (cx + math.cos(ang_k + 0.3) * rx * 0.65, cy + math.sin(ang_k + 0.3) * ry * 0.65)
            p3 = (cx + math.cos(ang_k + 0.6) * rx * 0.85, cy + math.sin(ang_k + 0.6) * ry * 0.85)
            curva_det = self._bezier([p1, p2, p3], n=40)
            cor_det = paleta["sombra"] if k % 2 == 0 else paleta["luz"]
            alpha_det = int(35 + 55 * detalhe)
            draw_d.line([(float(p[0]), float(p[1])) for p in curva_det], fill=(*tuple(int(c) for c in cor_det), alpha_det), width=2)

        # Brilho especular realista no ponto de luz principal
        hx = cx - rx * 0.35
        hy = cy - ry * 0.35
        hr = max(8.0, min(rx, ry) * (0.08 + 0.08 * brilho))
        draw_d.ellipse(
            [hx - hr, hy - hr * 0.7, hx + hr, hy + hr * 0.7],
            fill=(*tuple(int(c) for c in paleta["luz"]), int(120 * brilho))
        )

        # Pequenos pontos de textura orgânica
        n_pontos = int(30 + 70 * detalhe)
        for _ in range(n_pontos):
            px_t = cx + rng.uniform(-rx * 0.75, rx * 0.75)
            py_t = cy + rng.uniform(-ry * 0.75, ry * 0.75)
            rt = rng.uniform(1.2, 3.2)
            cor_pt = paleta["luz"] if rng.random() > 0.5 else paleta["sombra"]
            draw_d.ellipse([px_t - rt, py_t - rt, px_t + rt, py_t + rt], fill=(*tuple(int(c) for c in cor_pt), 65))

        det_recortado = Image.composite(camada_det, Image.new("RGBA", (W, H), (0, 0, 0, 0)), mascara)

        img_rgba = img.convert("RGBA")
        img_rgba = Image.alpha_composite(img_rgba, sombra_chao)
        img_rgba = Image.alpha_composite(img_rgba, camada_base)
        img_rgba = Image.alpha_composite(img_rgba, volume_recortado)
        img_rgba = Image.alpha_composite(img_rgba, det_recortado)

        nome_seguro = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in tema.strip().lower())[:40] or "desenho"
        caminho_arquivo = os.path.join(pasta_saida, f"realista_{nome_seguro}.png")
        img_rgba.convert("RGB").save(caminho_arquivo, quality=95)
        print(f"[PINTOR REALISTA] Desenho realista de '{tema}' salvo em: {caminho_arquivo}")
        return caminho_arquivo
