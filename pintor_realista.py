import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


class PintorRealista:
    """
    Motor artístico guiado pelos parâmetros da Rede Neural.
    Aplica técnicas reais aprendidas:
    - Bloqueio de fundo atmosférico e raios de luz subaquáticos (God rays)
    - Silhueta hidrodinâmica curva (curvas de Bézier)
    - Sombreamento volumétrico (Chiaroscuro: luz dorsal vs. sombra ventral)
    - Pregas gulares (ventrais), nadadeira peitoral alongada, cauda (fluke) e olho realista
    - Textura orgânica de pele, cracas/manchas naturais e reflexos especulares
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

    def _desenhar_fundo_oceanico(self, img: Image.Image, luz_intensidade: float, pose_idx: int):
        W, H = self.W, self.H
        y = np.linspace(0, 1, H)[:, None]
        x = np.linspace(0, 1, W)[None, :]

        # Gradiente profundo do oceano (claro no topo onde entra o sol, escuro nas profundezas)
        topo = np.array([28 + 30 * luz_intensidade, 115 + 45 * luz_intensidade, 165 + 40 * luz_intensidade], dtype=np.float64)
        fundo = np.array([4, 22, 48], dtype=np.float64)
        grad_2d = topo[None, None, :] * (1.0 - (y ** 0.85))[:, :, None] + fundo[None, None, :] * ((y ** 0.85))[:, :, None]
        grad = np.broadcast_to(grad_2d, (H, W, 3)).copy()

        # Raios de luz solar atravessando a superfície da água (crepuscular rays)
        angulo_luz = 0.25 + 0.12 * (pose_idx - 1)
        coord_raio = x * math.cos(angulo_luz) + y * math.sin(angulo_luz)
        raios = (
            0.5 * np.sin(coord_raio * 22.0 + pose_idx) +
            0.3 * np.sin(coord_raio * 47.0 - pose_idx * 2) +
            0.2 * np.cos(coord_raio * 13.0)
        )
        raios = np.clip(raios, 0, 1) * ((1 - y) ** 1.7) * (35.0 * luz_intensidade)
        grad[:, :, 0] += raios * 0.65
        grad[:, :, 1] += raios * 0.90
        grad[:, :, 2] += raios * 1.00

        # Partículas orgânicas suspensas na água (marine snow)
        rng = np.random.default_rng(100 + pose_idx)
        particulas = rng.random((H, W))
        mask_p = particulas > 0.9985
        grad[mask_p] += np.array([55, 75, 85])

        arr = np.clip(grad, 0, 255).astype(np.uint8)
        bg = Image.fromarray(arr, mode="RGB").filter(ImageFilter.GaussianBlur(radius=1.2))
        img.paste(bg)

    def desenhar_baleia_realista(self, params: np.ndarray, indice_desenho: int, pasta_saida: str = "desenhos_gerados") -> str:
        os.makedirs(pasta_saida, exist_ok=True)
        W, H = self.W, self.H
        img = Image.new("RGB", (W, H), (10, 40, 75))

        # Extrai parâmetros neurais
        escala_corpo = 0.85 + 0.25 * float(np.mean(params[0:4]))
        escala_cauda = 0.85 + 0.30 * float(np.mean(params[4:8]))
        escala_peitoral = 0.85 + 0.35 * float(np.mean(params[8:12]))
        intensidade_pregas = float(np.mean(params[12:16]))
        luz = float(np.mean(params[16:21]))
        suavidade_tom = float(np.mean(params[21:26]))
        detalhe_pele = float(np.mean(params[26:31]))
        volume = float(np.mean(params[31:36]))
        brilho_especular = float(np.mean(params[36:42]))

        # 1. Fundo oceânico com iluminação volumétrica
        self._desenhar_fundo_oceanico(img, luz, indice_desenho)

        # Define 3 composições/poses diferentes aprendidas (perfil clássico, mergulho diagonal, ascensão)
        poses = [
            {"cx": W * 0.50, "cy": H * 0.52, "ang": -0.06, "flip": 1.0},
            {"cx": W * 0.52, "cy": H * 0.50, "ang": -0.24, "flip": 1.0},
            {"cx": W * 0.48, "cy": H * 0.53, "ang": 0.16, "flip": -1.0},
        ]
        pose = poses[(indice_desenho - 1) % len(poses)]

        def transformar(pts):
            pts = np.array(pts, dtype=np.float64)
            pts[:, 0] *= escala_corpo * pose["flip"]
            pts[:, 1] *= escala_corpo
            ca, sa = math.cos(pose["ang"]), math.sin(pose["ang"])
            rot = np.array([[ca, -sa], [sa, ca]])
            pts = pts @ rot.T
            pts[:, 0] += pose["cx"]
            pts[:, 1] += pose["cy"]
            return [(float(p[0]), float(p[1])) for p in pts]

        # 2. Camada do corpo principal (curvas anatômicas de Bézier)
        camada_corpo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_c = ImageDraw.Draw(camada_corpo)

        # Perfil dorsal (cabeça arredondada, espiráculo, arco dorsal, pequena barbatana dorsal, pedúnculo caudal)
        dorso_local = [
            (-330, 8),
            (-305, -48),
            (-190, -82),
            (-20, -88),
            (110, -72),
            (145, -96),   # barbatana dorsal
            (165, -62),
            (270, -28),
            (335, -14),
        ]
        # Perfil ventral (mandíbula robusta, garganta expansível com pregas, abdômen afilando até a cauda)
        ventre_local = [
            (335, 10),
            (255, 24),
            (140, 56),
            (-10, 96),
            (-185, 92),
            (-295, 58),
            (-330, 8),
        ]

        curva_dorso = self._bezier(dorso_local, n=140)
        curva_ventre = self._bezier(ventre_local, n=140)
        poligono_corpo = transformar(np.vstack([curva_dorso, curva_ventre]))

        # Base tonal cinza-azulado profundo
        draw_c.polygon(poligono_corpo, fill=(38, 52, 68, 255))

        # 3. Sombreamento volumétrico realista (luz vinda de cima + barriga mais clara contrassombreada)
        camada_luz = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_l = ImageDraw.Draw(camada_luz)

        # Iluminação dorsal (luz solar batendo no topo das costas)
        for i in range(18):
            fator = 1.0 - (i / 18.0)
            offset_y = -6 + i * 3.5
            pts_luz = [(x, y + offset_y) for (x, y) in curva_dorso[5:-10]]
            pts_luz_ret = [(x, y + offset_y + 18 * fator) for (x, y) in reversed(curva_dorso[5:-10])]
            cor_luz = (
                int(65 + 60 * luz * fator),
                int(92 + 70 * luz * fator),
                int(118 + 75 * luz * fator),
                int(48 * fator)
            )
            draw_l.polygon(transformar(pts_luz + pts_luz_ret), fill=cor_luz)

        # Contrasombreamento ventral (barriga mais clara e azulada/prateada)
        for i in range(14):
            fator = 1.0 - (i / 14.0)
            offset_y = -i * 2.8
            pts_v = [(x, y + offset_y) for (x, y) in curva_ventre[25:-8]]
            pts_v_in = [(x, y + offset_y - 16 * fator) for (x, y) in reversed(curva_ventre[25:-8])]
            cor_v = (
                int(135 + 45 * volume * fator),
                int(158 + 45 * volume * fator),
                int(176 + 40 * volume * fator),
                int(45 * fator)
            )
            draw_l.polygon(transformar(pts_v + pts_v_in), fill=cor_v)

        camada_luz = camada_luz.filter(ImageFilter.GaussianBlur(radius=6 + 5 * suavidade_tom))

        # 4. Pregas gulares (sulcos ventrais típicos de baleias jubarte/azul)
        camada_detalhes = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_d = ImageDraw.Draw(camada_detalhes)
        num_pregas = int(10 + 6 * intensidade_pregas)
        for k in range(num_pregas):
            frac = k / max(1, num_pregas - 1)
            y_ini = 18 + frac * 54
            y_fim = 26 + frac * 58
            prega_pts = [
                (-305 + frac * 25, y_ini),
                (-190, y_fim + 14),
                (-70, y_fim + 10),
                (20, y_fim - 6),
            ]
            curva_p = self._bezier(prega_pts, n=50)
            draw_d.line(transformar(curva_p), fill=(24, 34, 46, int(145 * intensidade_pregas)), width=2)
            curva_p_luz = [(x, y - 2) for (x, y) in curva_p]
            draw_d.line(transformar(curva_p_luz), fill=(155, 178, 195, int(90 * intensidade_pregas)), width=1)

        # Linha da boca realista
        boca_pts = [(-330, 8), (-275, 22), (-210, 26), (-165, 14)]
        draw_d.line(transformar(self._bezier(boca_pts, 50)), fill=(16, 22, 30, 220), width=3)

        # Olho realista com brilho úmido
        olho_pos = transformar([(-208, 4)])[0]
        r_olho = 6.5 * escala_corpo
        draw_d.ellipse(
            [olho_pos[0] - r_olho * 1.4, olho_pos[1] - r_olho, olho_pos[0] + r_olho * 1.4, olho_pos[1] + r_olho],
            fill=(14, 18, 24, 255),
            outline=(75, 92, 108, 200),
            width=2
        )
        draw_d.ellipse(
            [olho_pos[0] - r_olho * 0.4, olho_pos[1] - r_olho * 0.4, olho_pos[0] + r_olho * 0.1, olho_pos[1] + r_olho * 0.1],
            fill=(220, 240, 255, int(210 * brilho_especular))
        )

        # Textura orgânica e manchas/cracas na pele
        rng = np.random.default_rng(700 + indice_desenho)
        qtd_manchas = int(45 + 75 * detalhe_pele)
        for _ in range(qtd_manchas):
            mx = rng.uniform(-310, 290)
            my = rng.uniform(-65, 70)
            # Mantém dentro da elipse aproximada do corpo
            if (mx / 320.0) ** 2 + (my / 82.0) ** 2 < 0.72:
                pt_m = transformar([(mx, my)])[0]
                rm = rng.uniform(1.5, 4.2)
                tom_m = rng.choice([(175, 192, 205, 65), (25, 35, 48, 75), (110, 130, 148, 55)])
                draw_d.ellipse([pt_m[0] - rm, pt_m[1] - rm, pt_m[0] + rm, pt_m[1] + rm], fill=tuple(tom_m))

        # 5. Nadadeira Caudal (Fluke) com perspectiva e recorte central
        cauda_pts = [
            (325, -10),
            (375, -52 * escala_cauda),
            (418, -68 * escala_cauda),
            (395, -12),
            (402, 0),
            (395, 12),
            (418, 54 * escala_cauda),
            (368, 42 * escala_cauda),
            (325, 8),
        ]
        draw_c.polygon(transformar(cauda_pts), fill=(32, 45, 60, 255))

        # 6. Nadadeira Peitoral alongada (estilo Jubarte) com sombreamento e borda clara
        peitoral_pts = [
            (-115, 42),
            (-75, 125 * escala_peitoral),
            (-35, 195 * escala_peitoral),
            (-15, 205 * escala_peitoral),
            (-22, 145 * escala_peitoral),
            (-52, 55),
        ]
        curva_peit = self._bezier(peitoral_pts, n=80)
        poly_peit = transformar(curva_peit)
        draw_d.polygon(poly_peit, fill=(46, 64, 82, 250))
        # Borda iluminada da nadadeira peitoral
        draw_d.line(poly_peit[:45], fill=(165, 190, 210, 175), width=3)

        # Composição final respeitando a máscara do corpo
        mascara_corpo = camada_corpo.split()[3]
        luz_recortada = Image.composite(camada_luz, Image.new("RGBA", (W, H), (0, 0, 0, 0)), mascara_corpo)

        img_rgba = img.convert("RGBA")
        img_rgba = Image.alpha_composite(img_rgba, camada_corpo)
        img_rgba = Image.alpha_composite(img_rgba, luz_recortada)
        img_rgba = Image.alpha_composite(img_rgba, camada_detalhes)

        # Caustics (ondulações de luz solar refratada pela água projetadas nas costas da baleia)
        caustics = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_caust = ImageDraw.Draw(caustics)
        for c_i in range(14):
            cx_l = -260 + c_i * 38
            onda = [(cx_l + math.sin(s * 0.4 + indice_desenho) * 14, -75 + s * 6) for s in range(12)]
            draw_caust.line(transformar(onda), fill=(170, 225, 255, int(42 * brilho_especular)), width=3)
        caustics = caustics.filter(ImageFilter.GaussianBlur(radius=3.5))
        caustics_recortada = Image.composite(caustics, Image.new("RGBA", (W, H), (0, 0, 0, 0)), mascara_corpo)
        img_rgba = Image.alpha_composite(img_rgba, caustics_recortada)

        final_rgb = img_rgba.convert("RGB")
        caminho_arquivo = os.path.join(pasta_saida, f"baleia_realista_{indice_desenho}.png")
        final_rgb.save(caminho_arquivo, quality=95)
        print(f"[PINTOR REALISTA] Obra #{indice_desenho} finalizada e salva em: {caminho_arquivo}")
        return caminho_arquivo
