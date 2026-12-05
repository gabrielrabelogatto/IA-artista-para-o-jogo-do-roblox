import os
import math
import numpy as np
from PIL import Image

from simulador_roblox import SimuladorJogoRoblox
from acelerador_100x import Acelerador100X


class ArtistaRobloxCriativo:
    """
    Lê o tema digitado pelo usuário e desenha algo criativo dentro do simulador
    do jogo do Roblox usando camadas, paletas de cores e pinceladas.
    """

    def __init__(self, acelerador: Acelerador100X):
        self.acelerador = acelerador
        self.sim = SimuladorJogoRoblox(largura_canvas=768, altura_canvas=768)

    def _paleta_criativa_por_tema(self, tema: str) -> dict:
        h = abs(hash(tema.lower().strip()))
        rng = np.random.default_rng(seed=h % 100000)
        paletas_base = [
            {"ceu": (88, 198, 255), "sol": (255, 215, 65), "horizonte": (65, 185, 115), "destaque": (255, 110, 85), "sombra": (35, 95, 145)},
            {"ceu": (45, 75, 155), "sol": (255, 175, 55), "horizonte": (55, 145, 135), "destaque": (245, 90, 140), "sombra": (22, 35, 78)},
            {"ceu": (125, 215, 245), "sol": (255, 235, 110), "horizonte": (110, 195, 95), "destaque": (235, 140, 50), "sombra": (55, 110, 65)},
        ]
        p = paletas_base[h % len(paletas_base)]
        return p

    def desenhar_criativo_no_jogo(self, tema: str, pasta_saida: str = "desenhos_roblox") -> dict:
        os.makedirs(pasta_saida, exist_ok=True)
        self.sim = SimuladorJogoRoblox(largura_canvas=768, altura_canvas=768)
        paleta = self._paleta_criativa_por_tema(tema)
        W, H = self.sim.W, self.sim.H

        # Camada 1: Fundo e atmosfera criativa do tema
        self.sim.salvar_estado()
        self.sim.set_pincel(tamanho_px=42, opacidade_pct=85, ferramenta="pincel")
        for y_linha in range(20, int(H * 0.62), 24):
            fator = y_linha / max(1.0, H * 0.62)
            r = int(paleta["ceu"][0] * (1 - 0.3 * fator) + paleta["sombra"][0] * (0.3 * fator))
            g = int(paleta["ceu"][1] * (1 - 0.2 * fator) + paleta["sombra"][1] * (0.2 * fator))
            b = int(paleta["ceu"][2] * (1 - 0.2 * fator) + paleta["horizonte"][2] * (0.2 * fator))
            self.sim.aplicar_traco([(16, y_linha), (W - 16, y_linha)], cor_rgb=(r, g, b), tamanho_px=38, opacidade_pct=75)

        # Sol / astro / ponto focal criativo
        sol_x, sol_y = int(W * 0.76), int(H * 0.22)
        self.sim.aplicar_mancha_suave(sol_x, sol_y, raio=78, cor_rgb=paleta["sol"], opacidade_pct=55)
        self.sim.set_pincel(tamanho_px=24, opacidade_pct=95, ferramenta="pincel")
        pts_sol = [
            (sol_x + math.cos(a) * 44, sol_y + math.sin(a) * 44)
            for a in np.linspace(0, 2 * math.pi, 36)
        ]
        self.sim.aplicar_traco(pts_sol, cor_rgb=paleta["sol"], tamanho_px=22, opacidade_pct=95)

        # Camada 2: Cenário, relevo e composição criativa guiada pela rede neural
        self.sim.adicionar_camada()
        self.sim.set_pincel(tamanho_px=26, opacidade_pct=90, ferramenta="pincel")
        for y_solo in range(int(H * 0.60), H - 15, 22):
            self.sim.aplicar_traco([(12, y_solo), (W - 12, y_solo)], cor_rgb=paleta["horizonte"], tamanho_px=28, opacidade_pct=85)

        # Montanhas / formas principais criativas
        montanha_pts = [
            (30, int(H * 0.62)),
            (190, int(H * 0.36)),
            (350, int(H * 0.58)),
            (510, int(H * 0.31)),
            (730, int(H * 0.62)),
        ]
        self.sim.aplicar_traco(montanha_pts, cor_rgb=paleta["sombra"], tamanho_px=18, opacidade_pct=92)

        # Traços criativos gerados pela rede neural acelerada 100x
        tracos_nn = self.acelerador.gerar_tracos_criativos(tema=tema)
        for idx_t, t in enumerate(tracos_nn):
            x1 = float(t[0]) * W
            y1 = float(t[1]) * H
            x2 = float(t[2]) * W
            y2 = float(t[3]) * H
            cor = (
                int(np.clip(float(t[4]) * 255, 0, 255)),
                int(np.clip(float(t[5]) * 255, 0, 255)),
                int(np.clip(float(t[6]) * 255, 0, 255)),
            )
            tam = 6 if idx_t % 3 == 0 else 11
            self.sim.aplicar_traco([(x1, y1), (x2, y2)], cor_rgb=cor, tamanho_px=tam, opacidade_pct=85)

        # Camada 3: Detalhes criativos finais (contornos, bandeiras/símbolos e destaque do tema)
        self.sim.adicionar_camada()
        self.sim.set_pincel(tamanho_px=9, opacidade_pct=100, ferramenta="pincel")
        # Mastro e bandeira estilizada no centro criativo
        mx, my_topo, my_base = int(W * 0.44), int(H * 0.28), int(H * 0.74)
        self.sim.aplicar_traco([(mx, my_base), (mx, my_topo)], cor_rgb=(245, 245, 250), tamanho_px=8, opacidade_pct=100)
        bandeira_pts = [
            (mx, my_topo),
            (mx + 125, my_topo + 22),
            (mx + 115, my_topo + 58),
            (mx, my_topo + 76),
        ]
        self.sim.aplicar_traco(bandeira_pts, cor_rgb=paleta["destaque"], tamanho_px=12, opacidade_pct=95)

        nome_seguro = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in tema.strip().lower())[:36] or "roblox"
        arq_canvas = os.path.join(pasta_saida, f"roblox_canvas_{nome_seguro}.png")
        arq_tela = os.path.join(pasta_saida, f"roblox_tela_jogo_{nome_seguro}.png")

        self.sim.renderizar_canvas().save(arq_canvas, quality=95)
        self.sim.renderizar_tela_completa_roblox(tema=tema, tempo_restante="1:30").save(arq_tela, quality=95)

        return {
            "canvas": arq_canvas,
            "tela_jogo": arq_tela,
            "cor_hex": self.sim.cor_hex,
            "tamanho_px": self.sim.tamanho_px,
            "opacidade_pct": self.sim.opacidade_pct,
        }
