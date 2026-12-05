import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


class SimuladorJogoRoblox:
    """
    Simulador fiel do jogo de desenho do Roblox visto na tela:
    - Tela branca central (canvas)
    - Painel esquerdo: seletor de cor HEX, matiz, tamanho (px) e opacidade (%)
    - Barra inferior: ferramentas (pincel/lápis, marcador/traço, borracha, preenchimento/balde, etc.)
    - Painel lateral: camadas e ações de desfazer/limpar
    """

    def __init__(self, largura_canvas: int = 768, altura_canvas: int = 768):
        self.W = largura_canvas
        self.H = altura_canvas
        self.camadas = [Image.new("RGBA", (self.W, self.H), (255, 255, 255, 255))]
        self.camada_ativa = 0
        self.historico_estados = []
        self.cor_hex = "#FFC800"
        self.cor_rgb = (255, 200, 0)
        self.tamanho_px = 11
        self.opacidade_pct = 100
        self.ferramenta = "pincel"

    def set_cor_hex(self, hex_str: str):
        limpo = hex_str.strip().lstrip("#")
        if len(limpo) == 6:
            r = int(limpo[0:2], 16)
            g = int(limpo[2:4], 16)
            b = int(limpo[4:6], 16)
            self.cor_hex = f"#{limpo.upper()}"
            self.cor_rgb = (r, g, b)

    def set_cor_rgb(self, r: int, g: int, b: int):
        r = int(np.clip(r, 0, 255))
        g = int(np.clip(g, 0, 255))
        b = int(np.clip(b, 0, 255))
        self.cor_rgb = (r, g, b)
        self.cor_hex = f"#{r:02X}{g:02X}{b:02X}"

    def set_pincel(self, tamanho_px: int = 11, opacidade_pct: int = 100, ferramenta: str = "pincel"):
        self.tamanho_px = int(np.clip(tamanho_px, 1, 80))
        self.opacidade_pct = int(np.clip(opacidade_pct, 5, 100))
        self.ferramenta = ferramenta

    def salvar_estado(self):
        copia = [c.copy() for c in self.camadas]
        self.historico_estados.append(copia)
        if len(self.historico_estados) > 25:
            self.historico_estados.pop(0)

    def desfazer(self):
        if self.historico_estados:
            self.camadas = self.historico_estados.pop()
            self.camada_ativa = min(self.camada_ativa, len(self.camadas) - 1)

    def adicionar_camada(self):
        nova = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        self.camadas.append(nova)
        self.camada_ativa = len(self.camadas) - 1

    def aplicar_traco(self, pontos: list, cor_rgb: tuple = None, tamanho_px: int = None, opacidade_pct: int = None):
        if not pontos:
            return
        if cor_rgb is not None:
            self.set_cor_rgb(*cor_rgb)
        if tamanho_px is not None:
            self.tamanho_px = int(np.clip(tamanho_px, 1, 80))
        if opacidade_pct is not None:
            self.opacidade_pct = int(np.clip(opacidade_pct, 5, 100))

        alfa = int((self.opacidade_pct / 100.0) * 255)
        cor_rgba = (*self.cor_rgb, alfa)

        cam = self.camadas[self.camada_ativa]
        draw = ImageDraw.Draw(cam)

        if len(pontos) == 1:
            x, y = pontos[0]
            r = max(1.0, self.tamanho_px * 0.5)
            draw.ellipse([x - r, y - r, x + r, y + r], fill=cor_rgba)
        else:
            pts_float = [(float(x), float(y)) for x, y in pontos]
            draw.line(pts_float, fill=cor_rgba, width=self.tamanho_px)
            r = max(1.0, self.tamanho_px * 0.5)
            for x, y in pts_float[::max(1, len(pts_float) // 16)]:
                draw.ellipse([x - r, y - r, x + r, y + r], fill=cor_rgba)

    def aplicar_mancha_suave(self, cx: float, cy: float, raio: float, cor_rgb: tuple, opacidade_pct: int = 45):
        alfa = int((np.clip(opacidade_pct, 5, 100) / 100.0) * 255)
        patch = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        pd = ImageDraw.Draw(patch)
        pd.ellipse([cx - raio, cy - raio * 0.75, cx + raio, cy + raio * 0.75], fill=(*cor_rgb, alfa))
        patch = patch.filter(ImageFilter.GaussianBlur(radius=max(1.5, raio * 0.25)))
        self.camadas[self.camada_ativa] = Image.alpha_composite(self.camadas[self.camada_ativa], patch)

    def renderizar_canvas(self) -> Image.Image:
        resultado = Image.new("RGBA", (self.W, self.H), (255, 255, 255, 255))
        for cam in self.camadas:
            resultado = Image.alpha_composite(resultado, cam)
        return resultado.convert("RGB")

    def renderizar_tela_completa_roblox(self, tema: str = "País", tempo_restante: str = "1:30") -> Image.Image:
        """Renderiza o canvas dentro de uma simulação visual da interface do jogo do Roblox."""
        tela_w, tela_h = 1280, 800
        bg_y = np.linspace(0, 1, tela_h)[:, None]
        bg_x = np.linspace(0, 1, tela_w)[None, :]
        verde_base = np.array([98.0, 206.0, 92.0])[None, None, :]
        grad = np.broadcast_to(verde_base * (0.92 + 0.12 * (1.0 - bg_y)), (tela_h, tela_w, 3)).copy()

        # Pontinhos decorativos do fundo do jogo
        yy, xx = np.mgrid[0:tela_h:28, 0:tela_w:28]
        for r_i in range(yy.shape[0]):
            for c_i in range(yy.shape[1]):
                py, px = int(yy[r_i, c_i]), int(xx[r_i, c_i])
                if 0 <= py < tela_h and 0 <= px < tela_w:
                    grad[py:py + 3, px:px + 3] = np.clip(grad[py:py + 3, px:px + 3] + 22, 0, 255)

        tela = Image.fromarray(grad.astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(tela)

        # Barra superior do tema e cronômetro
        draw.rounded_rectangle([380, 14, 900, 66], radius=26, fill=(255, 255, 255), outline=(45, 55, 65), width=2)
        draw.rounded_rectangle([400, 6, 466, 24], radius=6, fill=(255, 210, 40))
        draw.text([410, 9], "THEME", fill=(30, 30, 30))
        draw.text([476, 30], f"Tema: {tema}", fill=(25, 35, 45))
        draw.rounded_rectangle([555, 22, 665, 58], radius=18, fill=(76, 209, 55))
        draw.text([588, 33], "Enviar", fill=(255, 255, 255))
        draw.text([735, 33], f"Tempo: {tempo_restante}", fill=(220, 45, 75))

        # Canvas branco central
        cw, ch = 560, 560
        cx0 = (tela_w - cw) // 2
        cy0 = 86
        canvas_img = self.renderizar_canvas().resize((cw, ch), Image.Resampling.LANCZOS)
        tela.paste(canvas_img, (cx0, cy0))
        draw.rectangle([cx0, cy0, cx0 + cw, cy0 + ch], outline=(235, 240, 245), width=3)

        # Painel esquerdo (cor HEX, tamanho px, opacidade %)
        draw.rounded_rectangle([24, 175, 225, 635], radius=16, fill=(255, 255, 255), outline=(50, 60, 70), width=2)
        draw.text([40, 190], self.cor_hex, fill=(30, 30, 30))
        draw.rectangle([40, 220, 208, 335], fill=self.cor_rgb, outline=(30, 30, 30), width=2)
        draw.text([40, 445], f"Tamanho: {self.tamanho_px}px", fill=(35, 115, 220))
        draw.text([40, 495], f"Opacidade: {self.opacidade_pct}%", fill=(35, 115, 220))

        # Painel direito (camadas)
        draw.rounded_rectangle([1045, 445, 1255, 665], radius=14, fill=(255, 255, 255), outline=(50, 60, 70), width=2)
        for idx_c in range(len(self.camadas)):
            y_c = 462 + idx_c * 34
            destaque = (255, 235, 240) if idx_c == self.camada_ativa else (245, 247, 250)
            draw.rounded_rectangle([1058, y_c, 1242, y_c + 28], radius=8, fill=destaque, outline=(220, 60, 110))
            draw.text([1068, y_c + 7], f"Camada {idx_c + 1}", fill=(35, 35, 45))

        return tela
