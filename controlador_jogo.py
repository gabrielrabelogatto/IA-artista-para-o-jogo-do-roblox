import time
import math
import numpy as np

try:
    import pyautogui
    pyautogui.FAILSAFE = True
    HAS_PYAUTOGUI = True
except Exception:
    HAS_PYAUTOGUI = False


class ControladorTelaJogo:
    """
    Permite que a IA, após aprender e praticar, controle o mouse do computador
    para desenhar diretamente dentro da área de tela (canvas) do jogo!
    (Mova o mouse para o canto superior esquerdo da tela a qualquer momento para abortar por segurança).
    """

    def __init__(self, x_inicio: int, y_inicio: int, largura_canvas: int, altura_canvas: int):
        self.x0 = x_inicio
        self.y0 = y_inicio
        self.w = largura_canvas
        self.h = altura_canvas

    def desenhar_no_jogo(self, params: np.ndarray):
        if not HAS_PYAUTOGUI:
            print("[JOGO] pyautogui não instalado ou sem interface gráfica disponível.")
            return

        print("[JOGO] Iniciando controle do mouse em 3 segundos. Posicione a janela do jogo!")
        time.sleep(3)

        escala_corpo = 0.85 + 0.25 * float(np.mean(params[0:4]))
        cx = self.x0 + self.w * 0.5
        cy = self.y0 + self.h * 0.5

        def to_screen(nx, ny):
            sx = int(cx + (nx / 420.0) * (self.w * 0.42) * escala_corpo)
            sy = int(cy + (ny / 220.0) * (self.h * 0.35) * escala_corpo)
            return sx, sy

        # Contorno dorsal + ventral contínuo
        t = np.linspace(0, 2 * math.pi, 90)
        pontos = []
        for ang in t:
            nx = -310 * math.cos(ang)
            ny = -82 * math.sin(ang) if math.sin(ang) >= 0 else -88 * math.sin(ang)
            pontos.append(to_screen(nx, ny))

        pyautogui.moveTo(pontos[0][0], pontos[0][1], duration=0.2)
        pyautogui.mouseDown()
        for px, py in pontos[1:]:
            pyautogui.moveTo(px, py, duration=0.015)
        pyautogui.mouseUp()

        # Nadadeira peitoral
        peit = [(-115, 42), (-70, 135), (-25, 195), (-45, 55)]
        pyautogui.moveTo(*to_screen(*peit[0]), duration=0.1)
        pyautogui.mouseDown()
        for p in peit[1:]:
            pyautogui.moveTo(*to_screen(*p), duration=0.03)
        pyautogui.mouseUp()

        print("[JOGO] Traçado concluído no jogo!")
