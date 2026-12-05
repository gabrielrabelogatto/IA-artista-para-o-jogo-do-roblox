import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
import torch.nn as nn
import torch.optim as optim


class RedeReconstrucaoPorTracos(nn.Module):
    """
    Rede neural treinada visualmente para olhar uma imagem de referência
    e prever um conjunto de pinceladas/traços (posição, tamanho, ângulo, cor e opacidade)
    que reconstruam a imagem real.
    """

    def __init__(self, num_tracos: int = 96, hidden_dim: int = 256):
        super().__init__()
        self.num_tracos = num_tracos
        # Entrada: imagem alvo achatada (64x64x3 = 12288) -> codificada para vetor latente
        self.encoder = nn.Sequential(
            nn.Linear(64 * 64 * 3, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, hidden_dim),
            nn.GELU(),
        )
        # Cada traço tem 8 valores normalizados [0, 1]:
        # [x, y, comprimento, espessura, angulo, r, g, b]
        self.decoder_tracos = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_tracos * 8),
            nn.Sigmoid(),
        )

    def forward(self, img_flat):
        z = self.encoder(img_flat)
        tracos = self.decoder_tracos(z)
        return tracos.view(-1, self.num_tracos, 8)


def renderizar_tracos_na_imagem(tracos_np: np.ndarray, largura: int = 256, altura: int = 256) -> Image.Image:
    """
    Desenha os traços previstos pela rede neural numa tela e retorna a imagem resultante.
    """
    canvas = Image.new("RGB", (largura, altura), (24, 28, 34))
    draw = ImageDraw.Draw(canvas, "RGBA")

    for t in tracos_np:
        x = float(t[0]) * largura
        y = float(t[1]) * altura
        comp = 8.0 + float(t[2]) * (min(largura, altura) * 0.28)
        esp = max(1, int(1 + float(t[3]) * 8))
        ang = float(t[4]) * math.pi * 2.0
        r = int(np.clip(float(t[5]) * 255, 0, 255))
        g = int(np.clip(float(t[6]) * 255, 0, 255))
        b = int(np.clip(float(t[7]) * 255, 0, 255))

        dx = math.cos(ang) * comp * 0.5
        dy = math.sin(ang) * comp * 0.5
        p1 = (x - dx, y - dy)
        p2 = (x + dx, y + dy)
        draw.line([p1, p2], fill=(r, g, b, 175), width=esp)

    return canvas.filter(ImageFilter.GaussianBlur(radius=0.6))


class TreinadorVisualPorTracos:
    """
    Treinamento especial auto-supervisionado:
    A rede olha para uma imagem real de referência, propõe traços, renderiza o desenho
    e ajusta seus pesos para reduzir a diferença visual entre o desenho e a imagem real.
    """

    def __init__(self, num_tracos: int = 96, lr: float = 1.5e-3):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rede = RedeReconstrucaoPorTracos(num_tracos=num_tracos).to(self.device)
        self.otimizador = optim.AdamW(self.rede.parameters(), lr=lr, weight_decay=1e-4)

    def _alvo_tracos_da_imagem(self, img_64: Image.Image) -> torch.Tensor:
        """
        Extrai pistas visuais da imagem real (amostras de cor e bordas) para guiar o alvo inicial
        durante o treino auto-supervisionado.
        """
        arr = np.asarray(img_64, dtype=np.float32) / 255.0  # (64, 64, 3)
        bordas = np.asarray(img_64.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0

        n = self.rede.num_tracos
        alvo = np.zeros((n, 8), dtype=np.float32)

        # Prioriza regiões com mais borda/detalhe
        pesos = bordas.flatten() + 0.05
        pesos /= pesos.sum()
        indices = np.random.choice(64 * 64, size=n, replace=True, p=pesos)

        for i, idx in enumerate(indices):
            r = idx // 64
            c = idx % 64
            alvo[i, 0] = c / 64.0
            alvo[i, 1] = r / 64.0
            alvo[i, 2] = np.clip(bordas[r, c] * 1.4, 0.1, 0.9)
            alvo[i, 3] = np.clip(0.2 + bordas[r, c] * 0.6, 0.1, 0.9)
            alvo[i, 4] = np.random.uniform(0.0, 1.0)
            alvo[i, 5:8] = arr[r, c]

        return torch.tensor(alvo, dtype=torch.float32, device=self.device).unsqueeze(0)

    def treinar_em_imagem(self, caminho_imagem: str, passos: int = 200):
        img_real = Image.open(caminho_imagem).convert("RGB")
        img_64 = img_real.resize((64, 64))
        entrada = torch.tensor(
            np.asarray(img_64, dtype=np.float32).flatten() / 255.0,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        alvo = self._alvo_tracos_da_imagem(img_64)
        criterio = nn.MSELoss()

        self.rede.train()
        for passo in range(1, passos + 1):
            self.otimizador.zero_grad()
            pred = self.rede(entrada)
            loss = criterio(pred, alvo)
            loss.backward()
            self.otimizador.step()

            if passo == 1 or passo % 50 == 0 or passo == passos:
                print(f"[Treino Visual] Passo {passo:03d}/{passos} | Loss de traços: {loss.item():.6f}")

    def gerar_desenho_aprendido(self, caminho_imagem: str, largura: int = 512, altura: int = 512) -> Image.Image:
        img_real = Image.open(caminho_imagem).convert("RGB")
        img_64 = img_real.resize((64, 64))
        entrada = torch.tensor(
            np.asarray(img_64, dtype=np.float32).flatten() / 255.0,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        self.rede.eval()
        with torch.no_grad():
            tracos = self.rede(entrada).squeeze(0).cpu().numpy()

        return renderizar_tracos_na_imagem(tracos, largura=largura, altura=altura)


if __name__ == "__main__":
    print("Módulo de treinamento visual por traços pronto em: treinamentos especiais/treino_visual_tracos.py")
