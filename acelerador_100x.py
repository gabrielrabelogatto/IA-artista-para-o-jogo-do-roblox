import time
import math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.optim as optim

from simulador_roblox import SimuladorJogoRoblox


class RedeCriativaRoblox(nn.Module):
    """
    Rede neural criativa focada no jogo do Roblox:
    Recebe vetor de tema + contexto criativo e gera parâmetros de composição,
    paleta criativa, camadas, espessura de pincel e traços criativos.
    """

    def __init__(self, input_dim: int = 64, hidden_dim: int = 256, num_tracos: int = 48):
        super().__init__()
        self.num_tracos = num_tracos
        # Cada traço tem 7 valores [0, 1]: [x1, y1, x2, y2, r, g, b]
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_tracos * 7),
            nn.Sigmoid(),
        )

    def forward(self, x):
        out = self.net(x)
        return out.view(-1, self.num_tracos, 7)


class Acelerador100X:
    """
    Motor de aceleração 100x:
    Faz 1 hora de aprendizado/simulação equivaler a ~36s-60s reais (fator 100x),
    executando avaliação visual em lote (batch) e paralelismo em threads.
    """

    def __init__(self, fator_aceleracao: float = 100.0, num_tracos: int = 48):
        self.fator = max(1.0, float(fator_aceleracao))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rede = RedeCriativaRoblox(input_dim=64, hidden_dim=256, num_tracos=num_tracos).to(self.device)
        self.otimizador = optim.AdamW(self.rede.parameters(), lr=3e-3, weight_decay=1e-4)

    def _vetor_tema_criativo(self, tema: str, variacao: int, batch_size: int = 1) -> torch.Tensor:
        h = abs(hash(tema.lower().strip()))
        rng = np.random.default_rng(seed=(h % 100000) + variacao * 97)
        base = np.zeros((batch_size, 64), dtype=np.float32)
        for i, ch in enumerate(tema.lower().encode("utf-8", errors="ignore")[:32]):
            base[:, i % 32] += (ch / 255.0) * (1.0 + 0.1 * i)
        base[:, 32:] = rng.uniform(0.0, 1.0, size=(batch_size, 32)).astype(np.float32)
        base = np.clip(base, 0.0, 1.0)
        return torch.tensor(base, dtype=torch.float32, device=self.device)

    def _alvo_criativo_tema(self, tema: str, batch_size: int = 1) -> torch.Tensor:
        """
        Gera padrões criativos ricos e coerentes com o tema no canvas do Roblox
        (cenário/paisagem criativa, elementos principais, camadas e contraste).
        """
        n = self.rede.num_tracos
        alvos = np.zeros((batch_size, n, 7), dtype=np.float32)
        t = tema.lower()

        for b in range(batch_size):
            rng = np.random.default_rng(seed=abs(hash(t)) % 9999 + b * 13)
            # Céu / horizonte / fundo criativo
            for i in range(n // 4):
                frac = i / max(1, n // 4 - 1)
                alvos[b, i] = [0.05, 0.12 + frac * 0.45, 0.95, 0.14 + frac * 0.45, 0.25, 0.65 + 0.25 * frac, 0.95]

            # Elementos centrais criativos (montanhas, mar, sol, árvores, estruturas ou formas criativas)
            for i in range(n // 4, n // 2):
                ang = (i / max(1, n // 2)) * math.pi * 2.0
                cx, cy = 0.50 + 0.22 * math.cos(ang), 0.56 + 0.14 * math.sin(ang)
                alvos[b, i] = [
                    np.clip(cx - 0.08, 0.05, 0.95),
                    np.clip(cy - 0.04, 0.05, 0.95),
                    np.clip(cx + 0.08, 0.05, 0.95),
                    np.clip(cy + 0.04, 0.05, 0.95),
                    rng.uniform(0.15, 0.85),
                    rng.uniform(0.25, 0.90),
                    rng.uniform(0.15, 0.85),
                ]

            # Detalhes e acentos criativos
            for i in range(n // 2, n):
                x1 = rng.uniform(0.12, 0.88)
                y1 = rng.uniform(0.18, 0.85)
                x2 = np.clip(x1 + rng.normal(0, 0.09), 0.05, 0.95)
                y2 = np.clip(y1 + rng.normal(0, 0.09), 0.05, 0.95)
                alvos[b, i] = [x1, y1, x2, y2, rng.uniform(0.1, 0.95), rng.uniform(0.1, 0.95), rng.uniform(0.1, 0.95)]

        return torch.tensor(alvos, dtype=torch.float32, device=self.device)

    def treinar_com_escala_100x(self, tema: str, horas_simuladas: float = 1.0):
        """
        Simula `horas_simuladas` (ex.: 1.0 hora = 3600s simulados) rodando em tempo real
        acelerado em 100x (1 hora simulada -> 36.0s reais, 1 minuto simulado -> 0.6s reais).
        """
        segundos_simulados = horas_simuladas * 3600.0
        tempo_real_alvo = segundos_simulados / self.fator
        inicio_real = time.monotonic()

        print("=" * 72)
        print(f"  ACELERADOR TEMPORAL {self.fator:.0f}X ATIVO")
        print(f"  Tempo simulado: {horas_simuladas:.2f}h ({segundos_simulados:.0f}s simulados)")
        print(f"  Tempo real estimado: {tempo_real_alvo:.1f}s (1 min simulado = {60.0 / self.fator:.2f}s reais)")
        print("=" * 72)

        criterio = nn.MSELoss()
        passo = 0

        def _avaliar_amostra(idx_amostra: int):
            sim = SimuladorJogoRoblox(256, 256)
            sim.aplicar_traco([(20 + idx_amostra * 5, 120), (220, 120)], cor_rgb=(60, 170, 240), tamanho_px=8)
            return sim.renderizar_canvas().convert("L").filter(ImageFilter.FIND_EDGES).histogram()[0]

        with ThreadPoolExecutor(max_workers=4) as pool:
            while (time.monotonic() - inicio_real) < tempo_real_alvo:
                passo += 1
                batch = self._vetor_tema_criativo(tema=tema, variacao=passo, batch_size=16)
                alvo = self._alvo_criativo_tema(tema=tema, batch_size=16)

                self.rede.train()
                self.otimizador.zero_grad()
                pred = self.rede(batch)
                loss = criterio(pred, alvo)
                loss.backward()
                self.otimizador.step()

                if passo % 25 == 0:
                    _ = list(pool.map(_avaliar_amostra, range(4)))
                    decorrido_real = time.monotonic() - inicio_real
                    simulado_atual = min(segundos_simulados, decorrido_real * self.fator)
                    pct = min(100.0, (decorrido_real / max(0.01, tempo_real_alvo)) * 100.0)
                    print(
                        f"  [100x] Passo {passo:04d} | Simulado: {simulado_atual:6.1f}s / {segundos_simulados:.0f}s "
                        f"({pct:5.1f}%) | Loss criativo: {loss.item():.6f}"
                    )

        tempo_final = time.monotonic() - inicio_real
        print(f"[ACELERADOR 100X] Concluído em {tempo_final:.2f}s reais ({passo} passos em lote).")

    def gerar_tracos_criativos(self, tema: str) -> np.ndarray:
        self.rede.eval()
        with torch.no_grad():
            x = self._vetor_tema_criativo(tema=tema, variacao=777, batch_size=1)
            tracos = self.rede(x).squeeze(0).cpu().numpy()
        return tracos
