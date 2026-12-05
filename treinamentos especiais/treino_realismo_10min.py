import os
import sys
import time
import math
import urllib.parse
import warnings
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import requests
from bs4 import BeautifulSoup
import torch
import torch.nn as nn
import torch.optim as optim

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    from ddgs import DDGS
    HAS_DDGS = True
except ImportError:
    try:
        from duckduckgo_search import DDGS
        HAS_DDGS = True
    except ImportError:
        HAS_DDGS = False

# Garante importação do cerebro_ia se executado a partir de treinamentos especiais/
RAIZ_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, RAIZ_PROJETO)

try:
    from cerebro_ia import CerebroIA
    HAS_CEREBRO = True
except Exception:
    HAS_CEREBRO = False


TOPICOS_PESQUISA_REALISMO = [
    "arte realista técnicas pintura luz sombra volume",
    "how to draw realistic art shading values blending chiaroscuro",
    "pintura realista degradê tonal textura reflexo especular",
    "realistic painting anatomy proportions perspective depth",
    "realistic drawing graphite charcoal oil digital brushwork",
    "chiaroscuro lighting form shadow midtones highlights realistic art",
]

CONSULTAS_IMAGENS_REALISMO = [
    "realistic oil painting portrait shading lighting",
    "hyperrealistic drawing shading texture art",
    "realistic digital painting lighting volume",
    "realistic still life light shadow painting",
]


class RedeRealismoPorTracos(nn.Module):
    """
    Rede neural treinada durante 10 minutos para analisar imagens de arte realista
    e prever traços/pinceladas (posição, tamanho, espessura, ângulo e cor RGB)
    para recriar obras com realismo progressivo.
    """

    def __init__(self, num_tracos: int = 240, hidden_dim: int = 384):
        super().__init__()
        self.num_tracos = num_tracos
        self.encoder = nn.Sequential(
            nn.Linear(64 * 64 * 3, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, hidden_dim),
            nn.GELU(),
        )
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


def renderizar_tracos_realistas(tracos_np: np.ndarray, largura: int = 512, altura: int = 512) -> Image.Image:
    """
    Renderiza os traços aprendidos em camadas de sombreamento, pinceladas e luz suave.
    """
    canvas = Image.new("RGB", (largura, altura), (18, 22, 28))
    draw = ImageDraw.Draw(canvas, "RGBA")

    for t in tracos_np:
        x = float(t[0]) * largura
        y = float(t[1]) * altura
        comp = 6.0 + float(t[2]) * (min(largura, altura) * 0.22)
        esp = max(1, int(1 + float(t[3]) * 7))
        ang = float(t[4]) * math.pi * 2.0
        r = int(np.clip(float(t[5]) * 255, 0, 255))
        g = int(np.clip(float(t[6]) * 255, 0, 255))
        b = int(np.clip(float(t[7]) * 255, 0, 255))

        dx = math.cos(ang) * comp * 0.5
        dy = math.sin(ang) * comp * 0.5
        p1 = (x - dx, y - dy)
        p2 = (x + dx, y + dy)
        draw.line([p1, p2], fill=(r, g, b, 155), width=esp)

    return canvas.filter(ImageFilter.GaussianBlur(radius=0.5))


class TreinadorRealismo10Minutos:
    """
    Executa um ciclo contínuo de 10 minutos (600 segundos) dedicados exclusivamente a:
    1. Pesquisar técnicas e conceitos de arte realista na web.
    2. Baixar imagens reais de arte realista para observar.
    3. Recriar e treinar a rede neural por traços sobre essas imagens.
    Só encerra quando o tempo de 10 minutos for atingido!
    """

    def __init__(self, duracao_segundos: int = 600, num_tracos: int = 240, lr: float = 1.2e-3):
        self.duracao_segundos = duracao_segundos
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rede = RedeRealismoPorTracos(num_tracos=num_tracos).to(self.device)
        self.otimizador = optim.AdamW(self.rede.parameters(), lr=lr, weight_decay=1e-4)
        self.headers = {
            "User-Agent": "IAArtistaRealismo10Min/1.0 (https://github.com/ia-artista; contato@exemplo.org) Python-Requests",
            "Accept": "text/html,application/xhtml+xml,application/json,image/*;q=0.9,*/*;q=0.8",
            "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
        }
        self.pasta_refs = os.path.join(RAIZ_PROJETO, "imagens_referencia", "realismo_10min")
        self.pasta_saidas = os.path.join(RAIZ_PROJETO, "desenhos_gerados")
        self.textos_aprendidos = []
        self.imagens_aprendidas = []

    def _tempo_restante(self, inicio: float) -> float:
        return max(0.0, self.duracao_segundos - (time.monotonic() - inicio))

    def _buscar_texto_web(self, consulta: str, max_res: int = 3) -> list:
        trechos = []
        if HAS_DDGS:
            try:
                with DDGS() as ddgs:
                    for r in ddgs.text(consulta, region="pt-br", max_results=max_res):
                        corpo = r.get("body") or ""
                        titulo = r.get("title") or ""
                        url = r.get("href") or r.get("link") or ""
                        if corpo:
                            trechos.append(f"{titulo}: {corpo}")
                        if url.startswith("http"):
                            txt = self._ler_pagina_rapida(url)
                            if txt:
                                trechos.append(txt)
            except Exception:
                pass
        return trechos

    def _ler_pagina_rapida(self, url: str) -> str:
        try:
            with requests.get(url, headers=self.headers, timeout=(2.5, 4.0), stream=True) as resp:
                if resp.status_code != 200:
                    return ""
                ctype = resp.headers.get("Content-Type", "").lower()
                if "text/html" not in ctype and "text/plain" not in ctype:
                    return ""
                chunks = []
                lidos = 0
                for chunk in resp.iter_content(chunk_size=8192, decode_unicode=True):
                    if chunk:
                        chunks.append(chunk)
                        lidos += len(chunk)
                        if lidos >= 200_000:
                            break
            soup = BeautifulSoup("".join(chunks), "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            linhas = [p.get_text(" ", strip=True) for p in soup.find_all(["p", "h2", "h3", "li"])]
            return "\n".join([l for l in linhas if len(l) > 35])[:5000]
        except Exception:
            return ""

    def _baixar_imagens_realismo(self, consulta: str, max_imgs: int = 4) -> list:
        os.makedirs(self.pasta_refs, exist_ok=True)
        urls = []
        if HAS_DDGS:
            try:
                with DDGS() as ddgs:
                    for r in ddgs.images(consulta, max_results=max_imgs * 3):
                        u = r.get("image") or r.get("thumbnail")
                        if u and u.startswith("http"):
                            urls.append(u)
            except Exception:
                pass

        salvas = []
        for idx, u in enumerate(urls):
            if len(salvas) >= max_imgs:
                break
            try:
                with requests.get(u, headers=self.headers, timeout=(2.5, 4.0), stream=True) as resp:
                    if resp.status_code != 200 or "image/" not in resp.headers.get("Content-Type", "").lower():
                        continue
                    buf = BytesIO()
                    lidos = 0
                    for chunk in resp.iter_content(chunk_size=8192):
                        if chunk:
                            buf.write(chunk)
                            lidos += len(chunk)
                            if lidos > 2_000_000:
                                buf = None
                                break
                    if buf is None:
                        continue
                    buf.seek(0)
                    im = Image.open(buf).convert("RGB")
                    if im.width < 80 or im.height < 80:
                        continue
                    im.thumbnail((512, 512))
                    nome = f"realismo_{len(self.imagens_aprendidas) + len(salvas) + 1}_{idx}.png"
                    caminho = os.path.join(self.pasta_refs, nome)
                    im.save(caminho, format="PNG")
                    salvas.append(caminho)
            except Exception:
                continue
        return salvas

    def _alvo_tracos_da_imagem(self, img_64: Image.Image) -> torch.Tensor:
        arr = np.asarray(img_64, dtype=np.float32) / 255.0
        bordas = np.asarray(img_64.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0

        n = self.rede.num_tracos
        alvo = np.zeros((n, 8), dtype=np.float32)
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

    def _treinar_sobre_imagem(self, caminho_img: str, inicio_global: float, passos_bloco: int = 80):
        try:
            img_real = Image.open(caminho_img).convert("RGB")
        except Exception:
            return
        img_64 = img_real.resize((64, 64))
        entrada = torch.tensor(
            np.asarray(img_64, dtype=np.float32).flatten() / 255.0,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        alvo = self._alvo_tracos_da_imagem(img_64)
        criterio = nn.MSELoss()

        self.rede.train()
        for _ in range(passos_bloco):
            if self._tempo_restante(inicio_global) <= 0:
                break
            self.otimizador.zero_grad()
            pred = self.rede(entrada)
            loss = criterio(pred, alvo)
            loss.backward()
            self.otimizador.step()

    def executar_10_minutos(self):
        """
        Mantém a IA pesquisando técnicas de arte realista, baixando imagens de referência
        e recriando/treinando os traços continuamente até completar exatamente 10 minutos.
        """
        inicio = time.monotonic()
        print("=" * 68)
        print("  TREINAMENTO ESPECIAL DE 10 MINUTOS — ARTE REALISTA & RECRIAÇÃO")
        print(f"  Duração configurada: {self.duracao_segundos}s ({self.duracao_segundos // 60} min)")
        print("  O programa só encerra após completar os 10 minutos.")
        print("=" * 68)

        ciclo = 0
        while self._tempo_restante(inicio) > 0:
            ciclo += 1
            restante = self._tempo_restante(inicio)
            decorrido = time.monotonic() - inicio
            print(f"\n--- Ciclo #{ciclo} | Decorrido: {decorrido:.1f}s | Restante: {restante:.1f}s ---")

            # 1. Pesquisa técnicas de arte realista
            topico_txt = TOPICOS_PESQUISA_REALISMO[(ciclo - 1) % len(TOPICOS_PESQUISA_REALISMO)]
            print(f"[Pesquisa Técnica] Buscando e lendo: '{topico_txt}'")
            novos_textos = self._buscar_texto_web(topico_txt, max_res=2)
            self.textos_aprendidos.extend(novos_textos)
            print(f"[Pesquisa Técnica] +{len(novos_textos)} trechos lidos (total acumulado: {len(self.textos_aprendidos)})")

            if self._tempo_restante(inicio) <= 0:
                break

            # 2. Busca e baixa imagens reais de arte realista para observar e recriar
            consulta_img = CONSULTAS_IMAGENS_REALISMO[(ciclo - 1) % len(CONSULTAS_IMAGENS_REALISMO)]
            novas_imgs = self._baixar_imagens_realismo(consulta_img, max_imgs=3)
            self.imagens_aprendidas.extend(novas_imgs)
            print(f"[Visão Realista] +{len(novas_imgs)} imagem(ns) baixada(s) (total: {len(self.imagens_aprendidas)})")

            # 3. Treina e recria em cima das imagens disponíveis até o tempo acabar ou completar o ciclo
            pool_imgs = self.imagens_aprendidas[-8:] if self.imagens_aprendidas else []
            if pool_imgs:
                for img_path in pool_imgs:
                    if self._tempo_restante(inicio) <= 0:
                        break
                    self._treinar_sobre_imagem(img_path, inicio, passos_bloco=90)

                if self._tempo_restante(inicio) > 0:
                    ultima_img = pool_imgs[-1]
                    img_64 = Image.open(ultima_img).convert("RGB").resize((64, 64))
                    entrada = torch.tensor(
                        np.asarray(img_64, dtype=np.float32).flatten() / 255.0,
                        dtype=torch.float32,
                        device=self.device,
                    ).unsqueeze(0)
                    self.rede.eval()
                    with torch.no_grad():
                        tracos = self.rede(entrada).squeeze(0).cpu().numpy()
                    recriacao = renderizar_tracos_realistas(tracos, largura=512, altura=512)
                    os.makedirs(self.pasta_saidas, exist_ok=True)
                    arq_recriacao = os.path.join(self.pasta_saidas, f"recriacao_realismo_ciclo_{ciclo}.png")
                    recriacao.save(arq_recriacao, quality=95)
                    print(f"[Recriação Realista] Obra de estudo salva em: {arq_recriacao}")
            else:
                # Se não houver imagem baixada ainda, aguarda brevemente verificando o relógio de 10 min
                time.sleep(min(2.0, self._tempo_restante(inicio)))

        tempo_total = time.monotonic() - inicio
        print("\n" + "=" * 68)
        print(f"TEMPO CONCLUÍDO! Total decorrido: {tempo_total:.1f}s (meta: {self.duracao_segundos}s).")
        print(f"Ciclos executados: {ciclo} | Fontes/trechos lidos: {len(self.textos_aprendidos)} | Imagens vistas: {len(self.imagens_aprendidas)}")
        print("=" * 68)

        # Salva pesos treinados do módulo de traços realistas e atualiza o cérebro se disponível
        pesos_tracos_path = os.path.join(RAIZ_PROJETO, "treinamentos especiais", "rede_realismo_10min.pt")
        torch.save(self.rede.state_dict(), pesos_tracos_path)
        print(f"[Salvamento] Pesos da rede de traços realistas salvos em: {pesos_tracos_path}")

        if HAS_CEREBRO and self.textos_aprendidos:
            try:
                caminho_zip = os.path.join(RAIZ_PROJETO, "ia_artista_memoria.zip")
                cerebro = CerebroIA(caminho_zip=caminho_zip)
                docs_formatados = [
                    {"fonte": "Treinamento Especial 10min Realismo", "conteudo": "\n".join(self.textos_aprendidos[-25:])}
                ]
                cerebro.aprender_tema_sob_demanda(tema="arte_realista_10min", docs_tema=docs_formatados)
                cerebro.salvar_em_zip()
            except Exception as e:
                print(f"[Aviso] Não foi possível atualizar o ZIP principal automaticamente: {e}")


if __name__ == "__main__":
    treinador = TreinadorRealismo10Minutos(duracao_segundos=600, num_tracos=240)
    treinador.executar_10_minutos()
