import os
import sys
import time
import math
import warnings
from io import BytesIO
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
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

RAIZ_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, RAIZ_PROJETO)

from cerebro_ia import CerebroIA


TOPICOS_PESQUISA_REALISMO = [
    "arte realista técnicas pintura luz sombra volume chiaroscuro",
    "how to draw realistic art shading values form shadow midtones",
    "pintura realista degradê tonal textura reflexo especular",
    "realistic painting layers blocking form edges highlights",
]

CONSULTAS_IMAGENS_REALISMO = [
    "realistic oil painting portrait light shadow",
    "realistic still life painting chiaroscuro",
    "realistic digital painting lighting volume",
]


class RedePinceladasHiperRealistas(nn.Module):
    def __init__(self, num_pinceladas: int = 360, hidden_dim: int = 512):
        super().__init__()
        self.num_pinceladas = num_pinceladas
        entrada_dim = 64 * 64 * 3 * 2
        self.net = nn.Sequential(
            nn.Linear(entrada_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_pinceladas * 9),
            nn.Sigmoid(),
        )

    def forward(self, ref_flat, atual_flat):
        x = torch.cat([ref_flat, atual_flat], dim=-1)
        out = self.net(x)
        return out.view(-1, self.num_pinceladas, 9)


def renderizar_hiper_suave(
    pinceladas_np: np.ndarray,
    img_base_suave: Image.Image,
    largura: int = 512,
    altura: int = 512,
) -> Image.Image:
    canvas = img_base_suave.resize((largura, altura), Image.Resampling.LANCZOS).convert("RGBA")
    camada = Image.new("RGBA", (largura, altura), (0, 0, 0, 0))
    draw = ImageDraw.Draw(camada)

    for p in pinceladas_np:
        cx = float(p[0]) * largura
        cy = float(p[1]) * altura
        comp = 2.0 + float(p[2]) * 8.0
        esp = 1 if float(p[3]) < 0.65 else 2
        ang = float(p[4]) * math.pi * 2.0
        r = int(np.clip(float(p[5]) * 255, 0, 255))
        g = int(np.clip(float(p[6]) * 255, 0, 255))
        b = int(np.clip(float(p[7]) * 255, 0, 255))
        alfa = int(np.clip(45 + float(p[8]) * 120, 35, 175))

        dx = math.cos(ang) * comp * 0.5
        dy = math.sin(ang) * comp * 0.5
        draw.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=(r, g, b, alfa), width=esp)

    combinada = Image.alpha_composite(canvas, camada).convert("RGB")
    blur_leve = combinada.filter(ImageFilter.GaussianBlur(radius=1.2))
    arr_c = np.asarray(combinada, dtype=np.float32)
    arr_b = np.asarray(blur_leve, dtype=np.float32)
    mescla = np.clip(arr_c * 0.45 + arr_b * 0.55, 0, 255).astype(np.uint8)
    return ImageEnhance.Sharpness(Image.fromarray(mescla, mode="RGB")).enhance(1.10)


class TreinadorHiperRealismo10Minutos:
    def __init__(self, duracao_segundos: int = 600, num_pinceladas: int = 360, lr: float = 1.2e-3):
        self.duracao_segundos = duracao_segundos
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rede = RedePinceladasHiperRealistas(num_pinceladas=num_pinceladas).to(self.device)
        self.otimizador = optim.AdamW(self.rede.parameters(), lr=lr, weight_decay=1e-4)
        self.cerebro = CerebroIA(caminho_zip=os.path.join(RAIZ_PROJETO, "ia_artista_memoria.zip"))
        self.headers = {
            "User-Agent": "IAArtistaHiperRealismo/4.0 (https://github.com/ia-artista; contato@exemplo.org) Python-Requests",
            "Accept": "text/html,application/xhtml+xml,application/json,image/*;q=0.9,*/*;q=0.8",
            "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
        }
        self.pasta_refs = os.path.join(RAIZ_PROJETO, "imagens_referencia", "hiper_realismo_10min")
        self.pasta_saidas = os.path.join(RAIZ_PROJETO, "desenhos_gerados")
        self.textos_aprendidos = []
        self.imagens_aprendidas = []
        self.avaliacoes_sessao = []

    def _tempo_restante(self, inicio: float) -> float:
        return max(0.0, self.duracao_segundos - (time.monotonic() - inicio))

    def _buscar_texto_web(self, consulta: str, max_res: int = 2) -> list:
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
            return "\n".join([l for l in linhas if len(l) > 35])[:4000]
        except Exception:
            return ""

    def _baixar_imagens(self, consulta: str, max_imgs: int = 2) -> list:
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
                    if im.width < 120 or im.height < 120:
                        continue
                    im.thumbnail((512, 512))
                    nome = f"ref_hiper_{len(self.imagens_aprendidas) + len(salvas) + 1}_{idx}.png"
                    caminho = os.path.join(self.pasta_refs, nome)
                    im.save(caminho, format="PNG")
                    salvas.append(caminho)
            except Exception:
                continue
        return salvas

    def _alvo_pinceladas_bordas(self, img_64: Image.Image, mapa_erro_64: np.ndarray = None) -> torch.Tensor:
        arr = np.asarray(img_64, dtype=np.float32) / 255.0
        gray = np.asarray(img_64.convert("L"), dtype=np.float32) / 255.0
        bordas = np.asarray(img_64.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
        gy, gx = np.gradient(gray)
        angulos = (np.arctan2(gy, gx) + math.pi * 0.5) % (math.pi * 2.0)

        n = self.rede.num_pinceladas
        alvo = np.zeros((n, 9), dtype=np.float32)

        yy, xx = np.mgrid[0:64, 0:64]
        miolo = ((xx > 5) & (xx < 59) & (yy > 5) & (yy < 59)).astype(np.float32)
        pesos = np.where(bordas > 0.14, (bordas ** 1.5) * miolo, 0.005)
        if mapa_erro_64 is not None:
            pesos = pesos * (0.4 + 0.8 * mapa_erro_64)
        pesos = pesos.flatten()
        pesos /= pesos.sum()

        indices = np.random.choice(64 * 64, size=n, replace=True, p=pesos)
        for i, idx in enumerate(indices):
            r = idx // 64
            c = idx % 64
            b_val = bordas[r, c]
            alvo[i, 0] = c / 64.0
            alvo[i, 1] = r / 64.0
            alvo[i, 2] = np.clip(0.15 + b_val * 0.5, 0.1, 0.7)
            alvo[i, 3] = 0.2 if b_val < 0.3 else 0.8
            alvo[i, 4] = float(angulos[r, c]) / (math.pi * 2.0)
            alvo[i, 5:8] = arr[r, c]
            alvo[i, 8] = np.clip(0.35 + b_val * 0.5, 0.25, 0.75)

        return torch.tensor(alvo, dtype=torch.float32, device=self.device).unsqueeze(0)

    def _treinar_hiper_com_autovisao(self, caminho_img: str, inicio_global: float, passos: int = 160):
        try:
            img_real = Image.open(caminho_img).convert("RGB")
        except Exception:
            return None

        img_64 = img_real.resize((64, 64), Image.Resampling.LANCZOS)
        sub_suave = img_real.resize((256, 256), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=2.5))

        ref_flat = torch.tensor(
            np.asarray(img_64, dtype=np.float32).flatten() / 255.0,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        alvo = self._alvo_pinceladas_bordas(img_64)
        criterio = nn.MSELoss()
        desenho_atual_pil = sub_suave.copy()
        ultima_avaliacao = None

        for passo in range(1, passos + 1):
            if self._tempo_restante(inicio_global) <= 0:
                break

            atual_64 = desenho_atual_pil.resize((64, 64), Image.Resampling.LANCZOS)
            atual_flat = torch.tensor(
                np.asarray(atual_64, dtype=np.float32).flatten() / 255.0,
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)

            self.rede.train()
            self.otimizador.zero_grad()
            pred = self.rede(ref_flat, atual_flat)
            loss = criterio(pred, alvo)
            loss.backward()
            self.otimizador.step()

            if passo == 1 or passo % 40 == 0 or passo == passos:
                self.rede.eval()
                with torch.no_grad():
                    tracos_np = self.rede(ref_flat, atual_flat).squeeze(0).cpu().numpy()
                desenho_atual_pil = renderizar_hiper_suave(tracos_np, sub_suave, largura=256, altura=256)
                ultima_avaliacao = self.cerebro.ver_e_avaliar_proprio_desenho(
                    desenho_pil=desenho_atual_pil,
                    imagem_referencia_pil=img_real,
                    tema="treino_hiper_realismo_10min",
                    etapa=f"passo_{passo}",
                    retornar_mapa_erro=True,
                )
                mapa_erro = ultima_avaliacao.get("mapa_erro_espacial")
                if mapa_erro is not None:
                    mapa_64 = np.asarray(
                        Image.fromarray(np.clip(mapa_erro * 255, 0, 255).astype(np.uint8)).resize((64, 64)),
                        dtype=np.float32,
                    ) / 255.0
                    alvo = self._alvo_pinceladas_bordas(img_64, mapa_erro_64=mapa_64)

                aval_limpa = {k: v for k, v in ultima_avaliacao.items() if k != "mapa_erro_espacial"}
                self.avaliacoes_sessao.append(aval_limpa)

        return ultima_avaliacao, sub_suave

    def executar_10_minutos(self):
        inicio = time.monotonic()
        print("=" * 72)
        print("  TREINAMENTO HIPER-REALISMO 10 MINUTOS — BLENDING & DETALHE SELETIVO")
        print(f"  Duração configurada: {self.duracao_segundos}s ({self.duracao_segundos // 60} min)")
        print("  O programa só encerra após completar os 10 minutos.")
        print("=" * 72)

        ciclo = 0
        while self._tempo_restante(inicio) > 0:
            ciclo += 1
            restante = self._tempo_restante(inicio)
            decorrido = time.monotonic() - inicio
            print(f"\n--- Ciclo #{ciclo} | Decorrido: {decorrido:.1f}s | Restante: {restante:.1f}s ---")

            topico_txt = TOPICOS_PESQUISA_REALISMO[(ciclo - 1) % len(TOPICOS_PESQUISA_REALISMO)]
            print(f"[Pesquisa Técnica] Estudando: '{topico_txt}'")
            novos_textos = self._buscar_texto_web(topico_txt, max_res=2)
            self.textos_aprendidos.extend(novos_textos)

            if self._tempo_restante(inicio) <= 0:
                break

            consulta_img = CONSULTAS_IMAGENS_REALISMO[(ciclo - 1) % len(CONSULTAS_IMAGENS_REALISMO)]
            novas_imgs = self._baixar_imagens(consulta_img, max_imgs=2)
            self.imagens_aprendidas.extend(novas_imgs)
            print(f"[Visão] +{len(novas_imgs)} referência(s) baixada(s) (total: {len(self.imagens_aprendidas)})")

            if self.imagens_aprendidas:
                img_alvo_path = self.imagens_aprendidas[-1]
                res = self._treinar_hiper_com_autovisao(img_alvo_path, inicio, passos=160)

                if res and self._tempo_restante(inicio) > 0:
                    aval, sub_suave = res
                    print(
                        f"  [Auto-Visão Hiper] Similaridade visual: {aval.get('similaridade_visual_pct')}% "
                        f"| MAE cor: {aval.get('mae_cor')} | Erro bordas: {aval.get('erro_bordas')}"
                    )

                    img_real = Image.open(img_alvo_path).convert("RGB")
                    img_64 = img_real.resize((64, 64), Image.Resampling.LANCZOS)
                    ref_flat = torch.tensor(
                        np.asarray(img_64, dtype=np.float32).flatten() / 255.0,
                        dtype=torch.float32,
                        device=self.device,
                    ).unsqueeze(0)

                    self.rede.eval()
                    with torch.no_grad():
                        tracos_np = self.rede(ref_flat, ref_flat).squeeze(0).cpu().numpy()

                    obra = renderizar_hiper_suave(tracos_np, sub_suave, largura=512, altura=512)
                    os.makedirs(self.pasta_saidas, exist_ok=True)
                    arq_obra = os.path.join(self.pasta_saidas, f"hiperrealist_ciclo_{ciclo}.png")
                    obra.save(arq_obra, quality=97)
                    print(f"  [Estudo Hiper-Realista] Salvo em: {arq_obra}")
            else:
                time.sleep(min(2.0, self._tempo_restante(inicio)))

        tempo_total = time.monotonic() - inicio
        media_sim = (
            np.mean([a.get("similaridade_visual_pct", 0.0) for a in self.avaliacoes_sessao])
            if self.avaliacoes_sessao
            else 0.0
        )
        print("\n" + "=" * 72)
        print(f"TEMPO DE 10 MINUTOS CONCLUÍDO! Decorrido: {tempo_total:.1f}s.")
        print(f"Ciclos: {ciclo} | Imagens vistas: {len(self.imagens_aprendidas)} | Similaridade média: {media_sim:.2f}%")
        print("=" * 72)

        pesos_path = os.path.join(RAIZ_PROJETO, "treinamentos especiais", "rede_hiper_realismo_10min.pt")
        torch.save(self.rede.state_dict(), pesos_path)
        print(f"[Salvamento] Pesos hiper-realistas salvos em: {pesos_path}")

        if self.textos_aprendidos:
            docs_formatados = [
                {"fonte": "Treinamento Hiper-Realismo 10min", "conteudo": "\n".join(self.textos_aprendidos[-25:])}
            ]
            self.cerebro.aprender_tema_sob_demanda(tema="arte_hiper_realista_10min", docs_tema=docs_formatados)
        self.cerebro.salvar_em_zip()


if __name__ == "__main__":
    treinador = TreinadorHiperRealismo10Minutos(duracao_segundos=600, num_pinceladas=360)
    treinador.executar_10_minutos()
