import urllib.parse
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from bs4 import BeautifulSoup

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


class PesquisadorAutonomo:
    """
    Pesquisador inteligente que investiga qualquer tema/objeto solicitado pelo usuário
    (aparência, estrutura, proporções, cores, contexto e detalhes visuais) na web,
    sem nenhum conteúdo pré-programado para o objeto.
    """

    def __init__(self):
        self.headers = {
            "User-Agent": "IAArtistaEducacional/1.0 (https://github.com/ia-artista; contato@exemplo.org) Python-Requests",
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
        }

    def gerar_consultas_inteligentes(self, pedido: str) -> list:
        """
        Expande o pedido do usuário em múltiplas consultas de busca inteligentes
        (fisionomia/estrutura, características visuais, cores/materiais e versão em inglês).
        """
        termo = pedido.strip()
        return [
            f"{termo} características aparência forma estrutura física",
            f"{termo} anatomia detalhes visuais cores textura",
            f"{termo} how it looks appearance structure details",
            f"{termo} physical characteristics visual features",
        ]

    def buscar_links_ddg(self, consulta: str, max_resultados: int = 4):
        urls = []
        if HAS_DDGS:
            try:
                with DDGS() as ddgs:
                    for r in ddgs.text(consulta, region="pt-br", max_results=max_resultados):
                        href = r.get("href") or r.get("link")
                        if href and href.startswith("http"):
                            urls.append((r.get("title", ""), href, r.get("body", "")))
            except Exception as e:
                print(f"[Pesquisa] Aviso busca web: {e}")

        if not urls:
            try:
                q = urllib.parse.quote_plus(consulta)
                resp = requests.get(
                    f"https://html.duckduckgo.com/html/?q={q}",
                    headers=self.headers,
                    timeout=(4, 6),
                )
                soup = BeautifulSoup(resp.text, "html.parser")
                for a in soup.select(".result__a")[:max_resultados]:
                    href = a.get("href", "")
                    if "uddg=" in href:
                        href = urllib.parse.unquote(href.split("uddg=")[1].split("&")[0])
                    if href.startswith("http"):
                        urls.append((a.get_text(strip=True), href, ""))
            except Exception:
                pass

        return urls

    def buscar_wikipedia(self, termo: str, lang: str = "pt"):
        resultados = []
        try:
            search_url = f"https://{lang}.wikipedia.org/w/api.php"
            params = {
                "action": "query",
                "list": "search",
                "srsearch": termo,
                "format": "json",
                "srlimit": 2,
            }
            resp = requests.get(search_url, params=params, headers=self.headers, timeout=(4, 6))
            if resp.status_code != 200 or not resp.text.strip().startswith("{"):
                return resultados

            data = resp.json()
            for item in data.get("query", {}).get("search", []):
                page_id = item["pageid"]
                extract_params = {
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": True,
                    "pageids": page_id,
                    "format": "json",
                }
                ext_resp = requests.get(search_url, params=extract_params, headers=self.headers, timeout=(4, 6))
                if ext_resp.status_code == 200 and ext_resp.text.strip().startswith("{"):
                    ext_r = ext_resp.json()
                    page_data = ext_r.get("query", {}).get("pages", {}).get(str(page_id), {})
                    texto = page_data.get("extract", "")
                    if texto:
                        resultados.append({
                            "fonte": f"Wikipedia ({lang}): {page_data.get('title', termo)}",
                            "conteudo": texto[:12000],
                        })
        except Exception as e:
            print(f"[Pesquisa] Aviso Wikipedia ({lang}): {e}")
        return resultados

    def extrair_texto_pagina(self, url: str) -> str:
        try:
            with requests.get(url, headers=self.headers, timeout=(3, 5), stream=True) as resp:
                if resp.status_code != 200:
                    return ""
                content_type = resp.headers.get("Content-Type", "").lower()
                if "text/html" not in content_type and "text/plain" not in content_type:
                    return ""

                chunks = []
                bytes_lidos = 0
                limite_bytes = 350 * 1024
                for chunk in resp.iter_content(chunk_size=8192, decode_unicode=True):
                    if chunk:
                        chunks.append(chunk)
                        bytes_lidos += len(chunk)
                        if bytes_lidos >= limite_bytes:
                            break
                html = "".join(chunks)

            soup = BeautifulSoup(html, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            paragrafos = [p.get_text(" ", strip=True) for p in soup.find_all(["p", "h1", "h2", "h3", "li"])]
            texto = "\n".join([p for p in paragrafos if len(p) > 35])
            return texto[:10000]
        except Exception:
            return ""

    def _processar_link(self, item):
        titulo, url, snippet = item
        texto = self.extrair_texto_pagina(url)
        if len(texto) > 200:
            return ("full", titulo, url, texto)
        elif snippet:
            return ("snippet", titulo, url, snippet)
        return None

    def pesquisar_tema_completo(self, topico: str, subconsultas: list = None):
        """
        Executa pesquisa inteligente sobre o tópico pedido pelo usuário.
        Se `subconsultas` não for passado, gera consultas automaticamente para investigar
        tudo sobre o que o usuário quer desenhar.
        """
        if subconsultas is None:
            subconsultas = self.gerar_consultas_inteligentes(topico)

        print(f"\n{'='*60}")
        print(f"[PESQUISA INTELIGENTE] Investigando tudo sobre: {topico.upper()}")
        print(f"{'='*60}")

        conhecimento_coletado = []

        termo_base = topico.split()[0] if topico else topico
        for lang in ["pt", "en"]:
            for consulta_wiki in dict.fromkeys([termo_base, topico]):
                wiki_docs = self.buscar_wikipedia(consulta_wiki, lang=lang)
                for doc in wiki_docs:
                    if not any(d["fonte"] == doc["fonte"] for d in conhecimento_coletado):
                        print(f"  -> Lido artigo: {doc['fonte']} ({len(doc['conteudo'])} caracteres)")
                        conhecimento_coletado.append(doc)

        todos_links = []
        urls_vistas = set()
        for consulta in subconsultas:
            print(f"  -> Busca inteligente: '{consulta}'...")
            links = self.buscar_links_ddg(consulta, max_resultados=4)
            for titulo, url, snippet in links:
                if url not in urls_vistas:
                    urls_vistas.add(url)
                    todos_links.append((titulo, url, snippet))

        print(f"  -> Lendo {len(todos_links)} páginas em paralelo...")
        with ThreadPoolExecutor(max_workers=6) as executor:
            futuros = [executor.submit(self._processar_link, item) for item in todos_links]
            for fut in as_completed(futuros):
                res = fut.result()
                if res:
                    tipo, titulo, url, conteudo = res
                    if tipo == "full":
                        print(f"     [+] Extraído ({len(conteudo)} chars): {titulo[:55]}...")
                    conhecimento_coletado.append({
                        "fonte": f"{titulo} ({url})",
                        "conteudo": conteudo
                    })

        total_chars = sum(len(c["conteudo"]) for c in conhecimento_coletado)
        print(f"[PESQUISA INTELIGENTE] Concluída! {len(conhecimento_coletado)} fontes ({total_chars} caracteres).")
        return conhecimento_coletado
