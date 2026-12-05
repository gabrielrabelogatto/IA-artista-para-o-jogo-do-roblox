import time
import urllib.parse
import requests
from bs4 import BeautifulSoup

try:
    from duckduckgo_search import DDGS
    HAS_DDGS = True
except ImportError:
    HAS_DDGS = False


class PesquisadorAutonomo:
    """
    Módulo responsável por pesquisar livremente na internet sobre qualquer tema
    (fisionomia de objetos/animais, técnicas de arte realista, etc.)
    sem nenhum texto pré-pronto embutido no código.
    """

    def __init__(self):
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/122.0.0.0 Safari/537.36"
            )
        }

    def buscar_links_ddg(self, consulta: str, max_resultados: int = 6):
        urls = []
        if HAS_DDGS:
            try:
                with DDGS() as ddgs:
                    for r in ddgs.text(consulta, region="pt-br", max_results=max_resultados):
                        href = r.get("href") or r.get("link")
                        if href and href.startswith("http"):
                            urls.append((r.get("title", ""), href, r.get("body", "")))
            except Exception as e:
                print(f"[Pesquisa] Aviso DDG API: {e}")

        # Fallback HTML DuckDuckGo caso necessário
        if not urls:
            try:
                q = urllib.parse.quote_plus(consulta)
                resp = requests.get(f"https://html.duckduckgo.com/html/?q={q}", headers=self.headers, timeout=15)
                soup = BeautifulSoup(resp.text, "html.parser")
                for a in soup.select(".result__a")[:max_resultados]:
                    href = a.get("href", "")
                    if "uddg=" in href:
                        href = urllib.parse.unquote(href.split("uddg=")[1].split("&")[0])
                    if href.startswith("http"):
                        urls.append((a.get_text(strip=True), href, ""))
            except Exception as e:
                print(f"[Pesquisa] Falha no fallback HTML: {e}")

        return urls

    def buscar_wikipedia(self, termo: str, lang: str = "pt"):
        """Consulta a API aberta da Wikipedia para obter artigos completos dinamicamente."""
        resultados = []
        try:
            search_url = f"https://{lang}.wikipedia.org/w/api.php"
            params = {
                "action": "query",
                "list": "search",
                "srsearch": termo,
                "format": "json",
                "srlimit": 3,
            }
            r = requests.get(search_url, params=params, headers=self.headers, timeout=15).json()
            for item in r.get("query", {}).get("search", []):
                page_id = item["pageid"]
                extract_params = {
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": True,
                    "pageids": page_id,
                    "format": "json",
                }
                ext_r = requests.get(search_url, params=extract_params, headers=self.headers, timeout=15).json()
                page_data = ext_r.get("query", {}).get("pages", {}).get(str(page_id), {})
                texto = page_data.get("extract", "")
                if texto:
                    resultados.append({
                        "fonte": f"Wikipedia ({lang}): {page_data.get('title', termo)}",
                        "conteudo": texto[:12000]
                    })
        except Exception as e:
            print(f"[Pesquisa] Erro Wikipedia ({lang}): {e}")
        return resultados

    def extrair_texto_pagina(self, url: str) -> str:
        try:
            resp = requests.get(url, headers=self.headers, timeout=12)
            if resp.status_code != 200:
                return ""
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            paragrafos = [p.get_text(" ", strip=True) for p in soup.find_all(["p", "h1", "h2", "h3", "li"])]
            texto = "\n".join([p for p in paragrafos if len(p) > 35])
            return texto[:10000]
        except Exception:
            return ""

    def pesquisar_tema_completo(self, topico: str, subconsultas: list):
        """
        Executa uma varredura completa na web sobre o tópico e suas subconsultas,
        retornando todo o conhecimento bruto coletado para a IA processar e aprender.
        """
        print(f"\n{'='*60}")
        print(f"[IA PESQUISANDO] Iniciando pesquisa profunda sobre: {topico.upper()}")
        print(f"{'='*60}")

        conhecimento_coletado = []

        # 1. Busca enciclopédica aberta (PT e EN para máxima profundidade)
        for lang in ["pt", "en"]:
            wiki_docs = self.buscar_wikipedia(topico, lang=lang)
            for doc in wiki_docs:
                print(f"  -> Lido artigo: {doc['fonte']} ({len(doc['conteudo'])} caracteres)")
                conhecimento_coletado.append(doc)

        # 2. Busca aberta na Web por múltiplas frentes
        for consulta in subconsultas:
            print(f"  -> Buscando na web: '{consulta}'...")
            links = self.buscar_links_ddg(consulta, max_resultados=4)
            for titulo, url, snippet in links:
                texto = self.extrair_texto_pagina(url)
                if len(texto) > 200:
                    print(f"     [+] Extraído ({len(texto)} chars): {titulo[:55]}...")
                    conhecimento_coletado.append({
                        "fonte": f"{titulo} ({url})",
                        "conteudo": texto
                    })
                elif snippet:
                    conhecimento_coletado.append({
                        "fonte": f"{titulo} ({url})",
                        "conteudo": snippet
                    })
                time.sleep(0.5)

        total_chars = sum(len(c["conteudo"]) for c in conhecimento_coletado)
        print(f"[IA PESQUISANDO] Pesquisa concluída! {len(conhecimento_coletado)} fontes lidas ({total_chars} caracteres).")
        return conhecimento_coletado
