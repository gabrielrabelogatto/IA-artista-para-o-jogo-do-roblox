import os
import json
import zipfile
import re
from collections import Counter
import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.optim as optim


class RedeNeuralArtista(nn.Module):
    def __init__(self, input_dim: int = 136, hidden_dim: int = 256, output_dim: int = 48):
        super().__init__()
        self.encoder_conhecimento = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.planejador_realismo = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        h = self.encoder_conhecimento(x)
        return self.planejador_realismo(h)


class CerebroIA:
    def __init__(self, caminho_zip: str = "ia_artista_memoria.zip"):
        self.caminho_zip = caminho_zip
        self.vocab = {}
        self.base_conhecimento = {
            "baleias": [],
            "arte_realista": []
        }
        self.conceitos_extraidos = {
            "anatomia_baleia": {},
            "tecnicas_realismo": {},
            "elementos_compreendidos": {},
            "analise_visual": {},
            "historico_autovisao": []
        }
        self.modelo = RedeNeuralArtista(input_dim=136, hidden_dim=256, output_dim=48)
        self.treinada = False

        if os.path.exists(self.caminho_zip):
            self.carregar_de_zip()
        else:
            print("[CÉREBRO IA] Nenhuma IA encontrada. Criando uma nova mente neural do zero...")

    def _tokenizar(self, texto: str):
        return re.findall(r"[a-zA-Zà-úÀ-Ú]{3,}", texto.lower())

    def extrair_conceitos_das_pesquisas(self, docs_baleias: list, docs_arte: list):
        self.base_conhecimento["baleias"] = docs_baleias
        self.base_conhecimento["arte_realista"] = docs_arte

        texto_baleias = " ".join(d["conteudo"] for d in docs_baleias)
        texto_arte = " ".join(d["conteudo"] for d in docs_arte)

        tokens_b = self._tokenizar(texto_baleias)
        tokens_a = self._tokenizar(texto_arte)

        cont_b = Counter(tokens_b)
        cont_a = Counter(tokens_a)

        top_b = [w for w, _ in cont_b.most_common(64)]
        top_a = [w for w, _ in cont_a.most_common(64)]
        palavras_unicas = list(dict.fromkeys(top_b + top_a))[:128]
        self.vocab = {w: idx for idx, w in enumerate(palavras_unicas)}

        def densidade(contador, total, termos):
            if total == 0:
                return 0.5
            soma = sum(contador.get(t, 0) for t in termos)
            return float(np.clip(soma / (total * 0.008 + 1e-5), 0.15, 0.98))

        tb = len(tokens_b)
        ta = len(tokens_a)

        self.conceitos_extraidos["anatomia_baleia"] = {
            "hidrodinamica_corpo": densidade(cont_b, tb, ["corpo", "body", "hidrodinâmico", "streamlined", "alongado", "grande", "large", "cetáceo", "cetacean"]),
            "nadadeira_caudal": densidade(cont_b, tb, ["cauda", "tail", "fluke", "nadadeira", "horizontal", "propulsão"]),
            "nadadeiras_peitorais": densidade(cont_b, tb, ["peitoral", "pectoral", "flipper", "nadadeiras", "lateral", "jubarte", "humpback"]),
            "pregas_ventrais": densidade(cont_b, tb, ["ventral", "garganta", "throat", "grooves", "pregas", "baleen", "barbatanas"]),
            "dorso_espiraculo": densidade(cont_b, tb, ["dorso", "dorsal", "espiráculo", "blowhole", "cabeça", "head", "rostro"]),
            "ambiente_marinho": densidade(cont_b, tb, ["oceano", "ocean", "mar", "sea", "água", "water", "profundo", "deep", "mergulho"])
        }

        self.conceitos_extraidos["tecnicas_realismo"] = {
            "luz_e_sombra": densidade(cont_a, ta, ["luz", "light", "sombra", "shadow", "chiaroscuro", "contraste", "contrast", "iluminação", "lighting"]),
            "degrade_tonal": densidade(cont_a, ta, ["tom", "tone", "valor", "value", "gradiente", "gradient", "suave", "blending", "transição"]),
            "textura_detalhe": densidade(cont_a, ta, ["textura", "texture", "detalhe", "detail", "pele", "skin", "superfície", "surface", "poros"]),
            "perspectiva_volume": densidade(cont_a, ta, ["volume", "3d", "perspectiva", "perspective", "profundidade", "depth", "forma", "form"]),
            "reflexo_especular": densidade(cont_a, ta, ["reflexo", "reflection", "brilho", "highlight", "especular", "specular", "úmido"])
        }

        print("\n[CÉREBRO IA] Conceitos sintetizados a partir das pesquisas:")
        print("  -> Anatomia da Baleia:", json.dumps(self.conceitos_extraidos["anatomia_baleia"], indent=4))
        print("  -> Técnicas de Realismo:", json.dumps(self.conceitos_extraidos["tecnicas_realismo"], indent=4))

    def _vetorizar_conhecimento(self, variacao_seed: int = 0) -> torch.Tensor:
        vec = np.zeros(136, dtype=np.float32)

        todos_tokens = self._tokenizar(
            " ".join(d["conteudo"] for d in self.base_conhecimento.get("baleias", [])) + " " +
            " ".join(d["conteudo"] for d in self.base_conhecimento.get("arte_realista", []))
        )
        cont = Counter(todos_tokens)
        max_c = max(cont.values()) if cont else 1
        for w, idx in self.vocab.items():
            if idx < 128:
                vec[idx] = cont.get(w, 0) / max_c

        anat = list(self.conceitos_extraidos.get("anatomia_baleia", {}).values())
        real = list(self.conceitos_extraidos.get("tecnicas_realismo", {}).values())
        extras = (anat + real)[:8]
        for i, val in enumerate(extras):
            vec[128 + i] = float(val)

        rng = np.random.default_rng(seed=42 + variacao_seed * 17)
        ruido = rng.normal(0, 0.04, size=136).astype(np.float32)
        vec = np.clip(vec + ruido, 0.0, 1.0)
        return torch.tensor(vec).unsqueeze(0)

    def treinar_rede_neural(self, epocas: int = 350):
        print(f"\n[CÉREBRO IA] Iniciando treinamento da Rede Neural ({epocas} épocas)...")
        optimizer = optim.AdamW(self.modelo.parameters(), lr=0.003, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        anat = self.conceitos_extraidos["anatomia_baleia"]
        real = self.conceitos_extraidos["tecnicas_realismo"]

        alvo_base = np.zeros(48, dtype=np.float32)
        alvo_base[0:4] = anat.get("hidrodinamica_corpo", 0.7)
        alvo_base[4:8] = anat.get("nadadeira_caudal", 0.65)
        alvo_base[8:12] = anat.get("nadadeiras_peitorais", 0.75)
        alvo_base[12:16] = anat.get("pregas_ventrais", 0.6)
        alvo_base[16:21] = real.get("luz_e_sombra", 0.8)
        alvo_base[21:26] = real.get("degrade_tonal", 0.75)
        alvo_base[26:31] = real.get("textura_detalhe", 0.7)
        alvo_base[31:36] = real.get("perspectiva_volume", 0.75)
        alvo_base[36:42] = real.get("reflexo_especular", 0.7)
        alvo_base[42:48] = anat.get("ambiente_marinho", 0.8)

        self.modelo.train()
        for epoca in range(1, epocas + 1):
            x = self._vetorizar_conhecimento(variacao_seed=epoca)
            y_target = torch.tensor(
                np.clip(alvo_base + np.random.normal(0, 0.02, 48).astype(np.float32), 0.05, 0.98)
            ).unsqueeze(0)

            optimizer.zero_grad()
            pred = self.modelo(x)
            loss = loss_fn(pred, y_target)
            loss.backward()
            optimizer.step()

            if epoca % 70 == 0 or epoca == 1:
                print(f"  -> Época {epoca:03d}/{epocas} | Erro de Reconstrução Artística (Loss): {loss.item():.6f}")

        self.treinada = True
        print("[CÉREBRO IA] Treinamento concluído! A IA internalizou a anatomia e o realismo.")

    def gerar_parametros_pintura(self, indice_desenho: int) -> np.ndarray:
        self.modelo.eval()
        with torch.no_grad():
            x = self._vetorizar_conhecimento(variacao_seed=indice_desenho * 100)
            saida = self.modelo(x).squeeze(0).numpy()
        return saida

    def salvar_em_zip(self):
        print(f"\n[CÉREBRO IA] Salvando toda a rede neural e conhecimento em '{self.caminho_zip}'...")
        temp_weights = "_temp_rede_neural.pt"
        temp_meta = "_temp_conhecimento.json"

        torch.save(self.modelo.state_dict(), temp_weights)
        meta = {
            "treinada": self.treinada,
            "vocab": self.vocab,
            "conceitos_extraidos": self.conceitos_extraidos,
            "fontes_pesquisadas": {
                "baleias": [d["fonte"] for d in self.base_conhecimento.get("baleias", [])],
                "arte_realista": [d["fonte"] for d in self.base_conhecimento.get("arte_realista", [])],
            },
            "resumo_textos_aprendidos": {
                "baleias": [d["conteudo"][:1500] for d in self.base_conhecimento.get("baleias", [])],
                "arte_realista": [d["conteudo"][:1500] for d in self.base_conhecimento.get("arte_realista", [])],
            }
        }

        def _sanitizar_json(obj):
            if isinstance(obj, dict):
                return {str(k): _sanitizar_json(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_sanitizar_json(v) for v in obj]
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.floating, np.integer)):
                return obj.item()
            return obj

        with open(temp_meta, "w", encoding="utf-8") as f:
            json.dump(_sanitizar_json(meta), f, ensure_ascii=False, indent=2)

        with zipfile.ZipFile(self.caminho_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(temp_weights, arcname="rede_neural_artista.pt")
            zf.write(temp_meta, arcname="conhecimento_aprendido.json")

        os.remove(temp_weights)
        os.remove(temp_meta)
        print(f"[CÉREBRO IA] Arquivo '{self.caminho_zip}' salvo com sucesso!")

    def carregar_de_zip(self):
        print(f"[CÉREBRO IA] Carregando IA existente de '{self.caminho_zip}'...")
        with zipfile.ZipFile(self.caminho_zip, "r") as zf:
            with zf.open("rede_neural_artista.pt") as f_pt:
                try:
                    state = torch.load(f_pt, map_location="cpu", weights_only=True)
                except Exception:
                    f_pt.seek(0)
                    state = torch.load(f_pt, map_location="cpu", weights_only=False)
                self.modelo.load_state_dict(state)
            with zf.open("conhecimento_aprendido.json") as f_json:
                meta = json.load(f_json)
                self.treinada = meta.get("treinada", True)
                self.vocab = meta.get("vocab", {})
                self.conceitos_extraidos = meta.get("conceitos_extraidos", self.conceitos_extraidos)
        print("[CÉREBRO IA] Memória e Rede Neural restauradas com sucesso!")

    def identificar_elementos_no_texto(self, texto: str, limite: int = 3) -> list:
        candidatos = [
            "olhos", "rosto", "face", "cabelo", "barba", "mãos", "braços",
            "cauda", "nadadeira", "asas", "bico", "orelhas", "pele", "corpo"
        ]
        tokens = set(self._tokenizar(texto))
        encontrados = [c for c in candidatos if c in tokens]
        return encontrados[:limite]

    def registrar_compreensao_elementos(self, elementos_info: dict):
        self.conceitos_extraidos["elementos_compreendidos"] = elementos_info

    def _mascara_area(self, h: int, w: int, usar_moldura: bool = False) -> np.ndarray:
        """
        Por padrão (usar_moldura=False), retorna 1.0 em toda a imagem para usar a imagem INTEIRA.
        Quando usar_moldura=True, aplica máscara de borda/moldura suave.
        """
        if not usar_moldura:
            return np.ones((h, w), dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        mx = np.clip((xx - w * 0.06) / (w * 0.88), 0.0, 1.0)
        my = np.clip((yy - h * 0.06) / (h * 0.88), 0.0, 1.0)
        perfil_x = np.sin(mx * np.pi)
        perfil_y = np.sin(my * np.pi)
        return np.clip((perfil_x * perfil_y) ** 0.45, 0.0, 1.0).astype(np.float32)

    def ver_e_avaliar_proprio_desenho(
        self,
        desenho_pil: Image.Image,
        imagem_referencia_pil: Image.Image = None,
        tema: str = "",
        etapa: str = "avaliacao",
        tamanho_comparacao: int = 160,
        retornar_mapa_erro: bool = False,
        usar_moldura: bool = False,
    ) -> dict:
        des = desenho_pil.convert("RGB").resize((tamanho_comparacao, tamanho_comparacao), Image.Resampling.LANCZOS)
        arr_des = np.asarray(des, dtype=np.float32) / 255.0
        mascara = self._mascara_area(tamanho_comparacao, tamanho_comparacao, usar_moldura=usar_moldura)

        borda_des = np.asarray(des.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
        borda_des *= mascara

        contraste_proprio = float(arr_des.std())
        densidade_bordas_propria = float(borda_des.mean())

        resultado = {
            "tema": tema,
            "etapa": etapa,
            "usar_moldura": usar_moldura,
            "contraste_proprio": round(contraste_proprio, 4),
            "densidade_bordas_propria": round(densidade_bordas_propria, 4),
        }

        mapa_erro = None
        if imagem_referencia_pil is not None:
            ref = imagem_referencia_pil.convert("RGB").resize((tamanho_comparacao, tamanho_comparacao), Image.Resampling.LANCZOS)
            arr_ref = np.asarray(ref, dtype=np.float32) / 255.0
            borda_ref = np.asarray(ref.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
            borda_ref *= mascara

            diff_cor = np.mean(np.abs(arr_ref - arr_des), axis=2) * mascara
            diff_borda = np.abs(borda_ref - borda_des)

            mse_cor = float(np.mean(((arr_ref - arr_des) ** 2) * mascara[:, :, None]))
            mae_cor = float(np.mean(diff_cor))
            erro_bordas = float(np.mean(diff_borda))

            perda_combinada = 0.60 * mae_cor + 0.40 * erro_bordas
            similaridade = float(np.clip((1.0 - min(1.0, perda_combinada * 2.2)) * 100.0, 0.0, 100.0))

            mapa_erro = np.clip((0.50 * diff_cor + 0.50 * borda_ref) * mascara, 0.0, 1.0)

            resultado.update({
                "mse_cor": round(mse_cor, 6),
                "mae_cor": round(mae_cor, 6),
                "erro_bordas": round(erro_bordas, 6),
                "similaridade_visual_pct": round(similaridade, 2),
            })

        hist = self.conceitos_extraidos.setdefault("historico_autovisao", [])
        hist.append(dict(resultado))
        if len(hist) > 100:
            self.conceitos_extraidos["historico_autovisao"] = hist[-100:]

        if retornar_mapa_erro:
            resultado["mapa_erro_espacial"] = mapa_erro
        return resultado

    def aprender_visao_de_imagens(self, caminhos_imagens: list, usar_moldura: bool = False):
        if not caminhos_imagens:
            self.conceitos_extraidos["analise_visual"] = {}
            return None

        densidades_borda = []
        contrastes = []
        imagens_pil = []
        mascara_256 = self._mascara_area(256, 256, usar_moldura=usar_moldura)

        for p in caminhos_imagens:
            try:
                im = Image.open(p).convert("RGB")
                if im.width < 160 or im.height < 160:
                    continue
                imagens_pil.append(im.copy())
                im_256 = im.resize((256, 256), Image.Resampling.LANCZOS)
                arr = np.asarray(im_256, dtype=np.float32)

                edges = im_256.convert("L").filter(ImageFilter.FIND_EDGES)
                edge_arr = (np.asarray(edges, dtype=np.float32) / 255.0) * mascara_256

                densidades_borda.append(float(edge_arr.mean()))
                contrastes.append(float(arr.std() / 128.0))
            except Exception:
                continue

        if not imagens_pil:
            self.conceitos_extraidos["analise_visual"] = {}
            return None

        scores = [
            c * 0.55 + (1.0 - abs(d - 0.14)) * 0.45
            for d, c in zip(densidades_borda, contrastes)
        ]
        melhor_idx = int(np.argmax(scores))
        melhor_pil = imagens_pil[melhor_idx]

        melhor_256 = melhor_pil.resize((256, 256), Image.Resampling.LANCZOS)
        mapa_bordas_melhor = (
            np.asarray(melhor_256.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
        ) * mascara_256

        cor_media_rgb = np.asarray(melhor_256, dtype=np.float32).mean(axis=(0, 1)).tolist()

        resumo_visual = {
            "imagens_analisadas": len(imagens_pil),
            "cor_media_rgb": [round(float(x), 1) for x in cor_media_rgb],
            "densidade_bordas": round(float(densidades_borda[melhor_idx]), 4),
            "contraste_visual": round(float(contrastes[melhor_idx]), 4),
        }
        self.conceitos_extraidos["analise_visual"] = resumo_visual
        print("  -> [Visão IA] Padrão visual extraído (melhor referência selecionada):", resumo_visual)

        return {
            "mapa_bordas": mapa_bordas_melhor,
            "cor_media_rgb": np.array(cor_media_rgb, dtype=np.float32),
            "densidade_bordas": float(densidades_borda[melhor_idx]),
            "contraste_visual": float(contrastes[melhor_idx]),
            "imagem_referencia_pil": melhor_pil,
            "todas_imagens_pil": imagens_pil,
        }

    def aprender_tema_sob_demanda(self, tema: str, docs_tema: list, dados_visuais: dict = None):
        self.base_conhecimento[tema] = docs_tema
        texto_tema = " ".join(d["conteudo"] for d in docs_tema)
        tokens_t = self._tokenizar(texto_tema)
        cont_t = Counter(tokens_t)

        cores_detectadas = {
            "azul_marinho": cont_t.get("azul", 0) + cont_t.get("blue", 0) + cont_t.get("oceano", 0) + cont_t.get("ocean", 0),
            "verde_natureza": cont_t.get("verde", 0) + cont_t.get("green", 0) + cont_t.get("folha", 0) + cont_t.get("floresta", 0),
            "vermelho_quente": cont_t.get("vermelho", 0) + cont_t.get("red", 0) + cont_t.get("laranja", 0) + cont_t.get("ouro", 0),
            "terra_madeira": cont_t.get("marrom", 0) + cont_t.get("brown", 0) + cont_t.get("terra", 0) + cont_t.get("madeira", 0),
            "claro_neve_luz": cont_t.get("branco", 0) + cont_t.get("white", 0) + cont_t.get("prata", 0) + cont_t.get("luz", 0),
            "escuro_sombra": cont_t.get("preto", 0) + cont_t.get("black", 0) + cont_t.get("escuro", 0) + cont_t.get("dark", 0),
        }

        total_t = max(1, len(tokens_t))
        intensidade_detalhe = float(np.clip(len(set(tokens_t)) / max(1, total_t * 0.35), 0.25, 0.95))
        complexidade_forma = float(np.clip(len(tokens_t) / 6000.0, 0.25, 0.95))

        if dados_visuais:
            intensidade_detalhe = float(np.clip(0.5 * intensidade_detalhe + 0.5 * (dados_visuais["densidade_bordas"] * 3.0), 0.2, 0.98))
            complexidade_forma = float(np.clip(0.5 * complexidade_forma + 0.5 * dados_visuais["contraste_visual"], 0.2, 0.98))

        self.conceitos_extraidos["ultimo_tema_pesquisado"] = {
            "tema": tema,
            "total_palavras_analisadas": len(tokens_t),
            "complexidade_forma": complexidade_forma,
            "intensidade_detalhe": intensidade_detalhe,
            "cores_detectadas": cores_detectadas,
        }

        novas_palavras = [w for w, _ in cont_t.most_common(32)]
        for w in novas_palavras:
            if w not in self.vocab and len(self.vocab) < 128:
                self.vocab[w] = len(self.vocab)

        print(f"\n[CÉREBRO IA] Tema '{tema}' assimilado ({len(tokens_t)} palavras analisadas).")

    def gerar_parametros_para_tema(self, tema: str, variacao: int = 1) -> np.ndarray:
        self.modelo.eval()
        with torch.no_grad():
            x = self._vetorizar_conhecimento(variacao_seed=abs(hash(tema)) % 1000 + variacao * 31)
            base = self.modelo(x).squeeze(0).numpy().copy()

        info_tema = self.conceitos_extraidos.get("ultimo_tema_pesquisado", {})
        cores = info_tema.get("cores_detectadas", {})
        complexidade = float(info_tema.get("complexidade_forma", 0.6))
        detalhe = float(info_tema.get("intensidade_detalhe", 0.6))

        base[0] = np.clip(0.35 + 0.55 * complexidade, 0.1, 0.99)
        base[1] = np.clip(0.35 + 0.55 * detalhe, 0.1, 0.99)
        soma_cores = max(1, sum(cores.values()))
        chaves_cor = ["azul_marinho", "verde_natureza", "vermelho_quente", "terra_madeira", "claro_neve_luz", "escuro_sombra"]
        for idx_c, chave in enumerate(chaves_cor):
            base[40 + idx_c] = float(np.clip(cores.get(chave, 0) / soma_cores, 0.0, 1.0))

        return base
