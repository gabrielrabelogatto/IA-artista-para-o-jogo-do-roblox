# IA Artista Autônoma (Pesquisa + Rede Neural + Pintura Realista)

Este projeto implementa uma Inteligência Artificial em Python capaz de:
1. **Verificar se já existe uma IA salva (`ia_artista_memoria.zip`)**: caso não exista, ela cria uma nova rede neural do zero.
2. **Pesquisar livremente na internet (sem textos prontos)**:
   - Pesquisa primeiro sobre **baleias, morfologia e fisionomia**.
   - Pesquisa em seguida sobre **arte realista, luz, sombra (chiaroscuro), volume, degradê e texturas**.
3. **Treinar sua Rede Neural (PyTorch)** com os conceitos e vocabulário extraídos das próprias pesquisas.
4. **Salvar tudo em `ia_artista_memoria.zip`** (pesos da rede neural `.pt` + conhecimento extraído `.json`).
5. **Gerar 3 desenhos realistas de baleias** (`desenhos_gerados/baleia_realista_1.png`, `2.png` e `3.png`).
6. **Módulo opcional `controlador_jogo.py`**: permite transferir os traços aprendidos pela IA para o cursor do mouse dentro da janela do jogo.

## Como executar

1. Instale as dependências:
```bash
pip install -r requirements.txt
```

2. Execute o programa principal:
```bash
python main.py
```

Ao final da execução, a pasta `desenhos_gerados/` conterá os **3 desenhos realistas** e o arquivo **`ia_artista_memoria.zip`** guardará o cérebro treinado da IA para as próximas execuções.
