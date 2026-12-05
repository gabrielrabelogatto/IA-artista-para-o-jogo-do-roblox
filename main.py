from pesquisador import PesquisadorAutonomo
from cerebro_ia import CerebroIA
from pintor_realista import PintorRealista


def main():
    print("=================================================================")
    print("   IA ARTISTA AUTÔNOMA — APRENDIZADO, PESQUISA E ARTE REALISTA")
    print("=================================================================")

    # 1. Inicializa o Cérebro da IA (cria do zero se 'ia_artista_memoria.zip' ainda não existir)
    cerebro = CerebroIA(caminho_zip="ia_artista_memoria.zip")

    # 2. Se a IA ainda não foi treinada, ela pesquisa TUDO livremente na web
    if not cerebro.treinada:
        pesquisador = PesquisadorAutonomo()

        # Etapa A: Pesquisar TUDO sobre baleias e sua fisionomia
        consultas_baleias = [
            "baleia anatomia fisionomia características físicas",
            "whale anatomy body proportions pectoral fins fluke",
            "baleia jubarte baleia azul morfologia nadadeiras pregas ventrais",
            "whale skin texture barnacles underwater appearance"
        ]
        docs_baleias = pesquisador.pesquisar_tema_completo(
            topico="Baleia anatomia fisionomia",
            subconsultas=consultas_baleias
        )

        # Etapa B: Pesquisar TUDO sobre arte realista e como desenhar/pintar no estilo realista
        consultas_arte_realista = [
            "arte realista técnicas pintura luz sombra volume",
            "how to draw realistic art shading lighting values texture",
            "pintura realista chiaroscuro degradê tonal perspectiva",
            "realistic digital painting underwater lighting reflections"
        ]
        docs_arte = pesquisador.pesquisar_tema_completo(
            topico="Arte realista técnicas pintura",
            subconsultas=consultas_arte_realista
        )

        # Etapa C: A IA extrai conceitos e treina sua Rede Neural com o que descobriu
        cerebro.extrair_conceitos_das_pesquisas(docs_baleias, docs_arte)
        cerebro.treinar_rede_neural(epocas=350)

        # Etapa D: Salva toda a rede neural e conhecimento no arquivo .zip
        cerebro.salvar_em_zip()
    else:
        print("[SISTEMA] IA já possui memória treinada carregada do .zip! Pulando nova pesquisa.")

    # 3. Gera os 3 desenhos realistas de uma baleia usando a Rede Neural treinada
    print("\n[SISTEMA] Gerando 3 desenhos realistas de baleia guiados pela Rede Neural...")
    pintor = PintorRealista(largura=1024, altura=768)

    arquivos_gerados = []
    for i in range(1, 4):
        parametros_neurais = cerebro.gerar_parametros_pintura(indice_desenho=i)
        caminho = pintor.desenhar_baleia_realista(
            params=parametros_neurais,
            indice_desenho=i,
            pasta_saida="desenhos_gerados"
        )
        arquivos_gerados.append(caminho)

    print("\n=================================================================")
    print("PROCESSO CONCLUÍDO COM SUCESSO!")
    print("  -> Memória & Rede Neural salvas em: ia_artista_memoria.zip")
    print("  -> 3 Desenhos realistas gerados em: desenhos_gerados/")
    for arq in arquivos_gerados:
        print(f"     * {arq}")
    print("=================================================================")


if __name__ == "__main__":
    main()
