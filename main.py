from pesquisador import PesquisadorAutonomo
from cerebro_ia import CerebroIA
from pintor_realista import PintorRealista


def main():
    print("=================================================================")
    print("   IA ARTISTA — BUSCA INTELIGENTE E ARTE REALISTA")
    print("=================================================================")

    caminho_zip = "ia_artista_memoria.zip"
    cerebro = CerebroIA(caminho_zip=caminho_zip)
    pesquisador = PesquisadorAutonomo()

    # Se ainda não existe o cérebro salvo, faz o aprendizado inicial de arte realista
    if not cerebro.treinada:
        print("[SISTEMA] Cérebro ainda não existe. Aprendendo fundamentos de arte realista primeiro...")
        docs_arte = pesquisador.pesquisar_tema_completo(
            topico="Arte realista técnicas pintura",
            subconsultas=[
                "arte realista técnicas pintura luz sombra volume",
                "how to draw realistic art shading lighting values texture",
                "pintura realista chiaroscuro degradê tonal perspectiva",
            ]
        )
        cerebro.extrair_conceitos_das_pesquisas([], docs_arte)
        cerebro.treinar_rede_neural(epocas=350)
        cerebro.salvar_em_zip()
    else:
        print("[SISTEMA] Cérebro aprendido carregado com sucesso! Mantendo todo o conhecimento salvo.")

    # Pergunta ao usuário o que ele quer que seja desenhado
    pedido = input("\nO que você quer que eu desenhe? ").strip()
    if not pedido:
        pedido = "baleia"
        print(f"[SISTEMA] Nenhum tema digitado. Usando '{pedido}' como padrão.")

    # Busca inteligente para saber tudo sobre o que o usuário pediu
    docs_pedido = pesquisador.pesquisar_tema_completo(topico=pedido)
    cerebro.aprender_tema_sob_demanda(tema=pedido, docs_tema=docs_pedido)

    # Gera o desenho realista usando o que aprendeu sobre arte realista + pesquisa do tema
    parametros = cerebro.gerar_parametros_para_tema(tema=pedido, variacao=1)
    pintor = PintorRealista(largura=1024, altura=768)
    caminho_desenho = pintor.desenhar_tema_realista(
        tema=pedido,
        params=parametros,
        pasta_saida="desenhos_gerados"
    )

    # Atualiza o .zip preservando toda a rede neural e o aprendizado anterior
    cerebro.salvar_em_zip()

    print("\n=================================================================")
    print("CONCLUÍDO!")
    print(f"  -> Desenho gerado: {caminho_desenho}")
    print(f"  -> Cérebro preservado e atualizado em: {caminho_zip}")
    print("=================================================================")


if __name__ == "__main__":
    main()
