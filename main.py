from pesquisador import PesquisadorAutonomo
from cerebro_ia import CerebroIA
from pintor_realista import PintorRealista


def _detectar_pedido_moldura(texto: str):
    t = texto.lower()
    if "sem moldura" in t or "imagem inteira" in t or "tela inteira" in t:
        return texto.strip(), False
    if "moldura" in t:
        tema_limpo = t.replace("com moldura", "").replace("moldura", "").strip(" ,-")
        return (tema_limpo or texto.strip()), True
    return texto.strip(), False


def main():
    print("=================================================================")
    print("   IA ARTISTA — VISÃO, COMPREENSÃO, AUTO-CORREÇÃO E ARTE REALISTA")
    print("=================================================================")

    caminho_zip = "ia_artista_memoria.zip"
    cerebro = CerebroIA(caminho_zip=caminho_zip)
    pesquisador = PesquisadorAutonomo()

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

    entrada_usuario = input("\nO que você quer que eu desenhe? ").strip()
    if not entrada_usuario:
        entrada_usuario = "baleia"
        print(f"[SISTEMA] Nenhum tema digitado. Usando '{entrada_usuario}' como padrão.")

    pedido, usar_moldura = _detectar_pedido_moldura(entrada_usuario)
    modo_txt = "COM moldura" if usar_moldura else "IMAGEM INTEIRA (sem moldura)"
    print(f"[SISTEMA] Modo de composição: {modo_txt}")

    docs_pedido = pesquisador.pesquisar_tema_completo(topico=pedido)
    texto_completo = " ".join(d["conteudo"] for d in docs_pedido)

    elementos = cerebro.identificar_elementos_no_texto(texto_completo, limite=2)
    elementos_info = {}
    for elem in elementos:
        elementos_info[elem] = pesquisador.pesquisar_conceito_mencionado(elem)
    cerebro.registrar_compreensao_elementos(elementos_info)

    imagens_ref = pesquisador.buscar_e_baixar_imagens(
        consulta=f"{pedido} foto real alta resolução",
        pasta_destino="imagens_referencia",
        max_imagens=5
    )
    if not imagens_ref:
        imagens_ref = pesquisador.buscar_e_baixar_imagens(
            consulta=pedido,
            pasta_destino="imagens_referencia",
            max_imagens=5
        )
    dados_visuais = cerebro.aprender_visao_de_imagens(imagens_ref, usar_moldura=usar_moldura)

    cerebro.aprender_tema_sob_demanda(tema=pedido, docs_tema=docs_pedido, dados_visuais=dados_visuais)
    parametros = cerebro.gerar_parametros_para_tema(tema=pedido, variacao=1)

    pintor = PintorRealista(largura=1024, altura=768)
    caminho_desenho = pintor.desenhar_tema_realista(
        tema=pedido,
        params=parametros,
        pasta_saida="desenhos_gerados",
        dados_visuais=dados_visuais,
        cerebro=cerebro,
        usar_moldura=usar_moldura,
    )

    cerebro.salvar_em_zip()

    print("\n=================================================================")
    print("CONCLUÍDO!")
    print(f"  -> Desenho gerado: {caminho_desenho}")
    print(f"  -> Cérebro preservado e atualizado em: {caminho_zip}")
    print("=================================================================")


if __name__ == "__main__":
    main()
