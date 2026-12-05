from acelerador_100x import Acelerador100X
from artista_roblox import ArtistaRobloxCriativo


def main():
    print("=" * 72)
    print("  IA ARTISTA ROBLOX (DO ZERO) — APRENDIZADO 100X MAIS RÁPIDO")
    print("=" * 72)

    tema = input("\nDigite o tema do jogo do Roblox (ex.: País, Dragão, Cidade Futurista): ").strip()
    if not tema:
        tema = "País"
        print(f"[SISTEMA] Nenhum tema digitado. Usando '{tema}'.")

    # 1 hora simulada = 3600s simulados; com 100x de aceleração leva 36s reais
    # (1 minuto simulado equivale a 0.6s reais)
    acelerador = Acelerador100X(fator_aceleracao=100.0, num_tracos=48)
    acelerador.treinar_com_escala_100x(tema=tema, horas_simuladas=1.0)

    artista = ArtistaRobloxCriativo(acelerador=acelerador)
    saida = artista.desenhar_criativo_no_jogo(tema=tema, pasta_saida="desenhos_roblox")

    print("\n" + "=" * 72)
    print("DESENHO CRIATIVO CONCLUÍDO NO SIMULADOR DO ROBLOX!")
    print(f"  -> Canvas do desenho: {saida['canvas']}")
    print(f"  -> Tela completa do jogo: {saida['tela_jogo']}")
    print(f"  -> Ferramentas usadas: Cor {saida['cor_hex']} | Tamanho {saida['tamanho_px']}px | Opacidade {saida['opacidade_pct']}%")
    print("=" * 72)


if __name__ == "__main__":
    main()
