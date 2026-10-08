import pandas as pd

from src.avaliacao import baseline_melhor_ranqueado


def test_baseline_aposta_sempre_no_melhor_ranqueado():
    df = pd.DataFrame({
        "jogador_1_rank": [1, 50, 10],    # rank menor = melhor
        "jogador_2_rank": [20, 5, 30],
        "label": [1, 0, 0],               # 1 = jogador_1 venceu
        "data": pd.to_datetime(["2024-01-01"] * 3),
    })
    # aposta: j1, j2, j1 -> acerta as 2 primeiras e erra a terceira
    resultado = baseline_melhor_ranqueado(df, ["jogador_1_rank", "jogador_2_rank"])
    assert resultado["n"] == 3
    assert abs(resultado["acuracia"] - 2 / 3) < 1e-9
