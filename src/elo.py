"""Elo geral sequencial para previsão de partidas de tênis.

Ideia central: o Elo é calculado em UM passe cronológico pelo histórico inteiro,
mantendo um dicionário de estado (Elo atual de cada jogador). Cada linha guarda o
Elo de ANTES da partida (sem vazamento do resultado) e só depois o estado é atualizado.
"""
import numpy as np
import pandas as pd

K_BASE = 32                    # passo base de atualização do Elo
BOOST_INICIO_CARREIRA = 1.2    # K * 1.2 para jogadores com poucas partidas
LIMITE_PARTIDAS_BOOST = 20     # "poucas partidas" = menos de 20 no histórico
QUANTIL_PONTOS_BASE = 0.1      # rank_points ausente na estreia -> percentil 10 das estreias


def prob_vitoria(elo_a: float, elo_b: float) -> float:
    """Probabilidade esperada de A vencer B, dado o Elo dos dois."""
    return 1 / (1 + 10 ** ((elo_b - elo_a) / 400))


def elo_inicial(pontos: float, referencia: float) -> float:
    """Elo de estreia a partir dos rank_points (escala log: diferença relativa importa)."""
    return 1500 + 400 * np.log10(pontos / referencia)


def atualizar_elo(elo_vencedor, elo_perdedor, k_vencedor, k_perdedor):
    """Novo Elo de vencedor e perdedor após a partida."""
    esperado_vencedor = prob_vitoria(elo_vencedor, elo_perdedor)
    novo_vencedor = elo_vencedor + k_vencedor * (1 - esperado_vencedor)
    novo_perdedor = elo_perdedor - k_perdedor * (1 - esperado_vencedor)
    return novo_vencedor, novo_perdedor


def constantes_de_estreia(df: pd.DataFrame):
    """(referencia, pontos_base): mediana e percentil 10 dos rank_points na estreia de cada jogador."""
    j1 = df[["jogador_1_id", "jogador_1_rank_points", "data"]].set_axis(["jogador_id", "rank_points", "data"], axis=1)
    j2 = df[["jogador_2_id", "jogador_2_rank_points", "data"]].set_axis(["jogador_id", "rank_points", "data"], axis=1)
    estreias = pd.concat([j1, j2]).sort_values(by=["jogador_id", "data"]).groupby("jogador_id").first()
    return estreias["rank_points"].median(), estreias["rank_points"].quantile(QUANTIL_PONTOS_BASE)


def ordenar_cronologicamente(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena por data de início do torneio mantendo a ordem original do arquivo (sort estável)."""
    df = df.copy()
    df["data"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d")
    return df.sort_values("data", kind="stable").reset_index(drop=True)


def calcular_elo(df: pd.DataFrame, devolver_estado: bool = False):
    """Adiciona jogador_1_elo_pre, jogador_2_elo_pre e diferenca_elo (Elo ANTES de cada partida).

    Com devolver_estado=True devolve também o estado final: (df, elo_atual, partidas_jogadas) —
    o Elo de cada jogador DEPOIS da última partida, que é o que a API usa para prever.  # NOVO
    """
    df = ordenar_cronologicamente(df)
    referencia, pontos_base = constantes_de_estreia(df)

    elo_atual, partidas_jogadas = {}, {}
    elo_j1, elo_j2 = [], []
    vencedor, perdedor = df["winner_id"].values, df["loser_id"].values
    pts_vencedor, pts_perdedor = df["winner_rank_points"].values, df["loser_rank_points"].values
    jogador_1 = df["jogador_1_id"].values

    for i in range(len(df)):
        w, l = vencedor[i], perdedor[i]
        for jogador, pontos in ((w, pts_vencedor[i]), (l, pts_perdedor[i])):
            if jogador not in elo_atual:  # estreia: Elo vem dos rank_points (ou do percentil 10 se ausente)
                elo_atual[jogador] = elo_inicial(pontos_base if np.isnan(pontos) else pontos, referencia)
        elo_w, elo_l = elo_atual[w], elo_atual[l]

        if jogador_1[i] == w:
            elo_j1.append(elo_w); elo_j2.append(elo_l)
        else:
            elo_j1.append(elo_l); elo_j2.append(elo_w)

        n_w, n_l = partidas_jogadas.get(w, 0), partidas_jogadas.get(l, 0)
        k_w = K_BASE * BOOST_INICIO_CARREIRA if n_w < LIMITE_PARTIDAS_BOOST else K_BASE
        k_l = K_BASE * BOOST_INICIO_CARREIRA if n_l < LIMITE_PARTIDAS_BOOST else K_BASE
        elo_atual[w], elo_atual[l] = atualizar_elo(elo_w, elo_l, k_w, k_l)
        partidas_jogadas[w], partidas_jogadas[l] = n_w + 1, n_l + 1

    df["jogador_1_elo_pre"] = elo_j1
    df["jogador_2_elo_pre"] = elo_j2
    df["diferenca_elo"] = df["jogador_1_elo_pre"] - df["jogador_2_elo_pre"]
    if devolver_estado:  # NOVO
        return df, elo_atual, partidas_jogadas
    return df
