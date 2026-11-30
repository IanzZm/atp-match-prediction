"""Features de idade (vetorizadas: a idade de uma linha não depende de outras linhas)."""
import numpy as np
import pandas as pd

COLUNAS_ELO = ["jogador_1_elo_pre", "jogador_2_elo_pre", "diferenca_elo"]
COLUNAS_IDADE = ["jogador_1_idade", "jogador_2_idade", "diferenca_idade"]
# NOVO: versão enxuta (12 features) — só ranking, Elo, idade e superfície, sem as médias de saque.
# Mais fácil de usar na previsão por nome: não precisa guardar o histórico de saque de cada jogador.
COLUNAS_ENXUTAS = (["jogador_1_rank", "jogador_2_rank", "diferenca_rank"] + COLUNAS_ELO + COLUNAS_IDADE
                   + ["surface_Clay", "surface_Grass", "surface_Hard"])


def adicionar_idade(df: pd.DataFrame) -> pd.DataFrame:
    """Traduz winner_age/loser_age para jogador_1/jogador_2 e cria diferenca_idade.

    Remove só as (poucas) linhas sem idade, restringindo o dropna às colunas novas.
    """
    df = df.copy()
    j1_venceu = df["jogador_1_id"] == df["winner_id"]
    df["jogador_1_idade"] = np.where(j1_venceu, df["winner_age"], df["loser_age"])
    j2_venceu = df["jogador_2_id"] == df["winner_id"]
    df["jogador_2_idade"] = np.where(j2_venceu, df["winner_age"], df["loser_age"])
    df = df.dropna(subset=["jogador_1_idade", "jogador_2_idade"])
    df["diferenca_idade"] = df["jogador_1_idade"] - df["jogador_2_idade"]
    return df
