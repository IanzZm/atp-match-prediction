"""Testes da lógica da API sem precisar do MLflow (modelo falso)."""
import numpy as np
import pandas as pd

from src import api


class ModeloFalso:
    """Favorece quem tem mais Elo, mas com um viés a favor do jogador_1 (para testar a simetria)."""
    feature_names_in_ = np.array(["jogador_1_elo_pre", "jogador_2_elo_pre", "diferenca_elo", "surface_Clay"])

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-X["diferenca_elo"].values / 200)) * 0.9 + 0.1  # viés pro jogador_1
        return np.column_stack([1 - p, p])


def jogador(nome, elo):
    return pd.Series({"jogador_id": nome, "nome": nome, "elo": elo, "rank": 10.0, "partidas": 50,
                      "idade_ultima_partida": 25.0, "ultima_partida": pd.Timestamp("2025-01-01")})


def test_normalizar_ignora_acento_e_maiuscula():
    assert api.normalizar("  João   FONSECA ") == "joao fonseca"


def test_previsao_nao_depende_da_ordem_dos_jogadores():
    api.estado.update(modelo=ModeloFalso(), features=list(ModeloFalso.feature_names_in_))
    a, b = jogador("A", 1900), jogador("B", 1800)
    p_ab = api.prever_probabilidade(a, b, "Hard")
    p_ba = api.prever_probabilidade(b, a, "Hard")
    assert abs(p_ab + p_ba - 1) < 1e-9   # P(A vence B) + P(B vence A) = 1
    assert p_ab > 0.5                    # quem tem mais Elo é favorito
