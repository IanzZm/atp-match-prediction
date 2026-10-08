"""Pipeline: gold v3 -> + Elo geral -> + idade -> avaliação por validação cruzada.

Uso (a partir da raiz do projeto):
    python -m src.pipeline
"""
from pathlib import Path

import pandas as pd

from src.avaliacao import avaliar_cv, baseline_melhor_ranqueado, colunas_base
from src.elo import calcular_elo
from src.features import COLUNAS_ELO, COLUNAS_IDADE, adicionar_idade

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "data" / "gold" / "partidas_gold_v3.csv.gz"
SAIDA = RAIZ / "data" / "gold" / "partidas_com_elo_idade.csv.gz"
METRICAS = RAIZ / "results" / "metricas.csv"
BASELINE = RAIZ / "results" / "baseline.csv"


def construir_dataset(caminho_entrada: Path = ENTRADA) -> pd.DataFrame:
    df = pd.read_csv(caminho_entrada)
    df = calcular_elo(df)       # Elo geral, sequencial e sem vazamento
    df = adicionar_idade(df)    # idade de cada jogador + diferença
    return df


def main():
    df = construir_dataset()
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SAIDA, index=False)

    base = colunas_base()
    resultados = {
        "sem Elo": avaliar_cv(df, base),
        "+ Elo geral": avaliar_cv(df, base + COLUNAS_ELO),
        "+ Elo geral + idade": avaliar_cv(df, base + COLUNAS_ELO + COLUNAS_IDADE),
    }
    tabela = pd.DataFrame(resultados).T.round(4)
    METRICAS.parent.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(METRICAS)
    print(tabela.to_string())

    # baseline trivial, nas MESMAS partidas do modelo final (mesmas colunas, mesmo dropna)
    baseline = baseline_melhor_ranqueado(df, base + COLUNAS_ELO + COLUNAS_IDADE)
    pd.Series(baseline).round(4).to_csv(BASELINE, header=["valor"])
    print(f"\nBaseline: acurácia {baseline['acuracia']:.4f} "
          f"| F1 {baseline['f1']:.4f} | n = {baseline['n']}")


if __name__ == "__main__":
    main()
