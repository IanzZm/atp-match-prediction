"""Pipeline: gold v3 -> + Elo geral -> + idade -> baselines -> avaliações -> modelo final.

Cada etapa é uma função separada, usada de dois jeitos:
- em sequência pelo `main()` (python -m src.pipeline);
- como "assets" do Dagster (src/orquestracao.py), que mostra o grafo e agenda as execuções.

Tudo o que é medido vai pro MLflow (experimento "atp-match-prediction").

Uso (a partir da raiz do projeto):
    python -m src.pipeline
    mlflow ui --backend-store-uri sqlite:///mlflow.db     (abre em http://127.0.0.1:5000)
"""
from pathlib import Path

import mlflow
import mlflow.sklearn  # salvar modelos do scikit-learn
import mlflow.xgboost  # salvar modelos do XGBoost
from mlflow import MlflowClient
import pandas as pd
from mlflow.models import infer_signature

from src import elo
from src.avaliacao import (avaliar_cv, baseline_maior_elo, baseline_melhor_ranqueado, colunas_base, criar_modelo,
                           metricas_de_um_modelo, params_do_modelo)
from src.elo import calcular_elo
from src.estado import construir_estado_jogadores, construir_historico
from src.features import COLUNAS_ELO, COLUNAS_ENXUTAS, COLUNAS_IDADE, adicionar_idade

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "data" / "gold" / "partidas_gold_v3.csv.gz"
SAIDA = RAIZ / "data" / "gold" / "partidas_com_elo_idade.csv.gz"
METRICAS = RAIZ / "results" / "metricas.csv"
BASELINE = RAIZ / "results" / "baseline.csv"
COMPARACAO_MODELOS = RAIZ / "results" / "comparacao_modelos.csv"
ESTADO_JOGADORES = RAIZ / "data" / "gold" / "estado_jogadores.csv"  # NOVO: usado pela API
HISTORICO_JOGADORES = RAIZ / "data" / "gold" / "historico_jogadores.csv.gz"  # NOVO: partidas de cada jogador (API)
FAMILIAS = ("logreg", "rf", "xgb", "mlp")  # regressão logística, Random Forest, XGBoost, rede neural
TRACKING_URI = f"sqlite:///{(RAIZ / 'mlflow.db').as_posix()}"  # onde o MLflow guarda as rodadas
EXPERIMENTO = "atp-match-prediction"  # "pasta" que agrupa as rodadas
MODELO_REGISTRADO = "atp-match-prediction"  # nome no Model Registry (a API carrega por esse nome)
MODELO_FINAL = "xgb"  # melhor log loss/Brier, empatado em acurácia
ALIAS_PRODUCAO = "producao"  # NOVO: apelido da versão que a API carrega (models:/atp-match-prediction@producao)

COLUNAS_COMPLETAS = colunas_base() + COLUNAS_ELO + COLUNAS_IDADE
CENARIOS = {  # cenário -> colunas
    "sem Elo": colunas_base(),
    "+ Elo geral": colunas_base() + COLUNAS_ELO,
    "+ Elo geral + idade": COLUNAS_COMPLETAS,
    "enxuto (12)": COLUNAS_ENXUTAS,  # só ranking, Elo, idade e superfície
}


# ---------------------------------------------------------------- MLflow

def configurar_mlflow() -> None:  # NOVO: chamada no começo de cada etapa (no Dagster cada uma roda separada)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENTO)


def ganho_sobre_baseline(metricas: dict, referencia: dict) -> dict:
    """Quantos pontos percentuais o modelo ganha da MELHOR regra simples (ranking ou Elo)."""
    ganho = {}
    if "cv_acuracia" in metricas:
        ganho["ganho_cv_pp"] = 100 * (metricas["cv_acuracia"] - referencia["cv"])
    if "temporal_acuracia" in metricas:
        ganho["ganho_temporal_pp"] = 100 * (metricas["temporal_acuracia"] - referencia["temporal"])
    return ganho


def registrar_no_mlflow(nome: str, params: dict, metricas: dict, referencia: dict | None = None) -> None:
    """Uma rodada no MLflow: parâmetros = o que foi escolhido; métricas = o que foi medido."""
    if referencia:
        metricas = {**metricas, **ganho_sobre_baseline(metricas, referencia)}
    with mlflow.start_run(run_name=nome):
        mlflow.log_params(params)
        mlflow.log_metrics(metricas)


def params_do_elo() -> dict:
    return {"K_BASE": elo.K_BASE, "BOOST_INICIO_CARREIRA": elo.BOOST_INICIO_CARREIRA,
            "LIMITE_PARTIDAS_BOOST": elo.LIMITE_PARTIDAS_BOOST,
            "QUANTIL_PONTOS_BASE": elo.QUANTIL_PONTOS_BASE}


# ---------------------------------------------------------------- etapas

def construir_dataset(caminho_entrada: Path = ENTRADA) -> pd.DataFrame:
    df = pd.read_csv(caminho_entrada)
    df = calcular_elo(df)       # Elo geral, sequencial e sem vazamento
    df = adicionar_idade(df)    # idade de cada jogador + diferença
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SAIDA, index=False)
    return df


def partidas_do_modelo(df: pd.DataFrame) -> pd.DataFrame:  # NOVO
    """Todas as avaliações usam as MESMAS partidas (as que têm todas as features completas).
    Sem isso, o cenário enxuto (sem médias de saque) ganharia ~900 partidas e a comparação seria injusta."""
    return df.dropna(subset=COLUNAS_COMPLETAS + ["label", "data"])


def calcular_baselines(df_modelo: pd.DataFrame) -> dict:  # NOVO
    """Duas regras fixas. A melhor das duas vira a referência do ganho de cada rodada."""
    configurar_mlflow()
    baselines = {"melhor ranqueado": baseline_melhor_ranqueado(df_modelo, COLUNAS_COMPLETAS),
                 "maior Elo": baseline_maior_elo(df_modelo, COLUNAS_COMPLETAS)}
    referencia = {"cv": max(b["acuracia"] for b in baselines.values()),
                  "temporal": max(b["temporal_acuracia"] for b in baselines.values())}
    for nome, b in baselines.items():
        # cv_acuracia repetida só para aparecer na mesma coluna das outras rodadas (regra fixa, não treina)
        registrar_no_mlflow(f"baseline: {nome}", {"cenario": "baseline", "modelo": f"regra: {nome}"},
                            {**b, "cv_acuracia": b["acuracia"], "cv_f1": b["f1"]}, referencia)
    tabela = pd.DataFrame(baselines).T.round(4)
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(BASELINE)
    print("Baselines (regras fixas):\n" + tabela.to_string() + "\n")
    return {"baselines": baselines, "referencia": referencia}


def avaliar_cenarios(df_modelo: pd.DataFrame, referencia: dict) -> pd.DataFrame:  # NOVO
    """Cada conjunto de features avaliado com regressão logística e XGBoost (uma rodada por cenário)."""
    configurar_mlflow()
    resultados = {}
    for nome, colunas in CENARIOS.items():
        resultados[nome] = avaliar_cv(df_modelo, colunas)
        params = {"cenario": nome, "modelo": "logreg", "n_features": len(colunas), "features": ",".join(colunas),
                  "validacao": "5-fold CV + split temporal 80/20", **params_do_elo()}
        # métricas sem sufixo = regressão logística (modelo de referência), para a coluna ser a mesma
        # em todas as rodadas; as do XGBoost continuam com sufixo _xgb
        metricas = {**resultados[nome], **metricas_de_um_modelo(resultados[nome], "logreg")}
        registrar_no_mlflow(f"features: {nome}", params, metricas, referencia)
    tabela = pd.DataFrame(resultados).T.round(4)
    METRICAS.parent.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(METRICAS)
    print(tabela.to_string())
    return tabela


def comparar_modelos(df_modelo: pd.DataFrame, referencia: dict) -> pd.DataFrame:  # NOVO
    """As famílias de modelo com as features completas (uma rodada por família)."""
    configurar_mlflow()
    comparacao = avaliar_cv(df_modelo, COLUNAS_COMPLETAS, modelos=FAMILIAS)
    linhas = {}
    for familia in FAMILIAS:
        linhas[familia] = metricas_de_um_modelo(comparacao, familia)
        params = {"cenario": "+ Elo geral + idade", "modelo": familia, "n_features": len(COLUNAS_COMPLETAS)}
        params.update({f"hp_{k}": v for k, v in params_do_modelo(familia).items()})
        registrar_no_mlflow(f"modelo: {familia}", params, linhas[familia], referencia)
    tabela = pd.DataFrame(linhas).T.round(4)
    tabela.to_csv(COMPARACAO_MODELOS)
    print("\nComparação de modelos (features: Elo geral + idade):\n" + tabela.to_string())
    return tabela


def treinar_e_registrar_modelo_final(df: pd.DataFrame, nome: str, colunas: list, familia: str,
                                     alias: str | None = None) -> str:
    """Treina o modelo em TODAS as partidas e salva o modelo treinado no MLflow (coluna "Models").

    É esse modelo salvo que a API vai carregar depois. Fica registrado no Model Registry com o
    nome MODELO_REGISTRADO; cada execução cria uma versão nova. Devolve a versão criada.
    """
    configurar_mlflow()
    d = df[colunas + ["label"]].dropna()
    X = d[colunas].astype(float)  # tudo float: evita aviso de esquema do MLflow com colunas inteiras
    modelo = criar_modelo(familia).fit(X, d["label"])
    with mlflow.start_run(run_name=f"final: {familia} {nome}"):
        mlflow.log_params({"cenario": nome, "modelo": familia, "n_features": len(colunas),
                           "features": ",".join(colunas), "n_treino": len(d)})
        # XGBoost tem "sabor" próprio no MLflow; os demais (sklearn) usam mlflow.sklearn
        salvar = mlflow.xgboost.log_model if familia == "xgb" else mlflow.sklearn.log_model
        # assinatura: entrada = as features; saída = probabilidade de o jogador_1 vencer
        assinatura = infer_signature(X.head(100), modelo.predict_proba(X.head(100))[:, 1])
        info = salvar(modelo, name="modelo", signature=assinatura, input_example=X.head(3),
                      registered_model_name=MODELO_REGISTRADO)
    versao = str(info.registered_model_version)
    if alias:  # NOVO: o apelido passa a apontar para esta versão (a API não precisa saber o número)
        MlflowClient().set_registered_model_alias(MODELO_REGISTRADO, alias, versao)
    return versao


def salvar_estado_jogadores() -> pd.DataFrame:  # NOVO
    """Perfil de cada jogador para a API: estado atual (Elo depois da última partida, ranking, idade)
    + histórico de partidas. Devolve a tabela de estado."""
    gold = pd.read_csv(ENTRADA)
    estado = construir_estado_jogadores(gold)
    estado.to_csv(ESTADO_JOGADORES, index=False)
    construir_historico(adicionar_idade(calcular_elo(gold))).to_csv(HISTORICO_JOGADORES, index=False)
    return estado


def main():
    df_modelo = partidas_do_modelo(construir_dataset())
    referencia = calcular_baselines(df_modelo)["referencia"]
    avaliar_cenarios(df_modelo, referencia)
    comparar_modelos(df_modelo, referencia)
    treinar_e_registrar_modelo_final(df_modelo, "completo (33)", COLUNAS_COMPLETAS, MODELO_FINAL)
    # o enxuto vai pra produção: só precisa de ranking, Elo, idade e superfície (tudo está na tabela de estado)
    treinar_e_registrar_modelo_final(df_modelo, "enxuto (12)", COLUNAS_ENXUTAS, MODELO_FINAL, ALIAS_PRODUCAO)
    salvar_estado_jogadores()


if __name__ == "__main__":
    main()
