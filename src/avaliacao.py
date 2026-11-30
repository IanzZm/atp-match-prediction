"""Avaliação confiável: validação cruzada (5 folds) + split temporal.

Um split único tem erro-padrão de ~0,67 ponto percentual com ~5 mil partidas de teste,
então diferenças menores que isso não devem ser tratadas como ganho real.

Métricas de cada modelo:
- acurácia e F1: olham só se o vencedor foi acertado;
- log loss e Brier: olham a qualidade da PROBABILIDADE (quanto menor, melhor;
  um modelo que diz sempre 50% tem Brier 0,25 e log loss ~0,693);
- ROC-AUC: capacidade de ordenar vencedores acima de perdedores (0,5 = aleatório).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ESTATISTICAS = ["ace", "df", "svpt", "1stIn", "1stWon", "2ndWon", "SvGms", "bpSaved", "bpFaced"]


def colunas_base() -> list:
    """Features sem Elo nem idade: ranking, pontos, superfície e médias históricas de saque."""
    medias = [f"jogador_{k}_media_{c}" for c in ESTATISTICAS for k in (1, 2)]
    return ["jogador_1_rank", "jogador_2_rank", "jogador_1_rank_points", "jogador_2_rank_points",
            "diferenca_rank", "diferenca_rank_points", "surface_Clay", "surface_Grass", "surface_Hard"] + medias


def criar_modelo(nome: str):  # NOVO: as famílias de modelo comparadas, com parâmetros fixos
    """Devolve um modelo NOVO (sem treino) da família pedida."""
    if nome == "logreg":    # linear: só enxerga retas; precisa de features padronizadas
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if nome == "rf":        # Random Forest: árvores profundas e independentes (params do GridSearch do v3)
        return RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_split=10,
                                      min_samples_leaf=1, n_jobs=-1, random_state=42)
    if nome == "xgb":       # boosting: árvores rasas em sequência, cada uma corrige a anterior
        return XGBClassifier(random_state=42, eval_metric="logloss", n_estimators=100, max_depth=3,
                             learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=3)
    if nome == "mlp":       # rede neural (perceptron multicamadas): 2 camadas ocultas, para cedo se parar de melhorar
        return make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                           max_iter=300, random_state=42))
    raise ValueError(f"modelo desconhecido: {nome}")


def params_do_modelo(nome: str) -> dict:  # NOVO: hiperparâmetros do classificador (para registrar no MLflow)
    modelo = criar_modelo(nome)
    classificador = modelo[-1] if hasattr(modelo, "steps") else modelo
    return {k: v for k, v in classificador.get_params().items() if np.isscalar(v) or v is None}


def _metricas(y_real, prob) -> dict:  # NOVO: prob = probabilidade de o jogador_1 vencer
    previsto = (prob >= 0.5).astype(int)
    return {"acuracia": accuracy_score(y_real, previsto), "f1": f1_score(y_real, previsto),
            "logloss": log_loss(y_real, prob), "brier": brier_score_loss(y_real, prob),
            "auc": roc_auc_score(y_real, prob)}


def _treinar_e_prever(nome, X_tr, y_tr, X_te):  # NOVO: devolve probabilidade, não só 0/1
    return criar_modelo(nome).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]


def avaliar_cv(df: pd.DataFrame, colunas: list, modelos=("logreg", "xgb"), n_folds: int = 5) -> dict:
    """Métricas médias em CV + split temporal (últimos 20% das datas) para cada modelo.

    Chaves: cv_{modelo} / temporal_{modelo} = acurácia (nomes mantidos das versões anteriores);
    cv_{metrica}_{modelo} / temporal_{metrica}_{modelo} para f1, logloss, brier e auc.
    """
    d = df[colunas + ["label", "data"]].dropna()
    X, y = d[colunas].values, d["label"].values

    cv = {m: [] for m in modelos}
    for tr, te in KFold(n_folds, shuffle=True, random_state=42).split(X):
        for m in modelos:
            cv[m].append(_metricas(y[te], _treinar_e_prever(m, X[tr], y[tr], X[te])))

    corte = d["data"].quantile(0.8)
    tr, te = (d["data"] < corte).values, (d["data"] >= corte).values
    temporal = {m: _metricas(y[te], _treinar_e_prever(m, X[tr], y[tr], X[te])) for m in modelos}

    resultado = {"n": len(d)}
    for m in modelos:
        for metrica in ("acuracia", "f1", "logloss", "brier", "auc"):
            sufixo = "" if metrica == "acuracia" else f"_{metrica}"
            resultado[f"cv{sufixo}_{m}"] = float(np.mean([f[metrica] for f in cv[m]]))
            resultado[f"temporal{sufixo}_{m}"] = temporal[m][metrica]
    return resultado


def metricas_de_um_modelo(resultado: dict, nome: str) -> dict:  # NOVO
    """Tira o sufixo do modelo (cv_logloss_rf -> cv_logloss) para as rodadas do MLflow terem
    os mesmos nomes de métrica e poderem ser comparadas lado a lado."""
    saida = {"n": resultado["n"]}
    for chave, valor in resultado.items():
        if chave.endswith(f"_{nome}"):
            neutra = chave[: -len(nome) - 1]
            saida[{"cv": "cv_acuracia", "temporal": "temporal_acuracia"}.get(neutra, neutra)] = valor
    return saida


def _baseline(df: pd.DataFrame, colunas: list, aposta_no_jogador_1) -> dict:  # NOVO: regra fixa genérica
    """Aplica uma regra fixa (não treina nada) nas mesmas partidas que o `avaliar_cv` usaria com
    `colunas` (mesmo dropna). Mede em todas as partidas e no mesmo split temporal do `avaliar_cv`
    (últimos 20% das datas), para dar pra comparar com as duas métricas dos modelos."""
    d = df[colunas + ["label", "data"]].dropna()
    previsto = aposta_no_jogador_1(d).astype(int)  # 1 = aposta no jogador_1
    te = (d["data"] >= d["data"].quantile(0.8)).values
    return {"acuracia": accuracy_score(d["label"], previsto),
            "f1": f1_score(d["label"], previsto),
            "temporal_acuracia": accuracy_score(d["label"][te], previsto[te]),
            "n": len(d)}


def baseline_melhor_ranqueado(df: pd.DataFrame, colunas: list) -> dict:
    """Baseline trivial: sempre apostar no jogador de MELHOR ranking (rank menor = melhor)."""
    return _baseline(df, colunas, lambda d: d["jogador_1_rank"] < d["jogador_2_rank"])


def baseline_maior_elo(df: pd.DataFrame, colunas: list) -> dict:  # NOVO
    """Baseline trivial 2: sempre apostar no jogador de MAIOR Elo pré-partida."""
    return _baseline(df, colunas, lambda d: d["jogador_1_elo_pre"] > d["jogador_2_elo_pre"])
