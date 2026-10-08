"""Avaliação confiável: validação cruzada (5 folds) + split temporal.

Um split único tem erro-padrão de ~0,65 ponto percentual com ~5 mil partidas de teste,
então diferenças menores que isso não devem ser tratadas como ganho real.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ESTATISTICAS = ["ace", "df", "svpt", "1stIn", "1stWon", "2ndWon", "SvGms", "bpSaved", "bpFaced"]


def colunas_base() -> list:
    """Features sem Elo nem idade: ranking, pontos, superfície e médias históricas de saque."""
    medias = [f"jogador_{k}_media_{c}" for c in ESTATISTICAS for k in (1, 2)]
    return ["jogador_1_rank", "jogador_2_rank", "jogador_1_rank_points", "jogador_2_rank_points",
            "diferenca_rank", "diferenca_rank_points", "surface_Clay", "surface_Grass", "surface_Hard"] + medias


def avaliar_cv(df: pd.DataFrame, colunas: list, n_folds: int = 5) -> dict:
    """Acurácia e F1 médios em CV (regressão logística e XGBoost) + split temporal (últimos 20% das datas).
    
    """
    d = df[colunas + ["label", "data"]].dropna()
    X, y = d[colunas].values, d["label"].values

    def logreg(X_tr, y_tr, X_te):
        scaler = StandardScaler()
        modelo = LogisticRegression(max_iter=1000).fit(scaler.fit_transform(X_tr), y_tr)
        return modelo.predict(scaler.transform(X_te))

    def xgb(X_tr, y_tr, X_te):
        modelo = XGBClassifier(random_state=42, eval_metric="logloss", n_estimators=100, max_depth=3,
                               learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=3)
        return modelo.fit(X_tr, y_tr).predict(X_te)

    def metricas(y_real, y_previsto):
        return accuracy_score(y_real, y_previsto), f1_score(y_real, y_previsto)

    cv = {"logreg": [], "xgb": []}
    for tr, te in KFold(n_folds, shuffle=True, random_state=42).split(X):
        cv["logreg"].append(metricas(y[te], logreg(X[tr], y[tr], X[te])))
        cv["xgb"].append(metricas(y[te], xgb(X[tr], y[tr], X[te])))

    corte = d["data"].quantile(0.8)
    tr, te = (d["data"] < corte).values, (d["data"] >= corte).values
    temporal = {"logreg": metricas(y[te], logreg(X[tr], y[tr], X[te])),
                "xgb": metricas(y[te], xgb(X[tr], y[tr], X[te]))}

    resultado = {"n": len(d)}
    for modelo in ("logreg", "xgb"):
        resultado[f"cv_{modelo}"] = np.mean([m[0] for m in cv[modelo]])
        resultado[f"cv_f1_{modelo}"] = np.mean([m[1] for m in cv[modelo]])
        resultado[f"temporal_{modelo}"] = temporal[modelo][0]
        resultado[f"temporal_f1_{modelo}"] = temporal[modelo][1]
    return resultado


def baseline_melhor_ranqueado(df: pd.DataFrame, colunas: list) -> dict:
    """Baseline trivial: sempre apostar no jogador de MELHOR ranking (rank menor = melhor).

    Usa as mesmas partidas que o `avaliar_cv` usaria com `colunas` (mesmo dropna), para a
    comparação com os modelos ser justa. Não treina nada: é uma regra fixa.
    """
    d = df[colunas + ["label", "data"]].dropna()
    previsto = (d["jogador_1_rank"] < d["jogador_2_rank"]).astype(int)  # 1 = aposta no jogador_1
    return {"acuracia": accuracy_score(d["label"], previsto),
            "f1": f1_score(d["label"], previsto),
            "n": len(d)}
