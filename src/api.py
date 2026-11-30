"""API de previsão: "quem ganha, A ou B, nessa superfície?".

Ao subir, a API carrega duas coisas geradas pelo pipeline:
- o modelo com apelido "producao" no MLflow (models:/atp-match-prediction@producao);
- a tabela de estado dos jogadores (data/gold/estado_jogadores.csv).
Para prever, busca os dois jogadores na tabela, monta a mesma linha de features do treino e pede a
probabilidade ao modelo.

Uso (a partir da raiz do projeto, depois de rodar o pipeline):
    uvicorn src.api:app --reload
Front-end: http://127.0.0.1:8000   |   Documentação interativa (Swagger): http://127.0.0.1:8000/docs
"""
import unicodedata
from pathlib import Path
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

import mlflow
import mlflow.xgboost
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.elo import prob_vitoria
from src.pipeline import ALIAS_PRODUCAO, ESTADO_JOGADORES, HISTORICO_JOGADORES, MODELO_REGISTRADO, TRACKING_URI

URI_MODELO = f"models:/{MODELO_REGISTRADO}@{ALIAS_PRODUCAO}"
PAGINA = Path(__file__).parent / "static" / "index.html"  # NOVO: front-end (uma página só)
estado: dict = {}  # preenchido ao subir: modelo, tabela de jogadores, versão


def normalizar(texto: str) -> str:
    """'João FONSECA ' -> 'joao fonseca' (sem acento, minúsculo), para a busca não depender disso."""
    sem_acento = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return " ".join(sem_acento.lower().split())


@asynccontextmanager
async def ao_subir(app: FastAPI):
    mlflow.set_tracking_uri(TRACKING_URI)
    modelo = mlflow.xgboost.load_model(URI_MODELO)
    jogadores = pd.read_csv(ESTADO_JOGADORES, parse_dates=["ultima_partida"])
    jogadores["nome_busca"] = jogadores["nome"].map(normalizar)
    historico = pd.read_csv(HISTORICO_JOGADORES, parse_dates=["data"])  # NOVO
    versao = str(mlflow.MlflowClient().get_model_version_by_alias(MODELO_REGISTRADO, ALIAS_PRODUCAO).version)
    estado.update(modelo=modelo, jogadores=jogadores, historico=historico, versao=versao,
                  features=list(modelo.feature_names_in_))  # a ordem das colunas que o modelo espera
    yield
    estado.clear()


app = FastAPI(title="ATP Match Prediction",
              description="Probabilidade de vitória numa partida de tênis (ATP), a partir de Elo, ranking, "
                          "idade e superfície. Modelo: XGBoost treinado em partidas de 2016 a 2026.",
              lifespan=ao_subir)


# ---------------------------------------------------------------- formatos de entrada e saída

class Partida(BaseModel):
    jogador_1: str = Field(examples=["Jannik Sinner"])
    jogador_2: str = Field(examples=["Carlos Alcaraz"])
    superficie: Literal["Hard", "Clay", "Grass", "Carpet"] = "Hard"


class Jogador(BaseModel):
    nome: str
    elo: float
    rank: float | None
    idade: float
    partidas_no_historico: int
    ultima_partida: date


class Previsao(BaseModel):
    jogador_1: Jogador
    jogador_2: Jogador
    superficie: str
    prob_jogador_1: float
    prob_jogador_2: float
    favorito: str
    prob_so_pelo_elo: float  # comparação: o que a fórmula do Elo sozinha diria para o jogador_1
    versao_modelo: str


class PartidaPassada(BaseModel):  # NOVO
    data: date
    torneio: str
    rodada: str
    superficie: str
    adversario: str
    venceu: bool
    placar: str | None
    elo_antes: float
    elo_adversario_antes: float


class Historico(BaseModel):  # NOVO
    jogador: Jogador
    vitorias: int
    derrotas: int
    partidas: list[PartidaPassada]


# ---------------------------------------------------------------- lógica

def encontrar(nome: str) -> pd.Series:
    """Nome exato (sem ligar pra acento/maiúscula) ou um pedaço que identifique um jogador só."""
    jogadores, busca = estado["jogadores"], normalizar(nome)
    exato = jogadores[jogadores["nome_busca"] == busca]
    if len(exato) == 1:
        return exato.iloc[0]
    parecidos = jogadores[jogadores["nome_busca"].str.contains(busca, regex=False)]
    if len(parecidos) == 1:
        return parecidos.iloc[0]
    if parecidos.empty:
        raise HTTPException(404, f"Jogador '{nome}' não encontrado. Use GET /jogadores?busca=... para procurar.")
    raise HTTPException(409, {"erro": f"'{nome}' é ambíguo, seja mais específico.",
                              "opcoes": parecidos["nome"].head(10).tolist()})


def idade_hoje(jogador: pd.Series) -> float:
    """Idade na última partida + tempo que passou desde então."""
    anos_passados = (pd.Timestamp.today() - jogador["ultima_partida"]).days / 365.25
    return float(jogador["idade_ultima_partida"] + anos_passados)


def montar_linha(a: pd.Series, b: pd.Series, superficie: str) -> pd.DataFrame:
    """A mesma linha de features do treino (versão enxuta), com A no lugar do jogador_1."""
    rank_a, rank_b = a["rank"], b["rank"]  # pode ser vazio (sem ranking): o XGBoost lida com NaN
    valores = {
        "jogador_1_rank": rank_a, "jogador_2_rank": rank_b, "diferenca_rank": rank_a - rank_b,
        "jogador_1_elo_pre": a["elo"], "jogador_2_elo_pre": b["elo"], "diferenca_elo": a["elo"] - b["elo"],
        "jogador_1_idade": idade_hoje(a), "jogador_2_idade": idade_hoje(b),
        "diferenca_idade": idade_hoje(a) - idade_hoje(b),
        # one-hot com Carpet como categoria de referência (drop_first no treino): Carpet = tudo 0
        "surface_Clay": float(superficie == "Clay"), "surface_Grass": float(superficie == "Grass"),
        "surface_Hard": float(superficie == "Hard"),
    }
    return pd.DataFrame([valores])[estado["features"]].astype(float)


def prever_probabilidade(a: pd.Series, b: pd.Series, superficie: str) -> float:
    """P(A vence B). Pergunta nas duas ordens e tira a média: como no treino a posição de cada jogador
    foi sorteada, a resposta não deve depender de quem foi digitado primeiro."""
    modelo = estado["modelo"]
    p_ab = modelo.predict_proba(montar_linha(a, b, superficie))[0, 1]
    p_ba = modelo.predict_proba(montar_linha(b, a, superficie))[0, 1]
    return float((p_ab + (1 - p_ba)) / 2)


def como_jogador(j: pd.Series) -> Jogador:
    return Jogador(nome=j["nome"], elo=round(float(j["elo"]), 1),
                   rank=None if pd.isna(j["rank"]) else float(j["rank"]),
                   idade=round(idade_hoje(j), 1), partidas_no_historico=int(j["partidas"]),
                   ultima_partida=j["ultima_partida"].date())


# ---------------------------------------------------------------- endpoints

@app.get("/", include_in_schema=False)
def pagina_inicial():  # NOVO: o front-end é servido pela própria API (mesmo endereço, sem CORS)
    return FileResponse(PAGINA)


@app.get("/saude", summary="A API está de pé? Qual modelo e até quando vão os dados?")
def saude():
    return {"status": "ok", "modelo": URI_MODELO, "versao_modelo": estado["versao"],
            "jogadores": len(estado["jogadores"]),
            "partida_mais_recente_nos_dados": str(estado["jogadores"]["ultima_partida"].max().date())}


@app.get("/jogadores", response_model=list[Jogador], summary="Procurar jogadores pelo nome (ordenados por Elo).")
def buscar_jogadores(busca: str = Query("", examples=["zverev"]), limite: int = Query(10, ge=1, le=2000)):
    jogadores = estado["jogadores"]
    achados = jogadores[jogadores["nome_busca"].str.contains(normalizar(busca), regex=False)]
    return [como_jogador(j) for _, j in achados.head(limite).iterrows()]


@app.get("/jogadores/{nome}/partidas", response_model=Historico,
         summary="Perfil + últimas partidas de um jogador (mais recentes primeiro).")
def historico_do_jogador(nome: str, limite: int = Query(20, ge=1, le=500)):  # NOVO
    jogador = encontrar(nome)
    historico = estado["historico"]
    partidas = historico[historico["jogador_id"] == jogador["jogador_id"]]
    return Historico(
        jogador=como_jogador(jogador),
        vitorias=int(partidas["venceu"].sum()), derrotas=int((~partidas["venceu"]).sum()),
        partidas=[PartidaPassada(**{**p, "data": p["data"].date(),
                                    "placar": None if pd.isna(p["placar"]) else p["placar"]})
                  for p in partidas.head(limite).to_dict("records")])


@app.post("/prever", response_model=Previsao, summary="Probabilidade de cada jogador vencer.")
def prever(partida: Partida):
    a, b = encontrar(partida.jogador_1), encontrar(partida.jogador_2)
    if a["jogador_id"] == b["jogador_id"]:
        raise HTTPException(422, "Os dois jogadores são a mesma pessoa.")
    p = prever_probabilidade(a, b, partida.superficie)
    return Previsao(jogador_1=como_jogador(a), jogador_2=como_jogador(b), superficie=partida.superficie,
                    prob_jogador_1=round(p, 4), prob_jogador_2=round(1 - p, 4),
                    favorito=a["nome"] if p >= 0.5 else b["nome"],
                    prob_so_pelo_elo=round(prob_vitoria(a["elo"], b["elo"]), 4),
                    versao_modelo=estado["versao"])
