"""Estado atual de cada jogador: o que a API precisa para prever uma partida só pelos nomes.

O modelo nunca "conhece" jogadores, só recebe números. Para prever "Sinner vs Alcaraz" a API busca
na tabela de estado os números de cada um (Elo DEPOIS da última partida, último ranking, idade) e
monta a mesma linha de features usada no treino.
"""
import pandas as pd

from src.elo import calcular_elo
from src.features import adicionar_idade

# ordem das rodadas dentro de um torneio (RR = fase de grupos do ATP Finals, antes da semi)
ORDEM_RODADA = {"RR": 0, "R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6, "BR": 6.5, "F": 7}


def construir_estado_jogadores(gold: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por jogador: id, nome, Elo atual, partidas, último ranking/pontos, idade e data da última partida.

    Recebe o gold CRU (o mesmo da entrada do pipeline), para o passe do Elo ser exatamente o do treino.
    """
    df, elo_atual, partidas_jogadas = calcular_elo(gold, devolver_estado=True)
    df = adicionar_idade(df)

    # formato longo: uma linha por jogador por partida (jogador_1 e jogador_2 empilhados)
    lados = []
    for k in (1, 2):
        lado = df[["data", f"jogador_{k}_id", f"jogador_{k}_name", f"jogador_{k}_rank",
                   f"jogador_{k}_rank_points", f"jogador_{k}_idade"]].copy()
        lado.columns = ["data", "jogador_id", "nome", "rank", "rank_points", "idade"]
        lados.append(lado)
    longo = pd.concat(lados).sort_values("data", kind="stable")

    # last() pega o último valor NÃO vazio de cada coluna (ranking ausente na última partida não apaga o anterior)
    estado = longo.groupby("jogador_id").last()
    estado = estado.rename(columns={"data": "ultima_partida", "idade": "idade_ultima_partida"})
    estado["elo"] = estado.index.map(elo_atual)
    estado["partidas"] = estado.index.map(partidas_jogadas)
    return estado.reset_index()[["jogador_id", "nome", "elo", "partidas", "rank", "rank_points",
                                 "idade_ultima_partida", "ultima_partida"]].sort_values("elo", ascending=False)


def construir_historico(df: pd.DataFrame) -> pd.DataFrame:  # NOVO
    """Uma linha por jogador por partida (as mais recentes primeiro), para mostrar o histórico no front-end.

    Recebe o dataset já com Elo (partidas_com_elo_idade): o Elo é o de ANTES de cada partida.
    """
    superficie = pd.Series("Carpet", index=df.index)  # Carpet = categoria de referência (todas as dummies 0)
    for s in ("Clay", "Grass", "Hard"):
        superficie = superficie.mask(df[f"surface_{s}"] == 1, s)
    lados = []
    for k, outro in ((1, 2), (2, 1)):
        lado = pd.DataFrame({
            "jogador_id": df[f"jogador_{k}_id"], "data": df["data"], "torneio": df["tourney_name"],
            "rodada": df["round"], "superficie": superficie,
            "adversario": df[f"jogador_{outro}_name"],
            "venceu": df[f"jogador_{k}_id"] == df["winner_id"],
            "placar": df["score"],  # placar sempre do ponto de vista do vencedor (como no dataset)
            "elo_antes": df[f"jogador_{k}_elo_pre"].round(1),
            "elo_adversario_antes": df[f"jogador_{outro}_elo_pre"].round(1),
        })
        lados.append(lado)
    historico = pd.concat(lados)
    # dentro do mesmo torneio (mesma data de início) a rodada mais avançada é a mais recente
    historico["_ordem"] = historico["rodada"].map(ORDEM_RODADA).fillna(0)
    historico = historico.sort_values(["data", "_ordem"], ascending=False, kind="stable")
    return historico.drop(columns="_ordem")
