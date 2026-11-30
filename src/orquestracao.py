"""Orquestração com Dagster: a pipeline vira um grafo de "assets" (cada caixinha = um dado ou um
resultado que o projeto produz). O Dagster mostra o grafo, guarda o histórico de cada execução e
pode agendar a pipeline sozinho.

As etapas são as MESMAS funções do src/pipeline.py — aqui só dizemos ao Dagster quem depende de quem
(o nome do parâmetro da função = o nome do asset de que ela depende).

Uso (a partir da raiz do projeto):
    dagster dev -m src.orquestracao        (abre em http://127.0.0.1:3000)
Na tela: Assets -> Materialize all (roda tudo) ou só uma caixinha (roda ela e usa o resto já salvo).
"""
import dagster as dg
import pandas as pd

from src import pipeline as p


def como_tabela(tabela: pd.DataFrame) -> dg.MetadataValue:
    """Mostra uma tabela no painel do Dagster (aba de metadados do asset)."""
    return dg.MetadataValue.md("```\n" + tabela.round(4).to_string() + "\n```")


# ---------------------------------------------------------------- dados

@dg.asset(group_name="dados", description="Gold v3 + Elo geral (sequencial, sem vazamento) + idade.")
def partidas_com_elo_idade() -> dg.Output[pd.DataFrame]:
    df = p.construir_dataset()
    return dg.Output(df, metadata={"linhas": len(df), "colunas": df.shape[1],
                                   "arquivo": str(p.SAIDA.relative_to(p.RAIZ))})


@dg.asset(group_name="dados", description="Partidas com todas as features completas (as mesmas em todas as avaliações).")
def partidas_do_modelo(partidas_com_elo_idade: pd.DataFrame) -> dg.Output[pd.DataFrame]:
    df = p.partidas_do_modelo(partidas_com_elo_idade)
    return dg.Output(df, metadata={"linhas": len(df)})


# ---------------------------------------------------------------- avaliação (tudo vai pro MLflow)

@dg.asset(group_name="avaliacao", description="Regras fixas: melhor ranking ganha / maior Elo ganha.")
def baselines(partidas_do_modelo: pd.DataFrame) -> dg.Output[dict]:
    resultado = p.calcular_baselines(partidas_do_modelo)
    b = resultado["baselines"]
    return dg.Output(resultado, metadata={
        "acuracia_ranking": float(b["melhor ranqueado"]["acuracia"]),
        "acuracia_elo": float(b["maior Elo"]["acuracia"])})


@dg.asset(group_name="avaliacao", description="Conjuntos de features (sem Elo, + Elo, + idade, enxuto).")
def avaliacao_features(partidas_do_modelo: pd.DataFrame, baselines: dict) -> dg.Output[pd.DataFrame]:
    tabela = p.avaliar_cenarios(partidas_do_modelo, baselines["referencia"])
    return dg.Output(tabela, metadata={"tabela": como_tabela(tabela[["cv_logreg", "cv_xgb"]])})


@dg.asset(group_name="avaliacao", description="Famílias de modelo: logreg, Random Forest, XGBoost, rede neural.")
def comparacao_modelos(partidas_do_modelo: pd.DataFrame, baselines: dict) -> dg.Output[pd.DataFrame]:
    tabela = p.comparar_modelos(partidas_do_modelo, baselines["referencia"])
    colunas = ["cv_acuracia", "temporal_acuracia", "cv_logloss", "cv_auc"]
    return dg.Output(tabela, metadata={"tabela": como_tabela(tabela[colunas])})


# ---------------------------------------------------------------- modelo final (Model Registry do MLflow)

@dg.asset(group_name="modelo", deps=[comparacao_modelos],
          description="XGBoost treinado em todas as partidas, salvo no MLflow (versões completa e enxuta).")
def modelo_final(partidas_do_modelo: pd.DataFrame) -> dg.MaterializeResult:
    # deps=[comparacao_modelos]: só treina o final depois da comparação (ordem), sem precisar do dado dela
    v_completo = p.treinar_e_registrar_modelo_final(partidas_do_modelo, "completo (33)",
                                                    p.COLUNAS_COMPLETAS, p.MODELO_FINAL)
    # o enxuto recebe o apelido "producao": é ele que a API carrega
    v_enxuto = p.treinar_e_registrar_modelo_final(partidas_do_modelo, "enxuto (12)",
                                                  p.COLUNAS_ENXUTAS, p.MODELO_FINAL, p.ALIAS_PRODUCAO)
    return dg.MaterializeResult(metadata={"modelo_registrado": p.MODELO_REGISTRADO,
                                          "versao_completo": v_completo, "versao_enxuto": v_enxuto,
                                          "alias_producao": f"{p.ALIAS_PRODUCAO} -> versão {v_enxuto}"})


@dg.asset(group_name="modelo", description="Estado atual de cada jogador (Elo, ranking, idade) — usado pela API.")
def estado_jogadores() -> dg.MaterializeResult:  # NOVO
    estado = p.salvar_estado_jogadores()
    return dg.MaterializeResult(metadata={
        "jogadores": len(estado), "partida_mais_recente": str(estado["ultima_partida"].max().date()),
        "arquivo": str(p.ESTADO_JOGADORES.relative_to(p.RAIZ)),
        "top_10_elo": como_tabela(estado.head(10)[["nome", "elo", "rank"]].set_index("nome"))})


# ---------------------------------------------------------------- job e agendamento

pipeline_completa = dg.define_asset_job("pipeline_completa", selection=dg.AssetSelection.all())

# Toda segunda às 6h (desligado por padrão: liga na tela, em Automation). Vai fazer mais sentido
# quando a atualização incremental dos dados existir (aí a pipeline puxa as partidas novas da semana).
toda_segunda = dg.ScheduleDefinition(job=pipeline_completa, cron_schedule="0 6 * * 1",
                                     execution_timezone="America/Fortaleza")

defs = dg.Definitions(
    assets=[partidas_com_elo_idade, partidas_do_modelo, baselines, avaliacao_features,
            comparacao_modelos, modelo_final, estado_jogadores],
    jobs=[pipeline_completa],
    schedules=[toda_segunda],
)
