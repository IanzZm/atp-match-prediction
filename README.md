# Previsão de partidas de tênis (ATP, 2016–2026)

Projeto de ciência de dados de ponta a ponta que prevê o vencedor de partidas do circuito ATP
(~27 mil partidas, 2016–2026): **rating Elo construído do zero**, avaliação honesta contra baselines,
experimentos rastreados no **MLflow**, pipeline orquestrada com **Dagster**, **API em FastAPI** e uma
página simples para consultar "quem ganha?".

O foco do projeto é **medir com honestidade** o que cada feature e cada modelo acrescentam, e não só
empilhar variáveis até a acurácia subir.

![Página "Quem ganha?"](docs/img/front.png)

## Resultado

Todas as linhas abaixo usam as **mesmas 25.574 partidas**. "CV" é a média de uma validação cruzada de
5 folds; "temporal" treina no passado e testa nos últimos 20% das datas.

| Modelo | Acurácia (CV) | Acurácia (temporal) | Log loss (CV) |
|---|---|---|---|
| Regra: sempre o jogador melhor ranqueado | 64,26% | 64,14% | — |
| Regra: sempre o jogador de maior Elo | 64,37% | 63,81% | — |
| Regressão logística (Elo + idade + ranking + saque) | 65,32% | 64,75% | 0,616 |
| Random Forest | **65,50%** | **65,08%** | 0,615 |
| XGBoost (modelo em produção, versão de 12 features) | 65,37% | 64,98% | **0,614** |
| Rede neural (MLP 64-32) | 65,31% | 64,77% | 0,617 |

Como ler esses números:

- **O ganho real é de ~1 ponto** sobre a melhor regra simples. Previsão de tênis só com dados de antes
  do jogo tem um teto baixo, e o projeto mostra isso em vez de esconder.
- **O algoritmo não muda o resultado**: as quatro famílias de modelo ficam a menos de 0,2 ponto uma
  da outra (também foram testados HistGradientBoosting e Extra Trees, com o mesmo resultado). O que
  limita é a informação disponível, não o modelo.
- Com ~5 mil partidas de teste, um único split oscila ±0,7 ponto só por acaso. Por isso toda
  comparação usa validação cruzada + split temporal, e diferenças menores que ~0,2 ponto são ruído.
- Quase todo o ganho vem do **Elo** (+0,7 ponto) e da **idade** (+0,3). Sem Elo, o modelo empata com
  a regra do ranking.

## O que foi implementado (em `src/`)

| Arquivo | O que faz |
|---|---|
| `elo.py` | Elo geral sequencial: um passe cronológico com o Elo atual de cada jogador num dicionário; cada partida guarda o Elo de **antes** do jogo (sem vazamento) e só depois atualiza. Elo de estreia pelos `rank_points` (`1500 + 400·log10(pontos/131)`), `K = 32` com boost de 20% para quem tem menos de 20 partidas. |
| `features.py` | Idade dos jogadores e os conjuntos de features (completo com 33, enxuto com 12). |
| `avaliacao.py` | Validação cruzada + split temporal para 4 famílias de modelo; acurácia, F1, log loss, Brier e ROC-AUC; as duas baselines. |
| `pipeline.py` | Todas as etapas, registrando cada experimento no MLflow e salvando o modelo final no Model Registry. |
| `orquestracao.py` | A mesma pipeline como grafo de *assets* no Dagster, com job e agendamento semanal. |
| `estado.py` | Perfil de cada jogador (Elo depois da última partida, ranking, idade) e histórico de partidas. |
| `api.py` | API FastAPI: busca jogadores, mostra o histórico e prevê partidas pelo nome. |
| `static/index.html` | Página "Quem ganha?", servida pela própria API. |

### MLflow (rastreamento de experimentos)

Cada cenário de features, cada família de modelo e cada baseline vira uma *run* no experimento
`atp-match-prediction`, com parâmetros (features, hiperparâmetros, constantes do Elo) e métricas
(acurácia, log loss, Brier, AUC e o **ganho sobre a melhor baseline** em pontos percentuais). O modelo
final é salvo no Model Registry e a versão usada pela API é marcada com o apelido `producao`.

### Dagster (orquestração)

```
partidas_com_elo_idade → partidas_do_modelo → baselines → avaliacao_features
                                                        → comparacao_modelos → modelo_final
estado_jogadores
```

As duas avaliações rodam em paralelo; cada asset mostra metadados (linhas, acurácias, versão do
modelo salvo). Um agendamento semanal fica pronto, desligado, para quando houver atualização
automática dos dados.

### API

| Endpoint | O que faz |
|---|---|
| `GET /` | Página "Quem ganha?" |
| `GET /saude` | Versão do modelo e data da partida mais recente nos dados |
| `GET /jogadores?busca=sinner` | Procura jogadores (ignora acento e maiúscula) |
| `GET /jogadores/{nome}/partidas` | Perfil, vitórias/derrotas e últimas partidas |
| `POST /prever` | `{"jogador_1", "jogador_2", "superficie"}` → probabilidade de cada um vencer |

A previsão é feita **nas duas ordens** (A contra B e B contra A) e as duas são combinadas, porque no
treino a posição de cada jogador foi sorteada: a resposta não pode depender de quem foi digitado primeiro.
A API usa o modelo de 12 features (ranking, Elo, idade, superfície): ele empata em acurácia com o de 33
e só precisa de dados que o perfil do jogador já tem.

## O que foi testado e NÃO ajudou

Documentado nos notebooks (`exploracao_v3.ipynb` e `exploracao_v4.ipynb`), todos com a mesma régua:

- **Elo por superfície** com shrinkage em direção ao Elo geral: correlação de 0,97 com o Elo geral;
  varrendo `m` (20 a 160) e `K` (8 a 32), nada melhorou.
- **Formas da idade**: distância ao "pico" (`|idade − 25|`) e um degrau 22–26 anos.
- **Fadiga**: minutos jogados no torneio antes da partida.
- **Head-to-head**: vitórias anteriores entre os dois (log-odds suavizado); só ~38% das partidas têm
  confronto anterior.
- **Outros modelos**: rede neural, HistGradientBoosting e Extra Trees empatam com regressão logística
  e XGBoost.

## Como rodar

```bash
pip install -r requirements.txt
python -m src.pipeline                          # roda tudo e registra no MLflow (~2 min)
python -m pytest tests                          # testes

mlflow ui --backend-store-uri sqlite:///mlflow.db   # experimentos: http://127.0.0.1:5000
dagster dev -m src.orquestracao                     # pipeline em grafo: http://127.0.0.1:3000
uvicorn src.api:app --reload --reload-dir src       # página: http://127.0.0.1:8000 | Swagger: /docs
```

Rode o pipeline (ou "Materialize all" no Dagster) antes da API: é ele que salva o modelo e os perfis
dos jogadores. Para o Dagster guardar o histórico entre execuções, defina antes a variável
`DAGSTER_HOME` com uma pasta do projeto (ex.: `.dagster`).

## Estrutura

```
src/            pipeline, Elo, avaliação, orquestração (Dagster), API e página
tests/          testes do Elo, das baselines e da lógica da API
notebooks/      exploração passo a passo, incluindo os experimentos que não funcionaram
results/        tabelas de métricas geradas pelo pipeline
data/           bronze → silver → gold (só a entrada do pipeline é versionada)
```

## Dados

Partidas do ATP da base **TML-Database** (2016–2026), fonte original dos dados. O repositório inclui
apenas `data/gold/partidas_gold_v3.csv.gz` (a entrada do pipeline: partidas já limpas, sem W/O e
desistências, com médias móveis de saque e o sorteio jogador_1/jogador_2 com seed fixa), para o
pipeline rodar logo após o clone. Consulte a licença da TML-Database antes de reutilizar os dados.

## Limitações e próximos passos

- **Dados de 2026 incompletos**: o recorte usado só tem o US Open de 2026, então o "estado atual" de
  quem não jogou esse torneio para em 2025 (a página mostra a data da última partida de cada jogador).
  O próximo passo é a **atualização incremental**: baixar só as partidas novas, atualizar o Elo a partir
  do estado salvo e disparar a pipeline pelo Dagster.
- Portar a limpeza bronze → silver → gold (hoje nos notebooks) para `src/`, como assets do Dagster.
- Calibração das probabilidades (Platt scaling) e testes de `log(rank)` e forma recente.
