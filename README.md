# Previsão de partidas de tênis (ATP, 2016–2026)

Projeto de ciência de dados que prevê o vencedor de partidas de tênis do circuito ATP
(~27 mil partidas, 2016–2026) usando ranking, estatísticas históricas de saque, um **rating Elo
construído do zero** e a idade dos jogadores.

O foco do projeto é **medir com honestidade** o que cada feature acrescenta, e não só empilhar
variáveis até a acurácia subir.

## Resultado

Acurácia média em validação cruzada de 5 folds (regressão logística; o XGBoost fica na mesma faixa):

| Modelo | Acurácia (CV) |
|---|---|
| Sempre apostar no jogador melhor ranqueado (baseline; `baseline_melhor_ranqueado` em `src/avaliacao.py`) | 64,26% |
| Ranking + pontos + superfície + médias de saque | 64,3% |
| + Elo geral | 65,1% |
| + Elo geral + idade | **65,3%** |

Pontos importantes para ler esses números:

- O baseline trivial já acerta 64,26% nas mesmas partidas, então o ganho real do modelo é de cerca de
  1 ponto percentual. Previsão de tênis com dados pré-jogo tem um teto baixo.
- Com ~5 mil partidas de teste, um único split treino/teste oscila ±0,7 ponto só por acaso. Por isso
  toda comparação usa validação cruzada (`avaliar_cv`, que também faz um split temporal: treina no
  passado e testa nos últimos 20% das datas), e diferenças menores que ~0,2 ponto são tratadas como ruído.

## Features de cada cenário

Cada linha da tabela de resultados acrescenta features à anterior (uma mudança por vez):

| Cenário | Features |
|---|---|
| **Base (sem Elo)** | `jogador_1/2_rank`, `jogador_1/2_rank_points`, `diferenca_rank`, `diferenca_rank_points`; superfície (`surface_Clay`, `surface_Grass`, `surface_Hard`; Carpet é a categoria omitida); médias históricas de estatísticas de saque de cada jogador (ace, df, svpt, 1stIn, 1stWon, 2ndWon, SvGms, bpSaved, bpFaced) |
| **+ Elo geral** | tudo da base + `jogador_1_elo_pre`, `jogador_2_elo_pre`, `diferenca_elo` |
| **+ idade** | tudo do cenário anterior + `jogador_1_idade`, `jogador_2_idade`, `diferenca_idade` |

## O que foi implementado (em `src/`)

- **Elo geral sequencial** (`src/elo.py`): um único passe cronológico mantendo o Elo atual de cada
  jogador num dicionário; cada partida guarda o Elo de *antes* do jogo (sem vazamento do resultado)
  e só depois atualiza o estado.
  - Elo de estreia estimado pelos `rank_points` do jogador (`1500 + 400·log10(pontos / referência)`).
  - `rank_points` ausente na estreia substituído pelo percentil 10 das estreias.
  - `K = 32`, com boost de 20% para jogadores com menos de 20 partidas.
- **Idade** (`src/features.py`): idade de cada jogador e diferença entre eles, vetorizada.
- **Avaliação** (`src/avaliacao.py`): validação cruzada + split temporal, com regressão logística e
  XGBoost de hiperparâmetros fixos, para que só a feature mude entre as comparações.

## O que foi testado e NÃO ajudou

Documentado nos notebooks (`notebooks/exploracao_v3.ipynb` e `exploracao_v4.ipynb`). Todas
testadas com a mesma régua e ficaram dentro do ruído:

- **Elo por superfície** com shrinkage em direção ao Elo geral: correlação de 0,97 com o Elo geral;
  varrendo `m` (20 a 160) e `K` (8 a 32) nada melhorou. O Elo geral já carrega quase todo o sinal.
- **Formas da idade**: distância ao "pico" (`|idade − 25|`) e um degrau 22–26 anos.
- **Fadiga**: minutos jogados no torneio antes da partida (sem incluir a partida atual).
- **Head-to-head**: vitórias anteriores entre os dois jogadores (log-odds suavizado). Só ~38% das
  partidas têm confronto anterior no dataset.

## Como rodar

```bash
pip install -r requirements.txt
python -m src.pipeline      # constrói o dataset com Elo + idade e imprime a tabela de resultados
python -m pytest tests      # testes das funções do Elo
```

O pipeline lê `data/gold/partidas_gold_v3.csv.gz`, grava `data/gold/partidas_com_elo_idade.csv.gz`
e as métricas em `results/metricas.csv`.

## Estrutura

```
src/            código do pipeline (elo, features, avaliação)
tests/          testes do Elo
notebooks/      exploração passo a passo, incluindo os experimentos que não funcionaram
data/           bronze → silver → gold (não versionado)
```

## Dados

Partidas do ATP da base **TML-Database** (2016–2026), fonte original dos dados.
O repositório inclui apenas `data/gold/partidas_gold_v3.csv.gz` (a entrada do pipeline: partidas já
limpas, com médias móveis de saque e o sorteio jogador_1/jogador_2 com seed fixa), para o pipeline
rodar logo após o clone. Os dados brutos e intermediários (`bronze`, `silver`) não são versionados.
Consulte a licença da TML-Database antes de reutilizar ou redistribuir os dados.

A limpeza bronze → silver → gold foi feita nos notebooks iniciais; portar essa etapa para `src/` é
um próximo passo.

## Limitações e próximos passos

- Portar a limpeza bronze → silver → gold (hoje nos notebooks) para `src/`.
- Avaliar também a **qualidade das probabilidades** (`log_loss`, Brier score), já que a acurácia
  é uma régua grossa para ganhos pequenos, e calibrar as probabilidades.
- `rank_points` de referência e percentil 10 do Elo de estreia usam o dataset inteiro (só
  estatísticas agregadas das estreias, nunca o resultado das partidas).
- Testar `log(rank)`, um bônus para Grand Slams e outras famílias de modelo (ex.: rede neural).
