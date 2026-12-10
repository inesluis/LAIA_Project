# LAIA Project: previsão da severidade de atrasos de voos

[![CI](https://github.com/inesluis/LAIA_Project/actions/workflows/01_continuous_integration.yml/badge.svg)](https://github.com/inesluis/LAIA_Project/actions/workflows/01_continuous_integration.yml)

Pipeline MLOps de ponta a ponta (dados, treino, versionamento, serviço de inferência, CI/CD e monitorização) para classificar voos domésticos dos EUA pela severidade do atraso à chegada. Projeto do Laboratório Avançado de Inteligência Artificial (LAIA), Mestrado, 2026/2027.

| Classe | Atraso à chegada |
|---|---|
| `on_time` | menos de 15 min |
| `moderate_delay` | 15 a 59 min |
| `severe_delay` | 60 min ou mais |

A métrica principal é o **macro-F1**: as classes são muito desbalanceadas (cerca de 79 % de voos pontuais) e prever sempre `on_time` dá 81 % de *accuracy*, mas só 0,30 de macro-F1.

## Índice

1. [Visão geral](#1-visão-geral)
2. [Início rápido](#2-início-rápido)
3. [API](#3-api)
4. [Dados e treino](#4-dados-e-treino)
5. [Modelos e versionamento](#5-modelos-e-versionamento)
6. [CI/CD](#6-cicd)
7. [Monitorização](#7-monitorização)
8. [Configuração](#8-configuração)
9. [Estrutura do repositório](#9-estrutura-do-repositório)
10. [Contribuir](#10-contribuir)
11. [Documentação](#11-documentação)

## 1. Visão geral

```mermaid
flowchart LR
    LB["Leaderboard<br/>(/classify, /labels)"] --> PROD
    subgraph VM2["VM2 · produção"]
        PROD["API de produção :8080"] --> DB[("SQLite<br/>monitoring.db")]
        EXP["Exportador<br/>de qualidade :9101"] --> DB
    end
    subgraph VM3["VM3 · staging"]
        STG["API de staging :8001"]
    end
    subgraph VM1["VM1 · plataforma"]
        MLF["MLflow :5000<br/>(Model Registry)"]
        PROM["Prometheus"] --> GRAF["Grafana"]
    end
    TRAIN["Treino<br/>(PC / contentor)"] --> MLF
    MLF -- "carrega o modelo no arranque" --> PROD
    MLF -- "carrega o modelo no arranque" --> STG
    PROM -. recolhe .-> PROD
    PROM -. recolhe .-> STG
    PROM -. recolhe .-> EXP
    GH["GitHub Actions<br/>(runners nas VMs)"] -- deploy --> PROD
    GH -- deploy --> STG
```

- **Treino**: scripts em `src/flight_delay/training/`. Cada execução regista parâmetros, métricas e o *pipeline* completo (pré-processamento + modelo) no MLflow.
- **Serviço**: API FastAPI que carrega o modelo do MLflow no arranque, calcula as features pedidas pela assinatura do modelo e guarda previsões e resultados reais numa base SQLite, para a monitorização.
- **CI/CD**: GitHub Actions com *runners* auto-alojados nas três VMs. `dev` é publicada em *staging* e `main` em produção, com teste de fumo e *rollback*.
- **Monitorização**: Prometheus e Grafana na VM1, mais um exportador na VM2 que calcula o macro-F1 e o *drift* a partir das previsões e dos resultados reais.

## 2. Início rápido

Requisitos: Python **3.11** (o das imagens Docker e do CI) e, opcionalmente, Docker.

```bash
git clone https://github.com/inesluis/LAIA_Project.git
cd LAIA_Project
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Testes e *lint*** (os mesmos do CI):

```bash
ruff check .
pytest
```

**API em local**, sem MLflow (usa um modelo *dummy*):

```bash
mkdir -p data/api      # pasta da base SQLite; sem ela as previsões não são guardadas
PYTHONPATH=src DATA_DIR=./data/api uvicorn flight_delay.serving.app:app --port 8000
```

ou com Docker:

```bash
docker compose -f docker/docker-compose.api.yml up -d --build      # http://localhost:8000
```

**API em local com um modelo do MLflow**:

```bash
MODEL_URI=models:/xgboost_v7/1 MLFLOW_TRACKING_URI=http://<servidor-mlflow>:5000 \
  docker compose -f docker/docker-compose.api.yml up -d --build
```

## 3. API

| Método e caminho | Função |
|---|---|
| `POST /classify` | Recebe `instances` (lista de voos) e devolve `classifications`, **um rótulo por voo, pela mesma ordem**. |
| `POST /labels` | Recebe os resultados reais de um pedido (`request_id`, `mode`, `labels`, `outcomes`) e guarda-os para a monitorização. |
| `GET /health` | Estado do serviço e se o modelo está carregado. |
| `GET /metrics` | Métricas Prometheus: pedidos, latência, classes previstas, erros de gravação e `model_info` (modelo carregado). |

Exemplo:

```bash
curl -s -X POST http://localhost:8000/classify -H "Content-Type: application/json" -d '{
  "instances": [{
    "FL_DATE": "2024-01-08", "YEAR": 2024, "QUARTER": 1, "MONTH": 1, "DAY_OF_MONTH": 8, "DAY_OF_WEEK": 1,
    "OP_UNIQUE_CARRIER": "9E", "ORIGIN": "LGA", "ORIGIN_AIRPORT_ID": 12953, "ORIGIN_CITY_MARKET_ID": 31703,
    "ORIGIN_STATE_FIPS": 36, "DEST": "OMA", "DEST_AIRPORT_ID": 13871, "DEST_CITY_MARKET_ID": 33316,
    "DEST_STATE_FIPS": 31, "CRS_DEP_TIME": 856, "CRS_ARR_TIME": 1135, "CRS_ELAPSED_TIME": 219.0,
    "DISTANCE": 1148.0, "DISTANCE_GROUP": 5
  }]
}'
# {"classifications": ["on_time"]}   (o rótulo depende do modelo carregado)
```

Comportamento:

- O pedido é validado (Pydantic). Campos obrigatórios mas anuláveis, campos desconhecidos ignorados, categorias nunca vistas aceites. Pedidos inválidos devolvem `422`; erros internos, `500` sem expor o *traceback*.
- **Qualquer versão do modelo**: a API lê a assinatura do modelo e calcula só as colunas que ela pede (`features.py` reproduz os pré-processamentos v1 a v7, com testes de paridade contra o treino).
- Uma falha ao gravar na base **nunca** impede a resposta.
- O modo do pedido (`sandbox` ou `live`) é guardado e separado: a sandbox nunca entra no histórico do `live`.

### Features de histórico

Os modelos v2 a v7 usam features de histórico (atrasos recentes por aeroporto, companhia e rota). Em produção as labels de um dia só chegam depois de o dia acabar, pelo que o histórico lido da base fica desatualizado e o modelo prevê *severe* a mais. O interruptor `USE_HISTORY` em `src/flight_delay/serving/app.py` controla isto: com `False` o `live` usa as features de histórico a `NaN` (como a sandbox) e não lê a base de dados no `/classify`. A análise completa está no relatório técnico.

## 4. Dados e treino

- **Dados**: Bureau of Transportation Statistics (BTS, *Reporting Carrier On-Time Performance*), 2022 e 2023, cerca de 13,6 milhões de voos. Não são versionados no Git (ver `.gitignore`): colocar o Parquet em `data/` (`dataset_completo.v1.parquet` e `dataset_completo.v2.parquet`).
- **Divisão temporal**: desenvolvimento = 2022 + 1.º semestre de 2023; teste cego = 2.º semestre de 2023.
- **Modelo**: XGBoost multiclasse dentro de um *pipeline* do scikit-learn, com hiperparâmetros afinados com Optuna (`src/flight_delay/training/finetuning/`, resultados em `training/best_params/`).

Treinar uma versão (a imagem de treino monta `data/` em modo de leitura):

```bash
docker compose -f docker/docker-compose.train.yaml build
docker compose -f docker/docker-compose.train.yaml run --rm train v7
```

ou, sem Docker, a partir da pasta `src/flight_delay/training/`: `python train.py v7`.

O treino lê um ficheiro `.env` na raiz (não versionado) com as variáveis do MLflow, por exemplo `MLFLOW_TRACKING_URI`.

## 5. Modelos e versionamento

| Versão | Pré-processamento |
|---|---|
| v1 | Features base (calendário, horas, duração, distância, categóricas) |
| v2 | + 33 features de histórico |
| v3 | + componentes cíclicas (mês, dia da semana, hora) |
| v4 | *TargetEncoder* multiclasse nas categóricas |
| v5, v6 | Codificação mista e interações codificadas |
| v7 | Features da v4 + pesos por classe no treino (melhor macro-F1 de teste) |

- Cada versão regista-se no MLflow como `xgboost_vN`; `models:/xgboost_v7/1` é a versão 1 dessa família.
- **Staging**: o workflow 03 compara as versões elegíveis (`0,50 × precision_ontime + 0,25 × macro-F1 + 0,25 × recall_severe`), testa-as num contentor temporário e atribui o alias `staging` à melhor que funcione.
- **Produção**: a promoção é **manual**. A equipa atribui o alias `champion` no MLflow e fixa um `MODEL_URI` numérico no ambiente `production` do GitHub. Detalhes e procedimento de recuperação em [`docs/decisions/promocao_modelos.md`](docs/decisions/promocao_modelos.md).

## 6. CI/CD

| Workflow | Quando corre | O que faz |
|---|---|---|
| `01_continuous_integration` | PR e *push* para `dev`/`main` | `ruff`, `pytest` (com cobertura da API), *build* da imagem e teste de fumo. Após *merge*: publica a imagem no GHCR (etiqueta = SHA do commit) e chama o 02. |
| `02_continuous_deployment` | Chamado pelo 01 e pelo 03 | Instala a imagem em staging (VM3, porta 8001) ou produção (VM2, porta 8080), repete o teste de fumo e faz *rollback* se falhar. Em produção arranca também o exportador. |
| `03_staging` | De 15 em 15 minutos e manual | Escolhe e valida o melhor modelo para staging. |
| `04_monitoring` | Alterações à monitorização em `main` e manual | Instala ou atualiza o Prometheus e o Grafana na VM1. |

O workflow de treino ficou como **exemplo inativo** em [`docs/workflows/05_training_vm3.yml`](docs/workflows/05_training_vm3.yml): o treino é pesado para as VMs e corre nos computadores da equipa.

Fluxo de trabalho: *branch* de funcionalidade, PR para `dev` (staging), PR de `dev` para `main` (produção).

## 7. Monitorização

- **Prometheus e Grafana** na VM1, a recolher as APIs de produção e de staging (etiqueta `env`). Painéis e regras estão em `deploy/` e são instalados pelo workflow 04.
- **Exportador** (VM2, porta 9101): de 5 em 5 minutos calcula o macro-F1 por dia completo (global, por companhia e por aeroporto de origem), o PSI das entradas e a parte das previsões ainda sem label, a partir do SQLite da API.
- **Alertas** em `deploy/prometheus/rules.yml`: API em baixo, erros 5xx, resposta lenta, falha a gravar, ausência de pedidos, queda do F1, subgrupos degradados, *drift* nas entradas e labels em falta. Aparecem na página *Alerts* do Prometheus e nos painéis do Grafana; **não enviam notificações externas**.
- As métricas de qualidade usam dias UTC completos, por isso a deteção de degradações dentro de um dia é tardia.

Decisões e justificação: [`docs/decisions/monitorizacao.md`](docs/decisions/monitorizacao.md).

Arrancar a monitorização no PC (para testes):

```bash
GRAFANA_PASSWORD=<password> TARGETS_FILE=../deploy/prometheus/targets.local.yml \
  docker compose -f docker/docker-compose.monitoring.yml up -d
```

## 8. Configuração

| Variável | Onde | Para quê |
|---|---|---|
| `MODEL_URI` | API, ambiente `production` e `staging` do GitHub | Modelo a carregar (`models:/<nome>/<versão>`). Vazio: modelo *dummy*. |
| `MLFLOW_TRACKING_URI` | API, treino, GitHub | Endereço do servidor MLflow. |
| `DATA_DIR` | API | Pasta da base SQLite (por omissão `/data`, um volume Docker). |
| `API_PORT` | `docker-compose.api.yml` | Porta local (por omissão 8000). |
| `GRAFANA_PASSWORD` | Segredo do GitHub / monitorização | Password do administrador do Grafana (obrigatória). |
| `TARGETS_FILE` | `docker-compose.monitoring.yml` | Alvos do Prometheus (por omissão `deploy/prometheus/targets.yml`). |

Nunca versionar segredos nem dados: usar os *secrets* e as variáveis dos ambientes do GitHub.

## 9. Estrutura do repositório

```
.github/workflows/   01 CI, 02 deploy, 03 staging, 04 monitorização
configs/             configuração
data/                dados (não versionados)
deploy/              Prometheus (alvos e alertas) e Grafana (painéis)
docker/              Dockerfiles e docker compose (API, MLflow, monitorização, treino)
docs/                decisões da equipa, relatório e exemplo de workflow de treino
src/flight_delay/
  data/              análise e preparação dos dados
  features/          cálculo das features de histórico (treino e serviço)
  serving/           API FastAPI, esquemas, features, base de dados e métricas
  monitoring/        exportador de qualidade e de drift
  training/          pré-processamento v1 a v7, afinação (Optuna) e treino
  staging.py         seleção e validação de modelos para staging
tests/               testes da API e unitários
```

## 10. Contribuir

1. Criar uma *branch* a partir de `dev`.
2. Antes de abrir o PR: `ruff check .` e `pytest`.
3. Abrir o PR para `dev` e preencher o modelo (propósito, mudanças, área, como foi testado). O CI tem de passar.
4. Não incluir dados pesados (CSV, Parquet) nem segredos.
5. A promoção para produção é feita por PR de `dev` para `main`.

## 11. Documentação

- [`docs/decisions/monitorizacao.md`](docs/decisions/monitorizacao.md): onde corre a monitorização e porquê.
- [`docs/decisions/promocao_modelos.md`](docs/decisions/promocao_modelos.md): staging automático, promoção manual e recuperação.
- [`docs/decisions/columns_not_used.txt`](docs/decisions/columns_not_used.txt): colunas descartadas e porquê.
- [`docs/report/`](docs/report/): notas de pré-processamento, afinação e treino.
- [`docs/workflows/05_training_vm3.yml`](docs/workflows/05_training_vm3.yml): exemplo (inativo) de treino em CI.
