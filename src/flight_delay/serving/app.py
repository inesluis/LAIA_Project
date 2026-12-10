# Serviço de inferência: classificação da severidade de atrasos de voos

# Serve qualquer modelo registado (xgboost_v1 ... xgboost_v7): calcula as colunas que a
# assinatura do modelo carregado pede, ou seja as features por linha (features.py) e, se o
# modelo as pedir, as de histórico (features/history.py + BD).

import logging
import time
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

# Histórico calculado com as mesmas regras do treino (testado contra o preprocessing_v7
# em tests/unit/test_history.py).
from flight_delay.features.history import HISTORY_FEATURES, compute_history, history_queries

from . import metrics
from .config import MODEL_URI
from .features import build_features, select_for_model, to_model_types
from .model_loader import load_model
from .schemas import ClassifyRequest, ClassifyResponse, LabelsRequest
from .storage import init_db, load_history, save_labels, save_predictions

# logger do uvicorn: as mensagens aparecem no "docker logs"
logger = logging.getLogger("uvicorn.error")

VALID_LABELS = {"on_time", "moderate_delay", "severe_delay"}
# Target do treino: 0/1/2 -> rótulos pedidos pelos docentes. Texto passa tal e qual.
# shortcut: só inteiros ("0"), não floats ("0.0"); alargar se o modelo devolver floats.
NUMERIC_TO_LABEL = {"0": "on_time", "1": "moderate_delay", "2": "severe_delay"}
# Dias de histórico lidos da BD em cada pedido: chegam para as janelas de 50 voos
# e para o "hoje/ontem" das features de contexto.
HISTORY_DAYS = 30
# No leaderboard as labels de um dia só chegam depois de o dia acabar, por isso o histórico
# lido da BD está sempre desatualizado e o v7 prevê "severe" a mais (ver relatório, replay
# sobre 27 lotes: F1 0,264 com histórico contra 0,342 sem). False = features de histórico
# a NaN, como na sandbox. Para voltar ao comportamento anterior: True.
USE_HISTORY = False
state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # carrega o modelo uma única vez (no arranque) e não em cada pedido
    state["model"] = load_model()
    # assinatura do modelo no MLflow (colunas e tipos que aceita); o dummy não tem
    metadata = getattr(state["model"], "metadata", None)
    state["schema"] = metadata.get_input_schema() if metadata else None
    # cria/migra a BD antes de aceitar pedidos. Uma falha não impede a API de prever:
    # fica registada e a migração é tentada no próximo arranque.
    try:
        init_db()
    except Exception:
        logger.exception("erro a preparar a BD no arranque")
    metrics.MODEL_INFO.labels(MODEL_URI or "dummy").set(1)
    yield
    state.clear()

app = FastAPI(title="Flight Delay Severity API", lifespan=lifespan)

@app.middleware("http")
async def measure(request: Request, call_next):
    path = request.url.path
    if path not in metrics.TRACKED_PATHS:
        return await call_next(request)
    start = time.perf_counter()
    status = 500  # fica assim se houver uma exceção não tratada
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        metrics.REQUESTS.labels(path, str(status)).inc()
        metrics.LATENCY.labels(path).observe(time.perf_counter() - start)

@app.get("/metrics")
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


def history_features(df: pd.DataFrame, mode) -> pd.DataFrame:
    # Features de histórico dos voos do pedido, calculadas só com os voos cujo resultado
    # já chegou ao /labels (os que estão no histórico da BD).
    # - mesma regra do treino: só contam voos que aterraram antes da partida prevista;
    # - histórico separado por mode (a sandbox nunca entra no live); sem mode -> sem histórico;
    # - devolve o mesmo índice do df: nenhum voo é apagado nem reordenado.
    queries = history_queries(df)  # chaves de grupo + partida prevista em UTC
    if mode == "sandbox" or not USE_HISTORY:
        # Sandbox: não conta para o ranking e a BD tem a mesma amostra repetida milhares de
        # vezes: lê-la toda levava 48 s (o limite do leaderboard é 30 s). Continua a ser guardada.
        # Live com USE_HISTORY=False: ver o comentário de USE_HISTORY.
        return compute_history(queries, None)
    try:
        # desde HISTORY_DAYS antes do voo mais antigo do pedido (datas dos voos, não o relógio)
        since = (pd.to_datetime(df["FL_DATE"]).min() - pd.Timedelta(days=HISTORY_DAYS)).date()
        landed = load_history(mode, since)
    except Exception:
        # A BD falhar não pode impedir a previsão: segue com o histórico vazio
        # (features a NaN, que o XGBoost trata como valor em falta).
        metrics.STORAGE_ERRORS.inc()
        logger.exception("erro a ler o histórico; features de histórico a NaN")
        landed = None
    return compute_history(queries, landed)


def needs_history(schema) -> bool:
    # A v1 não tem features de histórico: para ela nem se lê a BD.
    # Sem assinatura (modelo dummy) calcula-se tudo.
    return schema is None or bool(set(schema.input_names()) & set(HISTORY_FEATURES))


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    logger.info("classify request_id=%s mode=%s voos=%d", req.request_id, req.mode, len(req.instances))

    # devolve lista vazia (um rótulo por registo = zero rótulos).
    if not req.instances:
        return ClassifyResponse(classifications=[])

    # uma linha por registo, pela ordem recebida -> ordem preservada.
    df = pd.DataFrame([r.model_dump() for r in req.instances])

    schema = state["schema"]
    try:
        features = build_features(df)          # todas as colunas por linha das v1-v7
        if needs_history(schema):
            history = history_features(df, req.mode)
            features = features.join(history)  # junta pelo índice -> mesma ordem do pedido
        # só as colunas que este modelo pede, com os tipos exatos da assinatura
        # (o MLflow recusa, por ex., int64 onde espera int32)
        features = to_model_types(select_for_model(features, schema), schema)
        preds = [str(p) for p in state["model"].predict(features)]
        preds = [NUMERIC_TO_LABEL.get(p, p) for p in preds]
    except Exception:
        # nunca expor o traceback ao cliente, mas registá-lo no "docker logs".
        logger.exception("erro na inferência request_id=%s", req.request_id)
        raise HTTPException(status_code=500, detail="Erro interno na inferência.")

    if len(preds) != len(req.instances) or not set(preds) <= VALID_LABELS:
        raise HTTPException(status_code=500, detail="Saída do modelo inválida.")

    save_predictions(req.request_id, req.mode, [r.model_dump(mode="json") for r in req.instances], preds)
    metrics.count_classes(metrics.PREDICTIONS, req.mode, preds)
    # TODO (metrics.py): contar os voos previstos sem histórico (arranque a frio,
    # grupos com poucos pedidos), para ver no Grafana quanto diferem do treino.

    return ClassifyResponse(classifications=preds)

@app.post("/labels")
def labels(req: LabelsRequest):
    # Guardar (por request_id, separando sandbox de live) é preciso para a monitorização.
    logger.info("labels request_id=%s mode=%s voos=%d", req.request_id, req.mode, len(req.labels))
    # Grava o rótulo em labels e o resultado em outcomes. A partir daqui o voo conta para o
    # histórico dos pedidos seguintes (load_history junta flights + outcomes + labels).
    save_labels(req.request_id, req.mode, req.labels, req.outcomes)
    metrics.count_classes(metrics.LABELS, req.mode, req.labels)
    return {"status": "received"}
