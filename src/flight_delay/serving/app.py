# Serviço de inferência: classificação da severidade de atrasos de voos

# Serve qualquer modelo registado (xgboost_v1 ... xgboost_v7): calcula as colunas que a
# assinatura do modelo carregado pede, ou seja as features por linha (features.py) e, se o
# modelo as pedir, as de histórico (features/history.py + BD).

import logging
import os
import time
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

# Histórico calculado com as mesmas regras do treino (testado contra o preprocessing_v7
# em tests/unit/test_history.py).
from flight_delay.features.history import HISTORY_FEATURES, compute_history, history_queries

from . import metrics, storage
from .config import MODEL_URI
from .history_cache import HistoryCache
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
# Dias de histórico lidos da BD em cada pedido. 7 dias cobrem o "hoje/ontem" das
# features de contexto e quase todas as janelas de 50 voos; rotas pouco voadas
# ficam com janela incompleta. Trade-off pela latência do /classify (30 dias ~5-7 s).
HISTORY_DAYS = 7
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
    # histórico do live em memória (só se o modelo usar features de histórico), carregado
    # numa thread para não atrasar o arranque. Enquanto carrega, ou se falhar, o /classify
    # live segue sem histórico; depois de uma falha, o próximo /labels tenta outra vez.
    # Sem volume (testes, CI) não há histórico para guardar: o /classify segue o caminho antigo.
    state["history"] = None
    if needs_history(state["schema"]) and os.path.isdir(storage.DATA_DIR):
        state["history"] = HistoryCache("live", HISTORY_DAYS)
        state["history"].start_loading()
    metrics.MODEL_INFO.labels(MODEL_URI or "dummy").set(1)
    yield
    if state.get("history") is not None:
        state["history"].wait_loaded(timeout=30)   # não deixar a thread a meio ao desligar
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
    if mode == "sandbox":
        # Não conta para o ranking e a BD tem a mesma amostra repetida milhares de vezes:
        # lê-la toda levava 48 s (o limite do leaderboard é 30 s). Continua a ser guardada.
        return compute_history(queries, None)
    # desde HISTORY_DAYS antes do voo mais antigo do pedido (datas dos voos, não o relógio)
    since = (pd.to_datetime(df["FL_DATE"]).min() - pd.Timedelta(days=HISTORY_DAYS)).date()
    cache = state.get("history")
    if cache is not None and mode == cache.mode:
        features = cache.features_for(mode, since, queries)
        if features is not None:
            return features                  # sem ler a BD
        # Cache a carregar (arranque), desligada (erro da BD) ou pedido mais antigo do que a
        # janela: ler a BD leva segundos e o leaderboard só espera 0,5 s. Segue sem histórico
        # (features a NaN, que o XGBoost trata como valor em falta).
        logger.warning("histórico em memória indisponível (mode=%s, desde %s): features de histórico a NaN",
                       mode, since)
        return compute_history(queries, None)
    try:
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
def classify(req: ClassifyRequest, background: BackgroundTasks):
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

    # Grava depois de enviar a resposta: a gravação não conta para a latência do cliente.
    # O save_predictions apanha os próprios erros (storage_errors_total), por isso uma falha
    # aqui nunca chega ao cliente. Os dados passam já prontos: o req não é usado depois.
    flights = [r.model_dump(mode="json") for r in req.instances]
    background.add_task(save_predictions, req.request_id, req.mode, flights, preds)
    metrics.count_classes(metrics.PREDICTIONS, req.mode, preds)
    # TODO (metrics.py): contar os voos previstos sem histórico (arranque a frio,
    # grupos com poucos pedidos), para ver no Grafana quanto diferem do treino.

    return ClassifyResponse(classifications=preds)

@app.post("/labels")
def labels(req: LabelsRequest, background: BackgroundTasks):
    # Guardar (por request_id, separando sandbox de live) é preciso para a monitorização.
    logger.info("labels request_id=%s mode=%s voos=%d", req.request_id, req.mode, len(req.labels))
    # Grava o rótulo em labels e o resultado em outcomes. A partir daqui o voo conta para o
    # histórico dos pedidos seguintes (load_history junta flights + outcomes + labels).
    save_labels(req.request_id, req.mode, req.labels, req.outcomes)
    metrics.count_classes(metrics.LABELS, req.mode, req.labels)
    # Os voos deste pedido entram no histórico em memória depois de responder.
    if state.get("history") is not None:
        background.add_task(state["history"].add, req.mode, req.request_id)
    return {"status": "received"}
