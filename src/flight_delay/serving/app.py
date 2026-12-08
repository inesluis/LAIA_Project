# Serviço de inferência: classificação da severidade de atrasos de voos 

import logging
import time
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from . import metrics
from .config import MODEL_URI
from .features import build_features
from .model_loader import load_model
from .schemas import ClassifyRequest, ClassifyResponse, LabelsRequest
from .storage import init_db, save_labels, save_predictions

# logger do uvicorn: as mensagens aparecem no "docker logs"
logger = logging.getLogger("uvicorn.error")

VALID_LABELS = {"on_time", "moderate_delay", "severe_delay"}
# Target do treino: 0/1/2 -> rótulos pedidos pelos docentes. Texto passa tal e qual.
# shortcut: só inteiros ("0"), não floats ("0.0"); alargar se o modelo devolver floats.
NUMERIC_TO_LABEL = {"0": "on_time", "1": "moderate_delay", "2": "severe_delay"}
state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # carrega o modelo uma única vez (no arranque) e não em cada pedido 
    state["model"] = load_model()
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

@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    logger.info("classify request_id=%s mode=%s voos=%d", req.request_id, req.mode, len(req.instances))

    # devolve lista vazia (um rótulo por registo = zero rótulos).
    if not req.instances:
        return ClassifyResponse(classifications=[])

    # uma linha por registo, pela ordem recebida -> ordem preservada.
    df = pd.DataFrame([r.model_dump() for r in req.instances])

    try:
        preds = [str(p) for p in state["model"].predict(build_features(df))]
        preds = [NUMERIC_TO_LABEL.get(p, p) for p in preds]
    except Exception:
        # nunca expor o traceback ao cliente, mas registá-lo no "docker logs".
        logger.exception("erro na inferência request_id=%s", req.request_id)
        raise HTTPException(status_code=500, detail="Erro interno na inferência.")

    if len(preds) != len(req.instances) or not set(preds) <= VALID_LABELS:
        raise HTTPException(status_code=500, detail="Saída do modelo inválida.")

    save_predictions(req.request_id, req.mode, [r.model_dump(mode="json") for r in req.instances], preds)
    metrics.count_classes(metrics.PREDICTIONS, req.mode, preds)

    return ClassifyResponse(classifications=preds)

@app.post("/labels")
def labels(req: LabelsRequest):
    # Guardar (por request_id, separando sandbox de live) é preciso para a monitorização.
    logger.info("labels request_id=%s mode=%s voos=%d", req.request_id, req.mode, len(req.labels))
    save_labels(req.request_id, req.mode, req.labels, req.outcomes)
    metrics.count_classes(metrics.LABELS, req.mode, req.labels)
    return {"status": "received"}