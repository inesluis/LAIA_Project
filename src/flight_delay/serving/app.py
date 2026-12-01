# Serviço de inferência: classificação da severidade de atrasos de voos 

import logging
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, HTTPException
from .features import build_features
from .model_loader import load_model
from .schemas import ClassifyRequest, ClassifyResponse, LabelsRequest
from .storage import save_labels, save_predictions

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
    yield
    state.clear()

app = FastAPI(title="Flight Delay Severity API", lifespan=lifespan)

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

    return ClassifyResponse(classifications=preds)

@app.post("/labels")
def labels(req: LabelsRequest):
    # Guardar (por request_id, separando sandbox de live) é preciso para a monitorização.
    logger.info("labels request_id=%s mode=%s voos=%d", req.request_id, req.mode, len(req.labels))
    save_labels(req.request_id, req.mode, req.labels, req.outcomes)
    return {"status": "received"}