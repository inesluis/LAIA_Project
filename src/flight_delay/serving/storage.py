# Guarda previsões e labels num SQLite, dentro do volume montado em /data.
import json
import logging
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from .config import DATA_DIR, MODEL_URI
from .metrics import STORAGE_ERRORS

logger = logging.getLogger("uvicorn.error")

TABLES = """
CREATE TABLE IF NOT EXISTS predictions (
    request_id TEXT, position INTEGER, mode TEXT, received_at TEXT,
    model_uri TEXT, flight TEXT, prediction TEXT,
    PRIMARY KEY (request_id, position));
CREATE TABLE IF NOT EXISTS labels (
    request_id TEXT, position INTEGER, mode TEXT, received_at TEXT,
    label TEXT, outcome TEXT,
    PRIMARY KEY (request_id, position));
"""


def _save(sql, rows):
    # sem volume (testes, CI, PC) não se guarda nada
    if not os.path.isdir(DATA_DIR):
        return
    try:
        with closing(sqlite3.connect(os.path.join(DATA_DIR, "monitoring.db"), timeout=5)) as db:
            # WAL: o exportador pode ler enquanto a API grava
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(TABLES)
            with db:  # grava tudo ou nada
                db.executemany(sql, rows)
    except Exception:
        # falhar a gravar nunca pode partir a resposta
        STORAGE_ERRORS.inc()
        logger.exception("erro a guardar no volume")


def save_predictions(request_id, mode, flights, predictions):
    if not request_id:  # smoke tests: sem request_id nunca há labels
        return
    now = datetime.now(timezone.utc).isoformat()
    _save("INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?,?,?)",
          [(request_id, i, mode, now, MODEL_URI, json.dumps(f), p)
           for i, (f, p) in enumerate(zip(flights, predictions))])


def save_labels(request_id, mode, labels, outcomes):
    now = datetime.now(timezone.utc).isoformat()
    _save("INSERT OR REPLACE INTO labels VALUES (?,?,?,?,?,?)",
          [(request_id, i, mode, now, lab, json.dumps(o))
           for i, (lab, o) in enumerate(zip(labels, outcomes))])
