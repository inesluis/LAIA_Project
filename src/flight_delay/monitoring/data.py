# Lê o monitoring.db (escrito pela API em serving/storage.py). A contagem é feita pelo SQLite:
# para o Python só chegam os totais, não os voos.
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

GROUPS = ("OP_UNIQUE_CARRIER", "ORIGIN")  # campos do voo (JSON) por onde se pode agrupar
HOURLY = "%Y-%m-%dT%H:00:00Z"
DAILY = "%Y-%m-%dT00:00:00Z"


def confusion_counts(db_path, mode="live", window=HOURLY, group=None):
    """Quantos voos há por janela, [grupo], label real e previsão. Só voos que já têm label.
    A janela é a da previsão (`received_at`), não a da chegada da label.
    Abre o ficheiro só em leitura; não bloqueia a API porque ela o põe em modo WAL (storage.py)."""
    if group is not None and group not in GROUPS:
        raise ValueError(f"group tem de ser um de {GROUPS}")
    group_sql = f"json_extract(p.flight, '$.{group}') AS {group}," if group else ""
    by = f", {group}" if group else ""
    query = f"""
        SELECT strftime(?, p.received_at) AS window, {group_sql}
               l.label, p.prediction, COUNT(*) AS n
        FROM predictions p JOIN labels l
          ON p.request_id = l.request_id AND p.position = l.position
        WHERE p.mode = ?
        GROUP BY window{by}, l.label, p.prediction
    """
    with closing(_connect(db_path)) as db:
        df = pd.read_sql_query(query, db, params=(window, mode))
    df["window"] = pd.to_datetime(df["window"], utc=True)
    return df


FEATURES = ("DISTANCE", "CRS_DEP_TIME", "CRS_ELAPSED_TIME")  # campos numéricos do voo vigiados no drift


def _connect(db_path):
    return sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)


def first_prediction_time(db_path, mode="live"):
    """Hora (UTC) da primeira previsão guardada, ou None se ainda não há nenhuma."""
    with closing(_connect(db_path)) as db:
        first = db.execute("SELECT MIN(received_at) FROM predictions WHERE mode = ?", (mode,)).fetchone()[0]
    return pd.Timestamp(first) if first else None


def feature_values(db_path, field, start, end, mode="live"):
    """Valores de um campo numérico do voo, nas previsões entre `start` e `end` (datetimes UTC)."""
    if field not in FEATURES:
        raise ValueError(f"field tem de ser um de {FEATURES}")
    query = f"""SELECT CAST(json_extract(flight, '$.{field}') AS REAL) FROM predictions
                WHERE mode = ? AND received_at >= ? AND received_at < ?"""
    with closing(_connect(db_path)) as db:
        rows = db.execute(query, (mode, start.isoformat(), end.isoformat())).fetchall()
    return [r[0] for r in rows if r[0] is not None]
