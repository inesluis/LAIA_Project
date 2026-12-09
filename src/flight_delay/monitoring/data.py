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
    by = ", grupo" if group else ""
    with closing(_connect(db_path)) as db:
        value, join = _flight_field(db, group) if group else ("", "")
        group_sql = f"{value} AS grupo," if group else ""
        query = f"""
            SELECT strftime(?, p.received_at) AS window, {group_sql}
                   l.label, p.prediction, COUNT(*) AS n
            FROM predictions p JOIN labels l
              ON p.request_id = l.request_id AND p.position = l.position
            {join}
            WHERE p.mode = ?
            GROUP BY window{by}, l.label, p.prediction
        """
        df = pd.read_sql_query(query, db, params=(window, mode))
    df = df.rename(columns={"grupo": group})
    df["window"] = pd.to_datetime(df["window"], utc=True)
    return df


FEATURES = ("DISTANCE", "CRS_DEP_TIME")  # campos numéricos do voo vigiados no drift (os de texto são os GROUPS)


def _connect(db_path):
    return sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)


def _flight_field(db, field):
    """SQL que dá um campo do voo, e o JOIN que precisa. O campo pode estar no JSON de
    predictions.flight ou na coluna própria da tabela flights (se essa tabela existir)."""
    from_json = f"json_extract(p.flight, '$.{field}')"
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'flights'").fetchone():
        return from_json, ""
    return (f"COALESCE(f.{field.lower()}, {from_json})",
            "LEFT JOIN flights f ON f.request_id = p.request_id AND f.position = p.position")


def first_prediction_time(db_path, mode="live"):
    """Hora (UTC) da primeira previsão guardada, ou None se ainda não há nenhuma."""
    with closing(_connect(db_path)) as db:
        first = db.execute("SELECT MIN(received_at) FROM predictions WHERE mode = ?", (mode,)).fetchone()[0]
    return pd.Timestamp(first) if first else None


def feature_values(db_path, field, start, end, mode="live"):
    """Valores de um campo numérico do voo, nas previsões entre `start` e `end` (datetimes UTC)."""
    if field not in FEATURES:
        raise ValueError(f"field tem de ser um de {FEATURES}")
    with closing(_connect(db_path)) as db:
        value, join = _flight_field(db, field)
        query = f"""SELECT CAST({value} AS REAL) FROM predictions p {join}
                    WHERE p.mode = ? AND p.received_at >= ? AND p.received_at < ?"""
        rows = db.execute(query, (mode, start.isoformat(), end.isoformat())).fetchall()
    return [r[0] for r in rows if r[0] is not None]


def category_counts(db_path, field, start, end, mode="live"):
    """Quantos voos há por valor de um campo de texto do voo (companhia, origem), nas previsões entre `start` e `end`."""
    if field not in GROUPS:
        raise ValueError(f"field tem de ser um de {GROUPS}")
    with closing(_connect(db_path)) as db:
        value, join = _flight_field(db, field)
        query = f"""SELECT COALESCE({value}, '?') AS grupo, COUNT(*) FROM predictions p {join}
                    WHERE p.mode = ? AND p.received_at >= ? AND p.received_at < ? GROUP BY grupo"""
        rows = db.execute(query, (mode, start.isoformat(), end.isoformat())).fetchall()
    return pd.Series(dict(rows), dtype="float64")


def unlabelled(db_path, start, end, mode="live"):
    """(previsões, previsões sem label) entre `start` e `end`."""
    with closing(_connect(db_path)) as db:
        total, missing = db.execute("""
            SELECT COUNT(*), COALESCE(SUM(l.request_id IS NULL), 0) FROM predictions p
            LEFT JOIN labels l ON l.request_id = p.request_id AND l.position = p.position
            WHERE p.mode = ? AND p.received_at >= ? AND p.received_at < ?""",
            (mode, start.isoformat(), end.isoformat())).fetchone()
    return total, missing
