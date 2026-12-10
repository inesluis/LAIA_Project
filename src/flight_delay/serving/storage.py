# Guarda previsões e labels num SQLite, dentro do volume montado em /data.
#
# Tabelas:
#   predictions -> uma linha por voo previsto: request_id, mode, hora, modelo e previsão
#   labels      -> uma linha por resultado recebido: request_id, mode, hora e rótulo
#   flights     -> os dados de cada voo do pedido, em colunas (escrita no /classify)
#   outcomes    -> o resultado real de cada voo, em colunas + JSON completo (escrita no /labels)
# Todas ligadas por (request_id, position).
#
# As colunas flight (predictions) e outcome (labels) eram JSON com os dados do voo e do
# resultado. Desde que existem flights e outcomes ficam a NULL nas linhas novas; as linhas
# antigas mantêm o JSON e são copiadas uma vez para as tabelas novas (init_db, chamada no
# arranque da API).
import json
import logging
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd

from .config import DATA_DIR, MODEL_URI
from .metrics import STORAGE_ERRORS

logger = logging.getLogger("uvicorn.error")

# Campos do pedido guardados em flights (os do FlightRecord, em schemas.py).
# Coluna = nome do campo em minúsculas. Um campo novo no FlightRecord tem de ser
# acrescentado aqui e à tabela (ALTER TABLE), porque o IF NOT EXISTS não muda tabelas.
FLIGHT_FIELDS = [
    "FL_DATE", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST",
    "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME", "DISTANCE",
    "YEAR", "QUARTER", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK",
    "ORIGIN_AIRPORT_ID", "ORIGIN_CITY_MARKET_ID", "ORIGIN_STATE_FIPS",
    "DEST_AIRPORT_ID", "DEST_CITY_MARKET_ID", "DEST_STATE_FIPS", "DISTANCE_GROUP",
]

# Campos do resultado com coluna própria em outcomes. Os que não vierem ficam a NULL;
# os que vierem e não estiverem aqui ficam só no raw (JSON completo do resultado).
OUTCOME_FIELDS = [
    "ARR_DELAY",                    # atraso à chegada: dá o TARGET e entra no histórico
    "CANCELLED", "DIVERTED",        # voos que o treino remove (clean_flight_data)
    "DEP_TIME", "DEP_DELAY",        # partida real
    "ARR_TIME",                     # chegada real
    "CARRIER_DELAY", "WEATHER_DELAY", "NAS_DELAY",
    "SECURITY_DELAY", "LATE_AIRCRAFT_DELAY",   # causas do atraso (BTS)
]

_FLIGHT_COLS = [f.lower() for f in FLIGHT_FIELDS]
_OUTCOME_COLS = [f.lower() for f in OUTCOME_FIELDS]

# Só CREATE ... IF NOT EXISTS: as tabelas que já existem (e os seus dados) ficam como estão,
# as novas são criadas na primeira ligação. Nunca DROP. Atenção: isto não acrescenta colunas
# a tabelas que já existem (para isso seria preciso um ALTER TABLE).
TABLES = f"""
CREATE TABLE IF NOT EXISTS predictions (
    request_id TEXT, position INTEGER, mode TEXT, received_at TEXT,
    model_uri TEXT, flight TEXT, prediction TEXT,
    PRIMARY KEY (request_id, position));
CREATE TABLE IF NOT EXISTS labels (
    request_id TEXT, position INTEGER, mode TEXT, received_at TEXT,
    label TEXT, outcome TEXT,
    PRIMARY KEY (request_id, position));
CREATE TABLE IF NOT EXISTS flights (
    request_id TEXT, position INTEGER, mode TEXT,
    {", ".join(_FLIGHT_COLS)},
    PRIMARY KEY (request_id, position));
CREATE TABLE IF NOT EXISTS outcomes (
    request_id TEXT, position INTEGER,
    {", ".join(_OUTCOME_COLS)},
    raw TEXT,
    PRIMARY KEY (request_id, position));
CREATE INDEX IF NOT EXISTS ix_flights_mode_date ON flights (mode, fl_date);
"""

# Colunas devolvidas pelo load_history (histórico para as features)
HISTORY_COLUMNS = [
    "request_id", "position",
    "fl_date", "origin", "dest", "origin_airport_id", "dest_airport_id", "op_unique_carrier",
    "crs_dep_time", "crs_elapsed_time", "arr_delay", "target",
]

# Versão do esquema guardada na própria BD (PRAGMA user_version). 0 = BD nova ou de uma versão
# antiga; 1 = JSON antigos já copiados para flights/outcomes. Assim a cópia corre uma vez na
# vida da BD, e não em cada arranque.
SCHEMA_VERSION = 1


def _migrate(db):
    # Copia as linhas antigas (JSON em predictions.flight e labels.outcome) para flights e
    # outcomes. INSERT OR IGNORE: se for interrompida e correr outra vez, não duplica nada.
    # O JSON antigo fica onde está, como cópia de segurança.
    flight_values = ", ".join(f"json_extract(flight, '$.{f}')" for f in FLIGHT_FIELDS)
    outcome_values = ", ".join(f"json_extract(outcome, '$.{f}')" for f in OUTCOME_FIELDS)
    with db:
        db.execute(f"""
            INSERT OR IGNORE INTO flights (request_id, position, mode, {", ".join(_FLIGHT_COLS)})
            SELECT request_id, position, mode, {flight_values}
            FROM predictions WHERE flight IS NOT NULL""")
        db.execute(f"""
            INSERT OR IGNORE INTO outcomes (request_id, position, {", ".join(_OUTCOME_COLS)}, raw)
            SELECT request_id, position, {outcome_values}, outcome
            FROM labels WHERE outcome IS NOT NULL""")
        db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")  # na mesma transação: tudo ou nada


def _connect():
    path = os.path.join(DATA_DIR, "monitoring.db")
    db = sqlite3.connect(path, timeout=5)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(TABLES)  # cria as tabelas que faltarem (também antes de uma leitura)
    return db


def init_db():
    # Chamada uma vez no arranque da API (lifespan), antes de aceitar pedidos: cria as tabelas
    # e, se a BD ainda não foi migrada, copia os JSON antigos. Pode demorar com muitas linhas,
    # por isso não pode ficar no caminho de um /classify.
    if not os.path.isdir(DATA_DIR):
        return
    with closing(_connect()) as db:
        if db.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
            logger.info("a migrar a BD para as tabelas flights/outcomes...")
            _migrate(db)
            logger.info("migração concluída")


def _write(work):
    # sem volume (testes, CI, PC) não se guarda nada
    if not os.path.isdir(DATA_DIR):
        return
    try:
        with closing(_connect()) as db:
            with db:  # grava tudo ou nada (nas duas tabelas)
                work(db)
    except Exception:
        # falhar a gravar nunca pode partir a resposta
        STORAGE_ERRORS.inc()
        logger.exception("erro a guardar no volume")


def _insert(table, n_values):
    return f"INSERT OR REPLACE INTO {table} VALUES ({','.join('?' * n_values)})"


def _scalar(value):
    # o resultado pode trazer valores compostos (listas, dicionários): ficam como JSON
    return json.dumps(value) if isinstance(value, (dict, list)) else value


def save_predictions(request_id, mode, flights, predictions):
    if not request_id:  # smoke tests: sem request_id nunca há labels
        return
    now = datetime.now(timezone.utc).isoformat()
    pred_rows = [(request_id, i, mode, now, MODEL_URI, None, p)   # flight = NULL: vai para flights
                 for i, p in enumerate(predictions)]
    flight_rows = [(request_id, i, mode, *(f.get(field) for field in FLIGHT_FIELDS))
                   for i, f in enumerate(flights)]

    def work(db):
        db.executemany(_insert("predictions", 7), pred_rows)
        db.executemany(_insert("flights", 3 + len(FLIGHT_FIELDS)), flight_rows)

    _write(work)


def save_labels(request_id, mode, labels, outcomes):
    now = datetime.now(timezone.utc).isoformat()
    label_rows = [(request_id, i, mode, now, lab, None)              # outcome = NULL: vai para outcomes
                  for i, lab in enumerate(labels)]
    outcome_rows = [(request_id, i, *(_scalar(o.get(field)) for field in OUTCOME_FIELDS), json.dumps(o))
                    for i, o in enumerate(outcomes)]

    def work(db):
        db.executemany(_insert("labels", 6), label_rows)
        db.executemany(_insert("outcomes", 2 + len(OUTCOME_FIELDS) + 1), outcome_rows)

    _write(work)


def load_history(mode, since, request_id=None):
    # Voos com resultado conhecido de um mode, com data (FL_DATE) >= since (date ou
    # "AAAA-MM-DD"), para as features de histórico. Com request_id, só os desse pedido
    # (a cache do histórico acrescenta assim os voos de cada /labels).
    # - Filtra pela data dos voos e não pelo relógio: a sandbox pode usar datas antigas.
    # - Aplica as regras do clean_flight_data do treino: fora ficam os voos cancelados ou
    #   desviados, sem ARR_DELAY, sem tempo de voo válido ou com chegada antes da partida.
    # - TARGET com as mesmas classes do add_target do treino.
    # Ao contrário das gravações, os erros sobem: quem chama decide o que fazer
    # (o /classify prevê na mesma, com as features de histórico a NaN).
    if not mode or not os.path.isdir(DATA_DIR):
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    where, params = "f.mode = ? AND f.fl_date >= ?", [mode, str(since)]
    if request_id is not None:
        where, params = where + " AND f.request_id = ?", params + [request_id]
    with closing(_connect()) as db:
        return pd.read_sql_query(f"""
            SELECT f.request_id, f.position,
                   f.fl_date, f.origin, f.dest, f.origin_airport_id, f.dest_airport_id,
                   f.op_unique_carrier, f.crs_dep_time, f.crs_elapsed_time, o.arr_delay,
                   CASE WHEN o.arr_delay < 15 THEN 0 WHEN o.arr_delay < 60 THEN 1 ELSE 2 END AS target
            FROM flights f
            JOIN outcomes o USING (request_id, position)
            JOIN labels l USING (request_id, position)
            WHERE {where}
              AND COALESCE(o.cancelled, 0) != 1 AND COALESCE(o.diverted, 0) != 1
              AND o.arr_delay IS NOT NULL
              AND f.crs_elapsed_time > 0
              AND o.arr_delay + f.crs_elapsed_time >= 0""",
            db, params=params)


def latest_flight_date(mode):
    # Data (FL_DATE, "AAAA-MM-DD") do voo mais recente pedido num mode, ou None se não houver.
    # Usa o índice (mode, fl_date): não lê a tabela. Os erros sobem, como no load_history.
    if not mode or not os.path.isdir(DATA_DIR):
        return None
    with closing(_connect()) as db:
        return db.execute("SELECT MAX(fl_date) FROM flights WHERE mode = ?", (mode,)).fetchone()[0]
