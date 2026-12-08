"""O exportador tem de ler o que a API grava, no formato antigo (JSON) e no da tabela flights."""

import sqlite3
from datetime import datetime, timedelta, timezone

from flight_delay.monitoring import data
from flight_delay.serving import storage

NOW = datetime.now(timezone.utc)
FLIGHT = {"OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DISTANCE": 2475}


def read(db):
    counts = data.confusion_counts(db, group="OP_UNIQUE_CARRIER")
    distances = data.feature_values(db, "DISTANCE", NOW - timedelta(hours=1), NOW + timedelta(hours=1))
    return list(counts["OP_UNIQUE_CARRIER"]), distances


def test_reads_what_the_api_saves(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path))
    storage.save_predictions("r1", "live", [FLIGHT], ["on_time"])
    storage.save_labels("r1", "live", ["on_time"], [{"ARR_DELAY": 0}])
    assert read(tmp_path / "monitoring.db") == (["AA"], [2475.0])


def test_reads_the_flights_table(tmp_path):
    path = tmp_path / "monitoring.db"
    with sqlite3.connect(path) as db:
        db.executescript(storage.TABLES)
        db.execute("CREATE TABLE IF NOT EXISTS flights "
                   "(request_id, position, mode, op_unique_carrier, origin, distance)")
        db.execute("INSERT INTO predictions VALUES ('r1', 0, 'live', ?, 'm', NULL, 'on_time')", (NOW.isoformat(),))
        db.execute("INSERT INTO labels VALUES ('r1', 0, 'live', ?, 'on_time', NULL)", (NOW.isoformat(),))
        db.execute("INSERT INTO flights (request_id, position, mode, op_unique_carrier, origin, distance) "
                   "VALUES ('r1', 0, 'live', 'AA', 'JFK', 2475)")
    db.close()
    assert read(path) == (["AA"], [2475.0])
