# Exportador: lê o monitoring.db (só leitura) e publica em /metrics, para o Prometheus,
# a qualidade do modelo (macro-F1) e o drift das entradas (PSI).
# Arranque: python -m flight_delay.monitoring.exporter
import logging
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
from prometheus_client import Gauge, start_http_server

from .data import (DAILY, FEATURES, GROUPS, category_counts, confusion_counts, feature_values,
                   first_prediction_time, unlabelled)
from .drift import psi, psi_categories
from .quality import always_on_time_f1, class_metrics, macro_f1_from_counts

logger = logging.getLogger("exporter")

# As labels chegam 1 a 10,5 h depois da previsão (medido na produção a 6/12).
# Só se avalia um dia quando já passaram 12 h do seu fim, para estar completo.
LABEL_LAG = timedelta(hours=12)
TREND_DAYS = 7

F1 = Gauge("flights_macro_f1", "macro-F1 do dia completo mais recente", ["scope", "group"])
SIZE = Gauge("flights_macro_f1_flights", "Voos com label usados nesse F1", ["scope", "group"])
PRECISION = Gauge("flights_precision", "Precisão de cada classe (dia completo mais recente)", ["classe"])
RECALL = Gauge("flights_recall", "Recall de cada classe (dia completo mais recente)", ["classe"])
BASELINE = Gauge("flights_macro_f1_baseline", "macro-F1 de responder sempre on_time, no mesmo dia", ["scope"])
TREND = Gauge("flights_macro_f1_daily", "macro-F1 global de cada um dos últimos dias completos", ["day"])
UNLABELLED = Gauge("flights_unlabelled", "Previsões live de há 12 a 36 h ainda sem label", ["janela"])
UNLABELLED_SHARE = Gauge("flights_unlabelled_share", "Parte das previsões live de há 12 a 36 h ainda sem label", ["janela"])
WINDOW = Gauge("flights_quality_window_start_seconds", "Início (UTC) do dia avaliado")
PSI = Gauge("flights_feature_psi", "PSI das últimas 24 h face à referência", ["feature"])
LAST_OK = Gauge("flights_exporter_last_success_seconds", "Última atualização bem sucedida")


def publish_quality(db, now, min_support):
    end = (now - LABEL_LAG).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=1)
    for gauge in (F1, SIZE, PRECISION, RECALL, BASELINE, TREND):
        gauge.clear()
    WINDOW.set(start.timestamp())
    for scope, field in (("global", None), ("carrier", "OP_UNIQUE_CARRIER"), ("origin", "ORIGIN")):
        counts = confusion_counts(db, window=DAILY, group=field)
        if field is None:  # evolução diária: vem da BD, não depende de há quanto tempo o Prometheus corre
            recent = counts[(counts["window"] > pd.Timestamp(start - timedelta(days=TREND_DAYS)))
                            & (counts["window"] <= pd.Timestamp(start))]
            for _, row in macro_f1_from_counts(recent, min_support).iterrows():
                TREND.labels(row["window"].strftime("%Y-%m-%d")).set(row["macro_f1"])
        counts = counts[counts["window"] == pd.Timestamp(start)]
        if field is None:  # referência, precisão e recall por classe só no global
            if counts["n"].sum() >= min_support:
                BASELINE.labels("global").set(always_on_time_f1(counts))
            for classe, (precision, recall) in class_metrics(counts).items():
                if precision == precision:  # ignora NaN
                    PRECISION.labels(classe).set(precision)
                if recall == recall:
                    RECALL.labels(classe).set(recall)
        day = macro_f1_from_counts(counts, min_support)
        for _, row in day.iterrows():
            group = row[field] if field else "all"
            F1.labels(scope, group).set(row["macro_f1"])
            SIZE.labels(scope, group).set(row["n"])


def publish_drift(db, now, reference_days):
    # shortcut: referência provisória = os primeiros dias de produção; trocar pela amostra
    # do treino quando a houver.
    PSI.clear()
    first = first_prediction_time(db)
    if first is None:
        return
    ref_start, ref_end = first, first + timedelta(days=reference_days)
    current_start = now - timedelta(hours=24)
    if current_start < ref_end:  # ainda não há um dia depois da referência
        return
    for feature in FEATURES:
        value = psi(feature_values(db, feature, ref_start, ref_end),
                    feature_values(db, feature, current_start, now))
        if value == value:  # ignora NaN (sem dados)
            PSI.labels(feature).set(value)
    for field in GROUPS:  # companhia e origem: mudou a mistura de voos?
        value = psi_categories(category_counts(db, field, ref_start, ref_end),
                               category_counts(db, field, current_start, now))
        if value == value:
            PSI.labels(field).set(value)


def publish_labels(db, now):
    # As labels chegam até 10,5 h depois: de há 12 a 36 h já deviam todas ter chegado.
    UNLABELLED.clear()
    UNLABELLED_SHARE.clear()
    total, missing = unlabelled(db, now - timedelta(hours=36), now - LABEL_LAG)
    if total:
        UNLABELLED.labels("12-36 h").set(missing)
        UNLABELLED_SHARE.labels("12-36 h").set(missing / total)


def refresh(db, now=None, min_support=30, reference_days=2):
    now = now or datetime.now(timezone.utc)
    publish_quality(db, now, min_support)
    publish_drift(db, now, reference_days)
    publish_labels(db, now)
    LAST_OK.set(now.timestamp())


def main():
    db = os.environ.get("MONITORING_DB", "/data/monitoring.db")
    every = int(os.environ.get("REFRESH_SECONDS", "300"))
    start_http_server(int(os.environ.get("EXPORTER_PORT", "9101")))
    while True:
        try:
            refresh(db)
        except Exception:
            # mantém os valores anteriores; LAST_OK deixa de avançar e dá para alertar
            logger.exception("falha a atualizar")
        time.sleep(every)


if __name__ == "__main__":
    main()
