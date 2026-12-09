# Histórico de um mode (o live) em memória, para o /classify não ler a BD em cada pedido.
#
# - start_loading(): no arranque, numa thread, lê os voos dos últimos `days` dias antes do
#   voo mais recente da BD e prepara-os (features.history.prepare_stored: fusos, grupos,
#   ordenação, somas). Até acabar, o /classify live segue sem histórico (features a NaN).
# - add(): depois de cada /labels, lê só os voos desse pedido, junta-os, tira os que
#   saíram da janela e volta a preparar. Corre em segundo plano, fora do /classify.
# - features_for(): o /classify calcula só os voos do pedido sobre o histórico já preparado.
#
# As linhas guardadas ficam compactas (_compact): só as colunas que a preparação usa, os
# textos repetidos como category e a partida em UTC (dep_utc) já calculada. A conversão
# de fusos, a parte mais cara, corre uma vez por voo e não em cada reconstrução.
#
# O /classify lê o histórico preparado sem lock: nunca é alterado, só substituído inteiro
# (uma atribuição). O lock serve só para dois add() não se misturarem.
#
# Se a BD falhar a carregar ou a acrescentar, a cache desliga-se (covers() -> False) e o
# /classify live segue sem histórico: ler a BD levaria segundos e o leaderboard só espera
# 0,5 s. O add() seguinte tenta carregar tudo outra vez.
import logging
import os
import threading
from datetime import date, timedelta

import pandas as pd

from flight_delay.features.history import features_from_prepared, prepare_stored, stored_dep_utc

from . import storage
from .metrics import STORAGE_ERRORS
from .storage import latest_flight_date, load_history

logger = logging.getLogger("uvicorn.error")

_NO_START = "0000-00-00"   # BD sem voos: a cache cobre qualquer data

# Colunas do load_history que a cache guarda: as que a preparação usa (prepare_stored) mais
# request_id/position (tirar duplicados) e fl_date (janela). Ficam de fora mode, dest, ...
_KEEP = ["request_id", "position", "fl_date", "origin", "origin_airport_id", "dest_airport_id",
         "op_unique_carrier", "crs_dep_time", "crs_elapsed_time", "arr_delay", "target", "dep_utc"]
_CATEGORIES = ["request_id", "origin", "op_unique_carrier"]   # textos muito repetidos


class HistoryCache:
    def __init__(self, mode: str, days: int):
        self.mode, self.days = mode, days
        self._lock = threading.Lock()
        self._rows = None    # voos do load_history; None = por carregar (ou desligada)
        self._ready = None   # (início da janela "AAAA-MM-DD", PreparedHistory ou None)
        self._loader = None  # thread do carregamento inicial

    def start_loading(self):
        # Carrega numa thread: a API aceita pedidos logo no arranque e, até acabar,
        # o /classify live segue sem histórico (covers() -> False).
        self._loader = threading.Thread(target=self.load, name="history-load", daemon=True)
        self._loader.start()

    def wait_loaded(self, timeout=None):
        if self._loader is not None:
            self._loader.join(timeout)

    def load(self):
        with self._lock:
            self._load()

    def covers(self, mode, since) -> bool:
        # A cache serve se for o mesmo mode e tiver os voos desde `since`.
        return self._covering(mode, since) is not None

    def features_for(self, mode, since, queries: pd.DataFrame):
        # Features das consultas se a cache cobrir o pedido; senão None (o /classify segue
        # sem histórico). Lê o _ready uma só vez: um add() que falhe a meio (e ponha o
        # _ready a None) não afeta um pedido que já passou a verificação.
        ready = self._covering(mode, since)
        return None if ready is None else features_from_prepared(queries, ready[1])

    def _covering(self, mode, since):
        ready = self._ready   # uma leitura: o add() pode trocá-lo a qualquer momento
        if ready is None or mode != self.mode or str(since) < ready[0]:
            return None
        return ready

    def add(self, mode, request_id):
        if mode != self.mode:
            return
        with self._lock:
            if self._rows is None:   # nunca carregou ou desligou-se: tenta tudo outra vez
                self._load()
                return
            try:
                start = self._ready[0]
                new = load_history(self.mode, start, request_id)
                if new.empty:
                    return
                new = _compact(new)   # fusos só dos voos novos
                rows = new if self._rows.empty else pd.concat([self._rows, new], ignore_index=True)
                # /labels repetido para o mesmo pedido: fica o mais recente
                rows = rows.drop_duplicates(["request_id", "position"], keep="last")
                rows = _compact(rows)   # o concat de category diferentes volta a object
                start = max(start, _window_start(rows["fl_date"].max(), self.days))
                rows = rows[rows["fl_date"] >= start].reset_index(drop=True)
                self._publish(rows, start)
            except Exception:
                self._fail("erro a acrescentar ao histórico em memória")

    def _load(self):
        if not os.path.isdir(storage.DATA_DIR):   # sem volume (testes, CI): fica desligada
            return
        try:
            latest = latest_flight_date(self.mode)
            start = _NO_START if latest is None else _window_start(latest, self.days)
            rows = _compact(load_history(self.mode, start))
            self._publish(rows, start)
            logger.info("histórico %s em memória: %d voos desde %s", self.mode, len(rows), start)
        except Exception:
            self._fail("erro a carregar o histórico para memória")

    def _publish(self, rows, start):
        prepared = prepare_stored(rows)
        self._rows, self._ready = rows, (start, prepared)

    def _fail(self, message):
        STORAGE_ERRORS.inc()
        logger.exception("%s; o /classify live segue sem histórico", message)
        self._rows, self._ready = None, None


def _compact(rows: pd.DataFrame) -> pd.DataFrame:
    # Linhas do load_history -> só as colunas de _KEEP, textos repetidos como category,
    # fl_date como data (a janela compara-a com "AAAA-MM-DD") e a partida em UTC calculada
    # se ainda não estiver (só nos voos novos: os já guardados trazem-na).
    dep_utc = rows["dep_utc"].to_numpy() if "dep_utc" in rows.columns else stored_dep_utc(rows)
    rows = rows[[c for c in _KEEP if c != "dep_utc"]].copy()
    rows["dep_utc"] = dep_utc
    for col in _CATEGORIES:
        rows[col] = rows[col].astype("category")
    rows["fl_date"] = pd.to_datetime(rows["fl_date"])
    return rows


def _window_start(latest: str, days: int) -> str:
    return (date.fromisoformat(str(latest)[:10]) - timedelta(days=days)).isoformat()
