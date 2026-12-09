# Histórico de um mode (o live) em memória, para o /classify não ler a BD em cada pedido.
#
# - start_loading(): no arranque, numa thread, lê os voos dos últimos `days` dias antes do
#   voo mais recente da BD e prepara-os (features.history.prepare_stored: fusos, grupos,
#   ordenação, somas). Até acabar, o /classify lê a BD como antes.
# - add(): depois de cada /labels, lê só os voos desse pedido, junta-os, tira os que
#   saíram da janela e volta a preparar. Corre em segundo plano, fora do /classify.
# - features(): o /classify calcula só os voos do pedido sobre o histórico já preparado.
#
# O /classify lê o histórico preparado sem lock: nunca é alterado, só substituído inteiro
# (uma atribuição). O lock serve só para dois add() não se misturarem.
#
# Se a BD falhar a carregar ou a acrescentar, a cache desliga-se (covers() -> False) e o
# /classify volta a ler a BD como antes. O add() seguinte tenta carregar tudo outra vez.
import logging
import os
import threading
from datetime import date, timedelta

import pandas as pd

from flight_delay.features.history import features_from_prepared, prepare_stored

from . import storage
from .metrics import STORAGE_ERRORS
from .storage import latest_flight_date, load_history

logger = logging.getLogger("uvicorn.error")

_NO_START = "0000-00-00"   # BD sem voos: a cache cobre qualquer data


class HistoryCache:
    def __init__(self, mode: str, days: int):
        self.mode, self.days = mode, days
        self._lock = threading.Lock()
        self._rows = None    # voos do load_history; None = por carregar (ou desligada)
        self._ready = None   # (início da janela "AAAA-MM-DD", PreparedHistory ou None)
        self._loader = None  # thread do carregamento inicial

    def start_loading(self):
        # Carrega numa thread: a API aceita pedidos logo no arranque e, até acabar,
        # o /classify lê a BD como antes (covers() -> False).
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
        # Um pedido com datas mais antigas do que a janela lê a BD, como antes.
        ready = self._ready
        return ready is not None and mode == self.mode and str(since) >= ready[0]

    def features(self, queries: pd.DataFrame) -> pd.DataFrame:
        return features_from_prepared(queries, self._ready[1])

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
                rows = new if self._rows.empty else pd.concat([self._rows, new], ignore_index=True)
                # /labels repetido para o mesmo pedido: fica o mais recente
                rows = rows.drop_duplicates(["request_id", "position"], keep="last")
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
            rows = load_history(self.mode, start)
            self._publish(rows, start)
            logger.info("histórico %s em memória: %d voos desde %s", self.mode, len(rows), start)
        except Exception:
            self._fail("erro a carregar o histórico para memória")

    def _publish(self, rows, start):
        prepared = prepare_stored(rows)
        self._rows, self._ready = rows, (start, prepared)

    def _fail(self, message):
        STORAGE_ERRORS.inc()
        logger.exception("%s; o /classify volta a ler a BD", message)
        self._rows, self._ready = None, None


def _window_start(latest: str, days: int) -> str:
    return (date.fromisoformat(str(latest)[:10]) - timedelta(days=days)).isoformat()
