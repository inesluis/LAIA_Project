"""
history.py

Features de histórico (as do add_history_features do preprocessing v2-v8), com as consultas
separadas dos voos já aterrados:
  - consultas (queries): os voos a prever;
  - histórico (landed): os voos com resultado conhecido (ARRDELAY e TARGET).

No treino o mesmo dataset faz os dois papéis: history_features(df, df).
Na serving as consultas são os voos do pedido e o histórico vem da BD:
    compute_history(history_queries(pedido), storage.load_history(mode, since))

Regra (igual ao treino): um voo j conta para o voo i se for do mesmo grupo e tiver aterrado
antes da partida prevista de i (chegada real de j < partida prevista de i, ambas em UTC).

Nunca apaga nem reordena consultas: o resultado tem o índice das consultas. Consultas sem
histórico (grupo sem voos aterrados, chave ou fuso em falta) ficam a NaN.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional

import airportsdata
import numpy as np
import pandas as pd

# (prefixo, chaves de agrupamento, janelas) — igual ao HISTORY_GROUPS do preprocessing
HISTORY_GROUPS: List[tuple[str, List[str], List[int]]] = [
    ('ORIG', ['ORIGINAIRPORTID'], [5, 10, 20, 50]),
    ('AIRLINE', ['REPORTING_AIRLINE'], [5, 10, 20, 50]),
    ('ROUTE', ['ORIGINAIRPORTID', 'DESTAIRPORTID'], [5, 10, 20]),
]

CONTEXT_FEATURES: List[str] = [
    'DEPHOUR_MEANDELAY_ALL',
    'ORIG_PCT_DELAYED_TODAY',
    'ORIG_PCT_DELAYED_YESTERDAY',
]


def history_feature_names() -> List[str]:
    names: List[str] = []
    for prefix, _, windows in HISTORY_GROUPS:
        names += [f'{prefix}_SEVERE_LAST{w}' for w in windows]
        names += [f'{prefix}_MEANDELAY_LAST{w}' for w in windows]
        names += [f'{prefix}_MEANDELAY_DIFF5_{w}' for w in windows if w > 5]
    return names


HISTORY_FEATURES: List[str] = history_feature_names() + CONTEXT_FEATURES

# Colunas usadas (nomes do treino). Consultas: as 6 primeiras. Histórico: todas.
QUERY_COLUMNS = ['FLIGHTDATE', 'ORIGIN', 'ORIGINAIRPORTID', 'DESTAIRPORTID', 'REPORTING_AIRLINE', 'CRSDEPTIME']
LANDED_COLUMNS = QUERY_COLUMNS + ['CRSELAPSEDTIME', 'ARRDELAY', 'TARGET']

# campo do pedido (/classify) -> coluna do treino
_REQUEST_TO_QUERY = {
    'FL_DATE': 'FLIGHTDATE', 'ORIGIN': 'ORIGIN',
    'ORIGIN_AIRPORT_ID': 'ORIGINAIRPORTID', 'DEST_AIRPORT_ID': 'DESTAIRPORTID',
    'OP_UNIQUE_CARRIER': 'REPORTING_AIRLINE', 'CRS_DEP_TIME': 'CRSDEPTIME',
}

# coluna devolvida pelo storage.load_history -> coluna do treino
_STORAGE_TO_LANDED = {
    'fl_date': 'FLIGHTDATE', 'origin': 'ORIGIN',
    'origin_airport_id': 'ORIGINAIRPORTID', 'dest_airport_id': 'DESTAIRPORTID',
    'op_unique_carrier': 'REPORTING_AIRLINE', 'crs_dep_time': 'CRSDEPTIME',
    'crs_elapsed_time': 'CRSELAPSEDTIME', 'arr_delay': 'ARRDELAY', 'target': 'TARGET',
}

_EPOCH = pd.Timestamp('2000-01-01')
_SCALE = 1e8   # chave (grupo, tempo) num só número: os tempos ficam bem abaixo de 1e8 minutos


# ---------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------

def history_queries(request: pd.DataFrame) -> pd.DataFrame:
    """Voos do pedido (campos do /classify) -> consultas com os nomes do treino, mesmo índice."""
    return pd.DataFrame({col: request[field] for field, col in _REQUEST_TO_QUERY.items()},
                        index=request.index)


def compute_history(queries: pd.DataFrame, landed: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Features de histórico das consultas (de history_queries) com os voos devolvidos pelo
    storage.load_history. landed None ou vazio (BD em falha, arranque a frio) -> tudo NaN.
    """
    return features_from_prepared(queries, prepare_stored(landed))


def prepare_stored(landed: Optional[pd.DataFrame]) -> Optional["PreparedHistory"]:
    """
    Voos do storage.load_history -> PreparedHistory (None se não houver voos).
    Se trouxerem a coluna dep_utc (de stored_dep_utc), a conversão de fusos não se repete.
    """
    if landed is None or landed.empty:
        return None
    dep_utc = landed['dep_utc'].to_numpy(dtype='float64') if 'dep_utc' in landed.columns else None
    return prepare_landed(landed.rename(columns=_STORAGE_TO_LANDED), dep_utc=dep_utc)


def stored_dep_utc(landed: pd.DataFrame) -> np.ndarray:
    """
    Partida prevista em UTC (minutos desde 2000-01-01) dos voos do storage.load_history.
    A cache da serving calcula-a uma vez por voo, quando ele entra, e guarda-a em dep_utc:
    é a parte mais cara da preparação (fusos horários).
    """
    if landed.empty:
        return np.empty(0, dtype='float64')
    renamed = landed.rename(columns=_STORAGE_TO_LANDED)
    return _sched_dep_utc(_dates(renamed), renamed['CRSDEPTIME'], renamed['ORIGIN'])


# ---------------------------------------------------------------------
# Cálculo (comum ao treino e à serving)
# ---------------------------------------------------------------------
#
# Em duas fases, para a serving poder guardar a primeira entre pedidos:
#   prepare_landed(landed)                 -> caro: fusos, grupos, ordenação, somas cumulativas
#   features_from_prepared(queries, prep)  -> barato: só os voos a prever
# history_features(queries, landed) faz as duas seguidas (treino e testes).


@dataclass(frozen=True)
class _Rolling:
    """Aterragens de um agrupamento ordenadas por (grupo, chegada), com somas cumulativas."""
    keys: np.ndarray                 # grupo * _SCALE + chegada (UTC), ordenado
    cums: dict[str, np.ndarray]      # valor -> [0, somas cumulativas...] (float64)


@dataclass(frozen=True)
class PreparedHistory:
    """Voos aterrados prontos a consultar. Imutável: a serving troca-o inteiro, nunca o altera."""
    n_landed: int
    groups: dict[str, tuple[List[pd.Index], _Rolling]]   # prefixo -> (códigos das chaves, aterragens)
    hour: _Rolling                                        # DEPHOUR_MEANDELAY_ALL
    orig_day_keys: pd.Index                               # aeroporto * 100000 + dia
    orig_day: _Rolling                                    # ORIG_PCT_DELAYED_TODAY/YESTERDAY


def history_features(queries: pd.DataFrame, landed: pd.DataFrame) -> pd.DataFrame:
    """
    queries: QUERY_COLUMNS; landed: LANDED_COLUMNS (nomes do treino).
    Devolve as HISTORY_FEATURES (float32) com o índice de queries.
    """
    return features_from_prepared(queries, prepare_landed(landed))


def prepare_landed(landed: pd.DataFrame, dep_utc: Optional[np.ndarray] = None) -> Optional[PreparedHistory]:
    """
    Voos aterrados (LANDED_COLUMNS) -> PreparedHistory. Vazio -> None.
    dep_utc: partida prevista em UTC já calculada (mesma ordem de landed); sem ela, calcula-se.
    """
    if landed.empty:
        return None

    l_dates = _dates(landed)
    if dep_utc is None:
        dep_utc = _sched_dep_utc(l_dates, landed['CRSDEPTIME'], landed['ORIGIN'])
    l_dep = dep_utc
    delay = landed['ARRDELAY'].to_numpy(dtype='float32')
    target = pd.to_numeric(landed['TARGET']).to_numpy(dtype='float64')
    # chegada real = partida prevista + tempo de voo previsto + atraso à chegada
    l_arr = l_dep + landed['CRSELAPSEDTIME'].to_numpy(dtype='float32') + delay
    # um voo nunca "aterra" antes da própria partida; NaN (sem atraso ou fuso) fica fora
    l_arr = np.maximum(l_arr, l_dep)

    values = {'severe': (target == 2).astype('float32'), 'delay': delay}
    groups = {}
    for prefix, group_cols, _ in HISTORY_GROUPS:
        keys = _keys(landed, group_cols)
        codes = [pd.Index(pd.unique(keys[c].dropna())) for c in group_cols]
        groups[prefix] = (codes, _build_rolling(values, _lookup(codes, keys, group_cols), l_arr))

    l_hour = _hhmm(landed['CRSDEPTIME']) // 100
    hour = _build_rolling({'delay': delay}, l_hour, l_arr)

    l_key = _numeric(landed['ORIGINAIRPORTID']) * 100_000 + _days(l_dates)
    day_keys = pd.Index(pd.unique(l_key[~np.isnan(l_key)]))
    delayed = (target >= 1).astype('float32')
    orig_day = _build_rolling({'delayed': delayed}, _index_of(day_keys, l_key), l_arr)

    return PreparedHistory(len(landed), groups, hour, day_keys, orig_day)


def features_from_prepared(queries: pd.DataFrame, prepared: Optional[PreparedHistory]) -> pd.DataFrame:
    """Features das consultas (QUERY_COLUMNS) com um PreparedHistory. None -> tudo NaN."""
    if prepared is None:
        return _all_nan(queries.index)

    q_dates = _dates(queries)
    q_dep = _sched_dep_utc(q_dates, queries['CRSDEPTIME'], queries['ORIGIN'])

    cols: dict[str, np.ndarray] = {}
    for prefix, group_cols, windows in HISTORY_GROUPS:
        codes, rolling = prepared.groups[prefix]
        q_gid = _lookup(codes, _keys(queries, group_cols), group_cols)
        rolled = _query_rolling(rolling, q_gid, q_dep, windows)
        means = {}
        for w in windows:
            sev_sum, cnt = rolled['severe'][w]
            d_sum, _ = rolled['delay'][w]
            cols[f'{prefix}_SEVERE_LAST{w}'] = np.where(cnt > 0, sev_sum, np.nan)
            means[w] = _safe_ratio(d_sum, cnt)
            cols[f'{prefix}_MEANDELAY_LAST{w}'] = means[w]
        for w in windows:
            if w > 5:
                cols[f'{prefix}_MEANDELAY_DIFF5_{w}'] = (means[5].astype(np.float32)
                                                       - means[w].astype(np.float32))

    # Atraso médio de todos os voos aterrados com a mesma hora de partida prevista (expanding)
    q_hour = _hhmm(queries['CRSDEPTIME']) // 100
    rolled = _query_rolling(prepared.hour, q_hour, q_dep, [None])
    cols['DEPHOUR_MEANDELAY_ALL'] = _safe_ratio(*rolled['delay'][None])

    # % de voos com atraso (TARGET >= 1) aterrados, do mesmo aeroporto, no dia do voo / no anterior
    q_key = _numeric(queries['ORIGINAIRPORTID']) * 100_000 + _days(q_dates)
    for suffix, key in [('TODAY', q_key), ('YESTERDAY', q_key - 1)]:
        q_id = _index_of(prepared.orig_day_keys, key)
        rolled = _query_rolling(prepared.orig_day, q_id, q_dep, [None])
        cols[f'ORIG_PCT_DELAYED_{suffix}'] = 100 * _safe_ratio(*rolled['delayed'][None])

    return pd.DataFrame({name: cols[name].astype(np.float32) for name in HISTORY_FEATURES},
                        index=queries.index)


def _build_rolling(values: dict[str, np.ndarray], l_gid: np.ndarray, l_arr: np.ndarray) -> _Rolling:
    """
    Aterragens ordenadas por (grupo, chegada) e somas cumulativas de cada valor.
    Voos sem grupo ou sem chegada conhecida ficam fora. As somas são em float64 (no
    preprocessing v2-v8 eram float32, o que perde precisão com milhões de voos).
    """
    keep = ~np.isnan(l_arr) & ~np.isnan(l_gid)
    l_gid, l_arr = l_gid[keep], l_arr[keep]
    order = np.lexsort((l_arr, l_gid))
    cums = {name: np.concatenate([[0.0], np.cumsum(vals[keep][order], dtype='float64')])
            for name, vals in values.items()}
    return _Rolling(l_gid[order] * _SCALE + l_arr[order], cums)


def _query_rolling(
    rolling: _Rolling, q_gid: np.ndarray, q_dep: np.ndarray, windows: List[Optional[int]],
) -> dict[str, dict[Optional[int], tuple[np.ndarray, np.ndarray]]]:
    """
    Para cada consulta e janela w: (soma, nº de voos) dos últimos w voos aterrados do grupo
    q_gid com chegada estritamente antes de q_dep. w = None -> todos (expanding).
    Mesmo algoritmo do preprocessing: um searchsorted por consulta nas aterragens ordenadas.
    """
    valid = ~np.isnan(q_gid) & ~np.isnan(q_dep)
    q_gid0 = np.where(valid, q_gid, 0.0)
    group_start = np.searchsorted(rolling.keys, q_gid0 * _SCALE, side='left')
    n_landed = np.searchsorted(rolling.keys, q_gid0 * _SCALE + np.where(valid, q_dep, 0.0), side='left')
    # consulta sem grupo (ou grupo sem aterragens) ou sem hora de partida -> nenhum voo
    n_landed = np.where(valid, n_landed, group_start)

    result: dict[str, dict[Optional[int], tuple[np.ndarray, np.ndarray]]] = {}
    for name, cum in rolling.cums.items():
        result[name] = {}
        for w in windows:
            lo = group_start if w is None else np.maximum(n_landed - w, group_start)
            result[name][w] = (cum[n_landed] - cum[lo], (n_landed - lo).astype('float64'))
    return result


def _lookup(codes: List[pd.Index], keys: pd.DataFrame, cols: List[str]) -> np.ndarray:
    """
    Id de grupo de cada linha: combina a posição de cada chave nos códigos do histórico.
    Chave em falta ou que não existe no histórico -> NaN (grupo sem aterragens).
    """
    ids = np.zeros(len(keys))
    for idx, c in zip(codes, cols):
        ids = ids * (len(idx) + 1) + _index_of(idx, keys[c].to_numpy())
    return ids


def _index_of(idx: pd.Index, values: np.ndarray) -> np.ndarray:
    pos = idx.get_indexer(values).astype('float64')
    pos[pos < 0] = np.nan
    return pos


def _keys(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    # Tipos iguais dos dois lados: no treino as chaves são category, na serving vêm do pedido
    # ou da BD (int, float com NaN, texto). IDs -> float; companhia -> texto.
    out = {}
    for c in cols:
        if c == 'REPORTING_AIRLINE':
            s = pd.Series(df[c].to_numpy(dtype=object))
            missing = s.isna().to_numpy()
            s = s.astype(str)
            s[missing] = None
            out[c] = s
        else:
            out[c] = _numeric(df[c])
    return pd.DataFrame(out)


def _numeric(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(pd.Series(s.to_numpy(dtype=object)), errors='coerce').to_numpy(dtype='float64')


def _hhmm(s: pd.Series) -> np.ndarray:
    return _numeric(s)


def _dates(df: pd.DataFrame) -> pd.Series:
    """Data local da partida de cada voo (FLIGHTDATE ou YEAR/MONTH/DAYOFMONTH)."""
    if 'FLIGHTDATE' in df.columns:
        return pd.Series(pd.to_datetime(df['FLIGHTDATE'].to_numpy(), errors='coerce'))
    return pd.Series(pd.to_datetime(pd.DataFrame(
        {'year': df['YEAR'].to_numpy(), 'month': df['MONTH'].to_numpy(), 'day': df['DAYOFMONTH'].to_numpy()}),
        errors='coerce'))


def _days(dates: pd.Series) -> np.ndarray:
    return ((dates - _EPOCH).dt.days).to_numpy(dtype='float64')


@lru_cache(maxsize=1)
def _airports() -> dict:
    return airportsdata.load('IATA')


def _sched_dep_utc(dates: pd.Series, hhmm: pd.Series, origin: pd.Series) -> np.ndarray:
    """
    Partida prevista em minutos UTC desde 2000-01-01, com o fuso do aeroporto de origem
    (código IATA). Igual ao _flight_times_utc do preprocessing. Data, hora ou fuso em falta -> NaN.
    """
    hhmm = _hhmm(hhmm)
    # 2400 = meia-noite do dia seguinte, tratado naturalmente pelo timedelta
    dep_local = (dates + pd.to_timedelta(hhmm // 100, unit='h') + pd.to_timedelta(hhmm % 100, unit='m'))
    airports = _airports()
    tz = pd.Series(origin.to_numpy(dtype=object)).map(
        lambda code: airports.get(code, {}).get('tz') if isinstance(code, str) else None)

    epoch = pd.Timestamp('2000-01-01', tz='UTC')
    out = np.full(len(dates), np.nan)
    for zone, idx in tz.groupby(tz).groups.items():
        local = dep_local.loc[idx]
        # hora repetida na mudança para inverno: assume-se hora de inverno (erro máx. 1h, 1h/ano)
        utc = local.dt.tz_localize(zone, ambiguous=np.zeros(len(local), dtype=bool),
                                   nonexistent='shift_forward')
        out[idx.to_numpy()] = ((utc - epoch) / pd.Timedelta(minutes=1)).to_numpy(dtype='float64')
    return out


def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, com NaN quando den == 0 (ainda não há voos aterrados)."""
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def _all_nan(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(np.float32(np.nan), index=index, columns=HISTORY_FEATURES)
