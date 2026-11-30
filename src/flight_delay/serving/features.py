# Preparação dos dados na inferência: campos do pedido -> colunas que o modelo xgboost_v1 espera.
# As contas seguem o pré-processamento do treino. Aqui nunca se apagam nem reordenam voos:
# a resposta tem de ter um rótulo por voo, pela mesma ordem.

import pandas as pd

# coluna do modelo -> campo do pedido (todas inteiras)
INT_COLUMNS = {
    "YEAR": "YEAR",
    "QUARTER": "QUARTER",
    "MONTH": "MONTH",
    "DAYOFMONTH": "DAY_OF_MONTH",
    "DAYOFWEEK": "DAY_OF_WEEK",
    "ORIGINAIRPORTID": "ORIGIN_AIRPORT_ID",
    "ORIGINCITYMARKETID": "ORIGIN_CITY_MARKET_ID",
    "ORIGINSTATEFIPS": "ORIGIN_STATE_FIPS",
    "DESTAIRPORTID": "DEST_AIRPORT_ID",
    "DESTCITYMARKETID": "DEST_CITY_MARKET_ID",
    "DESTSTATEFIPS": "DEST_STATE_FIPS",
    "CRSELAPSEDTIME": "CRS_ELAPSED_TIME",
    "DISTANCE": "DISTANCE",
    "DISTANCEGROUP": "DISTANCE_GROUP",
}


def _to_int(values: pd.Series) -> pd.Series:
    # shortcut: valor em falta passa a 0 (o modelo não aceita null); rever com quem treina.
    return pd.to_numeric(values).fillna(0).astype("int64")


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=raw.index)

    for column, field in INT_COLUMNS.items():
        features[column] = _to_int(raw[field])

    features["REPORTING_AIRLINE"] = raw["OP_UNIQUE_CARRIER"].fillna("UNKNOWN").astype(str)

    # hhmm -> horas e minutos (856 -> 8 e 56)
    for prefix, field in (("CRSDEP", "CRS_DEP_TIME"), ("CRSARR", "CRS_ARR_TIME")):
        hhmm = _to_int(raw[field])
        features[f"{prefix}HOUR"] = hhmm // 100
        features[f"{prefix}MINUTE"] = hhmm % 100

    # tempo de voo em falta, zero ou negativo -> 0 (evita dividir por zero)
    elapsed = features["CRSELAPSEDTIME"]
    features["MILESPERMINUTE"] = (
        (features["DISTANCE"] / elapsed.where(elapsed > 0)).fillna(0.0).astype("float64")
    )
    return features
