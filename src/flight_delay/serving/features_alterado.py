# RASCUNHO (usado pelo app_alterado.py): preparação dos dados na inferência para QUALQUER
# versão registada do modelo (xgboost_v1 ... xgboost_v7).
#
# Os modelos v1-v7 recebem as features por linha já calculadas (horas, MILESPERMINUTE,
# cíclicas, interações da v6). Cada versão pede um conjunto diferente de colunas (a sua
# assinatura no MLflow), por isso aqui calculam-se TODAS as colunas por linha que alguma
# versão possa pedir; o app junta o histórico e select_for_model fica só com as colunas da
# assinatura do modelo carregado (o MLflow também ignoraria as colunas a mais).
#
# As contas seguem o data_engineering do treino (preprocessing_v1 ... v7). O teste
# tests/unit/test_serving_features.py compara-as com o prepare_data de cada versão: mudar
# uma fórmula no treino sem a mudar aqui faz esse teste falhar.
# Nunca se apagam nem reordenam voos: um rótulo por voo, pela mesma ordem.

import numpy as np
import pandas as pd

# coluna do modelo -> campo do pedido (números)
NUMERIC_COLUMNS = {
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

# Interações da v6 (INTERACTIONS do preprocessing_v6): nome -> (coluna A, coluna B)
INTERACTIONS = {
    "ROUTE": ("ORIGINAIRPORTID", "DESTAIRPORTID"),
    "AIRLINE_ORIG": ("REPORTING_AIRLINE", "ORIGINAIRPORTID"),
    "AIRLINE_DEST": ("REPORTING_AIRLINE", "DESTAIRPORTID"),
    "AIRLINE_DEPHOUR": ("REPORTING_AIRLINE", "CRSDEPHOUR"),
    "ORIG_MONTH": ("ORIGINAIRPORTID", "MONTH"),
    "ORIG_DEPHOUR": ("ORIGINAIRPORTID", "CRSDEPHOUR"),
    "DEST_ARRHOUR": ("DESTAIRPORTID", "CRSARRHOUR"),
}


def _numeric(values: pd.Series) -> pd.Series:
    # valor em falta fica NaN aqui; o to_model_types decide o que fazer conforme a assinatura
    return pd.to_numeric(values, errors="coerce").astype("float64")


def _airline_code(airline: pd.Series) -> pd.Series:
    # Mesmo código do _stable_codes da v6: inteiro dos bytes do texto ('AA' -> 16705).
    # Companhia em falta ou com mais de 4 caracteres -> NaN (a chave a * 100 000 + b
    # deixaria de caber num int64). No treino as companhias têm 2 caracteres.
    def code(value):
        if value is None or pd.isna(value) or len(str(value)) > 4:
            return np.nan
        return float(int.from_bytes(str(value).encode(), "big"))
    return airline.map(code).astype("float64")


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Campos do pedido (nomes do BTS atual) -> todas as colunas por linha das v1-v7."""
    f = pd.DataFrame({col: _numeric(raw[field]) for col, field in NUMERIC_COLUMNS.items()},
                     index=raw.index)
    # companhia em falta -> categoria nunca vista (os encoders dão-lhe o valor por omissão)
    f["REPORTING_AIRLINE"] = raw["OP_UNIQUE_CARRIER"].fillna("UNKNOWN").astype(str)
    f["ORIGIN"] = raw["ORIGIN"]      # código IATA: está na assinatura das v2-v7 (não é usado pelo modelo)

    # hhmm -> horas e minutos (856 -> 8 e 56)
    for prefix, field in (("CRSDEP", "CRS_DEP_TIME"), ("CRSARR", "CRS_ARR_TIME")):
        hhmm = _numeric(raw[field])
        f[f"{prefix}HOUR"] = hhmm // 100
        f[f"{prefix}MINUTE"] = hhmm % 100

    # No treino DISTANCE e CRSELAPSEDTIME já são int64 (type_transformation) antes da divisão.
    # Tempo de voo em falta, zero ou negativo -> NaN (o treino remove esses voos no
    # clean_flight_data; o XGBoost trata o NaN como valor em falta).
    distance, elapsed = np.trunc(f["DISTANCE"]), np.trunc(f["CRSELAPSEDTIME"])
    f["MILESPERMINUTE"] = distance / elapsed.where(elapsed > 0)

    # Cíclicas (add_cyclic_features, v2-v7): mês e dia da semana em float32, como no treino
    cycles = {
        "MONTH": (f["MONTH"].astype("float32") - 1, 12),
        "DAYOFWEEK": (f["DAYOFWEEK"].astype("float32") - 1, 7),
        "CRSDEPTIME": (f["CRSDEPHOUR"] + f["CRSDEPMINUTE"] / 60, 24),
    }
    for name, (value, period) in cycles.items():
        angle = 2 * np.pi * value / period
        f[f"{name}_SIN"] = np.sin(angle)
        f[f"{name}_COS"] = np.cos(angle)

    # Interações (add_interaction_features, v6): chave = a * 100 000 + b
    codes = {"REPORTING_AIRLINE": _airline_code(raw["OP_UNIQUE_CARRIER"])}
    for name, (col_a, col_b) in INTERACTIONS.items():
        a = codes.get(col_a, f[col_a])
        f[name] = a * 100_000 + f[col_b]
    return f


def select_for_model(features: pd.DataFrame, schema) -> pd.DataFrame:
    # Só as colunas da assinatura do modelo, pela ordem dela. Uma coluna em falta dá um erro
    # com o nome (ex.: um modelo registado com colunas que este ficheiro não calcula).
    # schema None (modelo dummy) -> devolve tudo.
    if schema is None:
        return features
    names = schema.input_names()
    missing = [name for name in names if name not in features.columns]
    if missing:
        raise ValueError(f"o modelo pede colunas que a API não calcula: {missing}")
    return features[names]


def to_model_types(features: pd.DataFrame, schema) -> pd.DataFrame:
    # Converte cada coluna para o tipo exato da assinatura do modelo no MLflow.
    #
    # Porquê: o MLflow valida o input contra a assinatura antes do predict e só aceita o tipo
    # exato ou conversões sem perda. Recusa, por exemplo, int64 numa coluna int32 ou float64
    # numa coluna float32. Os tipos da assinatura vêm do dataset de treino (ex.: QUARTER pode
    # ser int32 e DISTANCE int64), por isso lêem-se do próprio modelo em vez de os fixar aqui:
    # se o modelo mudar, a conversão acompanha.
    #
    # schema: model.metadata.get_input_schema() (None no modelo dummy -> não converte).
    if schema is None:
        return features
    features = features.copy()
    for name, dtype in schema.input_types_dict().items():
        if name not in features:
            continue  # coluna em falta: se for obrigatória, o MLflow dá um erro claro
        if dtype.name == "string":
            continue  # já é texto (None é aceite)
        values = pd.to_numeric(features[name])
        if dtype.name in ("integer", "long"):
            # shortcut: as colunas inteiras são obrigatórias e não aceitam NaN -> 0 (como na v1).
            # Para aceitar valores em falta de verdade, o treino teria de guardar estas
            # colunas como float antes do infer_signature.
            values = values.fillna(0)
        features[name] = values.astype(dtype.to_numpy())
    return features
