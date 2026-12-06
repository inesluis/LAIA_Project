# RASCUNHO para o modelo v8 (train_v8): preparação dos dados na inferência.
#
# Na v8 as contas por linha (horas e minutos, MILESPERMINUTE, cíclicas) vão DENTRO do modelo:
# são o primeiro passo do pipeline (pipeline_steps/row_features.py, enviado para o MLflow com
# code_paths). Por isso aqui já não se calcula nada: só se põem os campos do pedido com os
# nomes do treino e, no fim, com os tipos exatos da assinatura do modelo.
# As features de histórico não são feitas aqui: o app junta-as (compute_history + BD).
# Como antes, nunca se apagam nem reordenam voos: um rótulo por voo, pela mesma ordem.

import pandas as pd

# coluna do modelo -> campo do pedido (MODEL_INPUT_COLUMNS do train_v8, sem as de histórico)
COLUMNS = {
    "QUARTER": "QUARTER",
    "MONTH": "MONTH",
    "DAYOFMONTH": "DAY_OF_MONTH",
    "DAYOFWEEK": "DAY_OF_WEEK",
    "CRSELAPSEDTIME": "CRS_ELAPSED_TIME",
    "DISTANCE": "DISTANCE",
    "DISTANCEGROUP": "DISTANCE_GROUP",
    # hhmm tal e qual: o modelo é que as parte em horas e minutos
    "CRSDEPTIME": "CRS_DEP_TIME",
    "CRSARRTIME": "CRS_ARR_TIME",
    "ORIGINAIRPORTID": "ORIGIN_AIRPORT_ID",
    "DESTAIRPORTID": "DEST_AIRPORT_ID",
    "REPORTING_AIRLINE": "OP_UNIQUE_CARRIER",
    "ORIGINCITYMARKETID": "ORIGIN_CITY_MARKET_ID",
    "DESTCITYMARKETID": "DEST_CITY_MARKET_ID",
    "ORIGINSTATEFIPS": "ORIGIN_STATE_FIPS",
    "DESTSTATEFIPS": "DEST_STATE_FIPS",
}


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    # Só renomear: campos do pedido (nomes do BTS atual) -> nomes das colunas do treino.
    features = pd.DataFrame({column: raw[field] for column, field in COLUMNS.items()}, index=raw.index)
    # companhia em falta -> categoria nunca vista (o TargetEncoder dá-lhe a média global)
    features["REPORTING_AIRLINE"] = features["REPORTING_AIRLINE"].fillna("UNKNOWN").astype(str)
    return features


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
            # CRSELAPSEDTIME = 0 dá MILESPERMINUTE = NaN dentro do modelo (sem dividir por zero).
            # Para aceitar valores em falta de verdade, o train_v8 teria de guardar estas
            # colunas como float antes do infer_signature.
            values = values.fillna(0)
        features[name] = values.astype(dtype.to_numpy())
    return features
