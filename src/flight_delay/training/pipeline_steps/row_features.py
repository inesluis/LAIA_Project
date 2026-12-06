"""
row_features.py

Features calculadas só a partir da própria linha (não dependem de outros voos nem do target):
horas e minutos previstos, milhas por minuto e encodings cíclicos.

Este módulo vai DENTRO do modelo no MLflow (code_paths no train_v8). O pipeline guardado
chama add_row_features, mas o pickle só guarda a referência
'pipeline_steps.row_features.add_row_features', não o código. Ao carregar o modelo, o MLflow
põe a cópia desta pasta que vai no artefacto no sys.path, e o import funciona na serving.

Regras para este ficheiro:
  - só importa bibliotecas que existem na imagem da API (numpy, pandas, scikit-learn);
  - não importa outros módulos do projeto (não iriam no artefacto);
  - não muda nem apaga linhas (a resposta da API tem de ter um rótulo por voo, pela mesma ordem);
  - mudar uma função aqui só afeta os modelos treinados depois: cada modelo leva a sua cópia.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

# Colunas que add_row_features precisa de receber
ROW_INPUT_COLUMNS = ['MONTH', 'DAYOFWEEK', 'DISTANCE', 'CRSELAPSEDTIME', 'CRSDEPTIME', 'CRSARRTIME']

# Colunas que add_row_features cria
ROW_FEATURES = [
    'CRSDEPHOUR', 'CRSDEPMINUTE', 'CRSARRHOUR', 'CRSARRMINUTE',
    'MILESPERMINUTE',
    'MONTH_SIN', 'MONTH_COS',
    'DAYOFWEEK_SIN', 'DAYOFWEEK_COS',
    'CRSDEPTIME_SIN', 'CRSDEPTIME_COS',
]


def add_row_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Mesmas contas que o data_engineering da v7 fazia em pandas:
      - hhmm -> horas e minutos (856 -> 8 e 56) da partida e da chegada previstas;
      - MILESPERMINUTE = DISTANCE / CRSELAPSEDTIME;
      - seno/cosseno do mês, do dia da semana e da hora de partida prevista.
    Diferença: tempo de voo em falta, zero ou negativo dá NaN (valor em falta para o XGBoost)
    em vez de dividir por zero. No treino nunca acontece (o clean_flight_data remove esses
    voos), por isso os resultados do treino ficam iguais aos da v7.
    """
    new = {}
    for prefix, column in (('CRSDEP', 'CRSDEPTIME'), ('CRSARR', 'CRSARRTIME')):
        hhmm = X[column]
        new[f'{prefix}HOUR'] = hhmm // 100
        new[f'{prefix}MINUTE'] = hhmm % 100

    elapsed = X['CRSELAPSEDTIME']
    new['MILESPERMINUTE'] = X['DISTANCE'] / elapsed.where(elapsed > 0)

    cycles = {
        'MONTH': (X['MONTH'].astype('float32') - 1, 12),                                # 1..12 -> 0..11
        'DAYOFWEEK': (X['DAYOFWEEK'].astype('float32') - 1, 7),                         # 1..7  -> 0..6
        'CRSDEPTIME': (new['CRSDEPHOUR'] + new['CRSDEPMINUTE'] / 60, 24),               # hora do dia
    }
    for name, (value, period) in cycles.items():
        angle = 2 * np.pi * value / period
        new[f'{name}_SIN'] = np.sin(angle)
        new[f'{name}_COS'] = np.cos(angle)

    # assign devolve um df novo com as colunas acrescentadas; o df recebido não é alterado.
    # CRSDEPTIME/CRSARRTIME ficam: o ColumnTransformer seguinte ignora-as (remainder='drop').
    return X.assign(**new)


def row_features_step() -> FunctionTransformer:
    """Passo do pipeline sklearn que aplica add_row_features (não aprende nada no fit)."""
    return FunctionTransformer(add_row_features)
