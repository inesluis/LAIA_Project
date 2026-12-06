"""Conversão e verificação das classificações devolvidas pela API."""
from typing import get_args

from .features import build_features
from .schemas import Label

CLASSES = get_args(Label)
NUMERIC_TO_LABEL = {"0": "on_time", "1": "moderate_delay", "2": "severe_delay"}


class InvalidPredictions(ValueError):
    pass


def predict_labels(model, raw):
    values = (str(value) for value in model.predict(build_features(raw)))
    labels = [NUMERIC_TO_LABEL.get(value, value) for value in values]
    if len(labels) != len(raw) or any(label not in CLASSES for label in labels):
        raise InvalidPredictions("Saída do modelo inválida.")
    return labels
