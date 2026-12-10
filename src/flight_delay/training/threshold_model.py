"""
Classificador com limiar de confiança na classe 0 (on_time), usado a partir da v8.

Envolve o XGBClassifier: prevê on_time (0) só se P(0) >= limiar; caso contrário, a classe de
atraso (1 ou 2) mais provável. O predict_proba devolve as probabilidades do XGBoost sem
alterações. O pipeline registado no MLflow já prevê com o limiar, por isso a API não muda.

O ficheiro é enviado com o modelo (code_paths do log_model) e importado como módulo de topo
(threshold_model). Assim o pickle carrega em qualquer sítio (treino, API, staging), seja qual
for a estrutura de pastas.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

CLASSES = [0, 1, 2]


def predict_with_threshold(proba: np.ndarray, threshold: float) -> np.ndarray:
    """on_time (0) só se P(0) >= limiar; senão a classe de atraso (1 ou 2) mais provável."""
    return np.where(proba[:, 0] >= threshold, 0, 1 + proba[:, 1:].argmax(axis=1))


class OnTimeThresholdClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator, threshold: float = 0.5):
        self.estimator = estimator
        self.threshold = threshold

    def fit(self, X, y, sample_weight=None):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.estimator_.classes_
        if list(self.classes_) != CLASSES:
            raise ValueError(f"Classes inesperadas no modelo: {list(self.classes_)}")
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return predict_with_threshold(self.predict_proba(X), self.threshold)
