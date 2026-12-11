"""Peças da tarefa de predição (quantos endereços de ransomware virão amanhã).

- `Ingenuo`: o baseline de **persistência**, que repete a contagem de hoje, com a interface
  de um regressor do scikit-learn, para entrar na mesma comparação dos modelos;
- `ganho_sobre_ingenuo`: quanto o modelo reduz o MAE do ingênuo, como `scorer`;
- `resumo_erros`: MAE, RMSE e R² de uma previsão, com o ganho sobre uma referência.

Numa série com autocorrelação alta — a de endereços de ransomware por dia tem 0,93 em um dia
— a persistência não é um espantalho: ela explica boa parte da variação, e um modelo que não
a bate não aprendeu nada além de "amanhã parece com hoje".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

COLUNA_PERSISTENCIA = "ransomware"


class Ingenuo(RegressorMixin, BaseEstimator):
    """Prevê para amanhã o mesmo valor da coluna `coluna` (o dia de hoje)."""

    def __init__(self, coluna: str = COLUNA_PERSISTENCIA):
        self.coluna = coluna

    def fit(self, X, y=None):
        if self.coluna not in X:
            raise KeyError(f"A coluna {self.coluna!r} não está em X.")
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.asarray(X[self.coluna], dtype=float)


def ganho_sobre_ingenuo(estimador, X, y, coluna: str = COLUNA_PERSISTENCIA) -> float:
    """1 − MAE do modelo / MAE do ingênuo: 0 empata com o ingênuo; maior é melhor."""
    mae_modelo = mean_absolute_error(y, estimador.predict(X))
    mae_ingenuo = mean_absolute_error(y, np.asarray(X[coluna], dtype=float))
    if mae_ingenuo == 0:
        return 0.0
    return 1 - mae_modelo / mae_ingenuo


def resumo_erros(real, previsto, referencia=None) -> pd.Series:
    """MAE, RMSE e R²; com `referencia` (ex.: o ingênuo), também o ganho de MAE e de RMSE."""
    real = np.asarray(real, dtype=float)
    previsto = np.asarray(previsto, dtype=float)
    resumo = {
        "MAE": mean_absolute_error(real, previsto),
        "RMSE": float(np.sqrt(mean_squared_error(real, previsto))),
        "R²": r2_score(real, previsto),
    }
    if referencia is not None:
        referencia = np.asarray(referencia, dtype=float)
        mae_ref = mean_absolute_error(real, referencia)
        rmse_ref = float(np.sqrt(mean_squared_error(real, referencia)))
        resumo["ganho de MAE"] = 1 - resumo["MAE"] / mae_ref if mae_ref else 0.0
        resumo["ganho de RMSE"] = 1 - resumo["RMSE"] / rmse_ref if rmse_ref else 0.0
    return pd.Series(resumo)
