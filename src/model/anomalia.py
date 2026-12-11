"""Detecção de anomalias nos endereços Bitcoin (um endereço por janela de 24 horas).

Os detectores aprendem só com os registros **normais** (`white`) e pontuam registros novos.
A pergunta deixa de ser "a que grupo isto pertence?" e passa a ser "isto é raro?".

Todos seguem a convenção do scikit-learn para detectores de anomalia:

- `score_samples`: maior = mais normal;
- `decision_function`: negativo = anomalia;
- `predict`: -1 = anomalia, 1 = normal.

O **score de anomalia** usado nas métricas é `-score_samples` (maior = mais suspeito).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPRegressor

BRANCO = "white"

# ---------------------------------------------------------------------------------------------
# Detectores no padrão do scikit-learn
# ---------------------------------------------------------------------------------------------


def _escala_segura(escala: np.ndarray, reserva: np.ndarray, minima: float) -> np.ndarray:
    """Troca escalas nulas pela reserva e, se ainda nula, pelo piso `minima`."""
    escala = np.where(escala > 0, escala, reserva)
    return np.where(escala > minima, escala, minima)


class ZScoreDetector(BaseEstimator, OutlierMixin):
    """Anomalia se alguma coluna tiver |z| acima do limiar.

    - `robust=False`: z = (x - média) / desvio, limiar 3;
    - `robust=True`: z modificado = (x - mediana) / (1,4826 · MAD), limiar 3,5.

    Colunas sem variação no treino (uma métrica constante entre os endereços `white`) recebem
    a escala `escala_minima`: qualquer valor diferente do visto no treino fica muito longe.
    """

    def __init__(self, robust=False, threshold=None, escala_minima=0.01):
        self.robust = robust
        self.threshold = threshold
        self.escala_minima = escala_minima

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        desvio = X.std(axis=0)
        if self.robust:
            self.center_ = np.median(X, axis=0)
            escala = 1.4826 * np.median(np.abs(X - self.center_), axis=0)
        else:
            self.center_ = X.mean(axis=0)
            escala = desvio
        self.scale_ = _escala_segura(escala, desvio, self.escala_minima)
        limiar = self.threshold if self.threshold is not None else (3.5 if self.robust else 3.0)
        self.offset_ = -limiar
        return self

    def score_samples(self, X):
        z = np.abs((np.asarray(X, dtype=float) - self.center_) / self.scale_)
        return -z.max(axis=1)

    def decision_function(self, X):
        return self.score_samples(X) - self.offset_

    def predict(self, X):
        return np.where(self.decision_function(X) < 0, -1, 1)


class IQRDetector(BaseEstimator, OutlierMixin):
    """Cercas de Tukey por coluna: fora de [Q1 - k·IQR, Q3 + k·IQR] é anomalia.

    O score é o excesso além da cerca, medido em IQRs: `aggregation="max"` usa a coluna mais
    distante; `"sum"` soma o excesso de todas. Anomalia se o excesso for maior que zero.
    """

    def __init__(self, k=1.5, aggregation="max", escala_minima=0.01):
        self.k = k
        self.aggregation = aggregation
        self.escala_minima = escala_minima

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        self.scale_ = _escala_segura(q3 - q1, X.std(axis=0), self.escala_minima)
        self.lower_ = q1 - self.k * (q3 - q1)
        self.upper_ = q3 + self.k * (q3 - q1)
        self.offset_ = 0.0
        return self

    def _excesso(self, X):
        X = np.asarray(X, dtype=float)
        acima = np.maximum(X - self.upper_, 0)
        abaixo = np.maximum(self.lower_ - X, 0)
        return (acima + abaixo) / self.scale_

    def score_samples(self, X):
        excesso = self._excesso(X)
        if self.aggregation == "sum":
            return -excesso.sum(axis=1)
        return -excesso.max(axis=1)

    def decision_function(self, X):
        return self.score_samples(X) - self.offset_ + 1e-12

    def predict(self, X):
        return np.where(self.score_samples(X) < 0, -1, 1)


class AutoencoderDetector(BaseEstimator, OutlierMixin):
    """Rede neural treinada para reconstruir a própria entrada passando por um gargalo.

    O score de anomalia é o erro quadrático médio de reconstrução do registro. O limiar é o
    percentil `1 - contamination` desse erro nos registros de treino.
    """

    def __init__(
        self,
        hidden_layer_sizes=(32, 8, 32),
        activation="relu",
        alpha=1e-4,
        max_iter=60,
        contamination=0.01,
        random_state=None,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.alpha = alpha
        self.max_iter = max_iter
        self.contamination = contamination
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.rede_ = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            alpha=self.alpha,
            max_iter=self.max_iter,
            early_stopping=True,
            random_state=self.random_state,
        ).fit(X, X)
        erro = self._erro(X)
        self.offset_ = -np.quantile(erro, 1 - self.contamination)
        return self

    def _erro(self, X):
        X = np.asarray(X, dtype=float)
        return ((self.rede_.predict(X) - X) ** 2).mean(axis=1)

    def score_samples(self, X):
        return -self._erro(X)

    def decision_function(self, X):
        return self.score_samples(X) - self.offset_

    def predict(self, X):
        return np.where(self.decision_function(X) < 0, -1, 1)


# ---------------------------------------------------------------------------------------------
# Validação temporal, treinando só com o normal
# ---------------------------------------------------------------------------------------------


class NormaisProgressivo:
    """Treina com o normal dos anos anteriores e avalia em todos os registros do ano seguinte.

    Na rodada k, o treino são os registros **normais** (`y == 0`) dos anos até k, e a avaliação
    são **todos** os registros (normais e de ransomware) do ano k + 1. Precisa de `y` (o rótulo
    de ransomware) e de `groups` (o ano de cada registro).

    É a validação progressiva (*walk-forward*) dos notebooks 04-1 e 04-2, adaptada à detecção de
    anomalias: o detector nunca vê um ano posterior ao que avalia, e nunca vê um exemplo de
    ransomware no treino. Um "deixe um ano de fora" treinaria com anos futuros, o que não existe
    em produção.
    """

    def _anos(self, groups):
        if groups is None:
            raise ValueError("NormaisProgressivo precisa de groups (o ano de cada registro).")
        return sorted(pd.unique(np.asarray(groups)))

    def split(self, X, y=None, groups=None):
        if y is None:
            raise ValueError("NormaisProgressivo precisa de y (o rótulo de ransomware).")
        y = np.asarray(y)
        grupos = np.asarray(groups)
        anos = self._anos(groups)
        for k in range(1, len(anos)):
            passado = np.isin(grupos, anos[:k])
            yield np.flatnonzero(passado & (y == 0)), np.flatnonzero(grupos == anos[k])

    def get_n_splits(self, X=None, y=None, groups=None):
        return max(0, len(self._anos(groups)) - 1)


def score_anomalia(detector, X) -> np.ndarray:
    """Score de anomalia: maior = mais suspeito (o oposto de `score_samples`)."""
    return -np.asarray(detector.score_samples(X), dtype=float)


def _marcadas(detector, X) -> np.ndarray:
    return (np.asarray(detector.predict(X)) == -1).astype(int)


def metricas_detector() -> dict:
    """Scorers para `GridSearchCV`/`cross_validate`: o rótulo `y` só entra aqui."""
    return {
        "average_precision": lambda est, X, y: average_precision_score(y, score_anomalia(est, X)),
        "roc_auc": lambda est, X, y: roc_auc_score(y, score_anomalia(est, X)),
        "f1": lambda est, X, y: f1_score(y, _marcadas(est, X), zero_division=0),
        "precisao": lambda est, X, y: precision_score(y, _marcadas(est, X), zero_division=0),
        "revocacao": lambda est, X, y: recall_score(y, _marcadas(est, X), zero_division=0),
        "marcadas": lambda est, X, y: _marcadas(est, X).mean(),
    }


# ---------------------------------------------------------------------------------------------
# Dias até o primeiro alarme, por família
# ---------------------------------------------------------------------------------------------


def dias_ate_primeiro_alarme(
    registros: pd.DataFrame, alarme: np.ndarray, coluna_familia: str = "label"
) -> pd.DataFrame:
    """Dias entre a primeira aparição de cada família de ransomware e o primeiro alarme nela.

    - `registros`: uma linha por endereço × janela de 24 h, com `date` e a coluna da família;
    - `alarme`: booleano por registro (score acima do limiar);
    - `coluna_familia`: a coluna com o nome da família (`white` é ignorado).

    Devolve uma linha por família, com:

    - `primeiro_dia` e `ultimo_dia`: o período em que a família aparece nos registros dados;
    - `dias_ativos`: dias distintos com pelo menos um registro da família;
    - `atraso_dias`: dias do `primeiro_dia` até o primeiro dia com alarme — **vazio** quando a
      família nunca disparou;
    - `registros` e `registros_em_alarme`: quantos endereços da família existem e quantos o
      detector marcou.

    É a medida de **quanto tempo uma campanha nova passa despercebida**. Um detector com recall
    razoável mas atraso de muitos dias encontra a campanha depois de ela já ter recebido os
    resgates.
    """
    if "date" not in registros.columns:
        raise KeyError("`registros` precisa da coluna `date`.")
    if coluna_familia not in registros.columns:
        raise KeyError(f"`registros` precisa da coluna {coluna_familia!r}.")

    dados = pd.DataFrame(
        {
            "date": pd.to_datetime(registros["date"]).to_numpy(),
            "familia": registros[coluna_familia].astype(str).to_numpy(),
            "alarme": np.asarray(alarme, dtype=bool),
        }
    )
    dados = dados[dados["familia"].ne(BRANCO)]

    linhas = []
    for familia, grupo in dados.groupby("familia", sort=True):
        primeiro = grupo["date"].min()
        em_alarme = grupo.loc[grupo["alarme"], "date"]
        atraso = (em_alarme.min() - primeiro).days if len(em_alarme) else np.nan
        linhas.append(
            {
                "familia": familia,
                "primeiro_dia": primeiro.date(),
                "ultimo_dia": grupo["date"].max().date(),
                "dias_ativos": grupo["date"].nunique(),
                "atraso_dias": atraso,
                "registros": len(grupo),
                "registros_em_alarme": int(grupo["alarme"].sum()),
            }
        )
    return pd.DataFrame(linhas).set_index("familia")
