"""Leitura da base preparada e divisão no tempo, comuns às tarefas de modelagem.

A base preparada (`bitcoinheist_preparado.parquet`, gerada pelo notebook 03) tem, nesta
ordem: as chaves do registro, a coluna `conjunto`, a marca `endereco_no_treino`, os atributos
já escalonados e os alvos. Os atributos são, por construção, as colunas entre
`endereco_no_treino` e `familia`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone, is_classifier
from sklearn.utils import get_tags
from sklearn.utils.metaestimators import available_if

ARQUIVO_BASE = "bitcoinheist_preparado.parquet"
ARQUIVO_SPLIT = "split_temporal.json"
COLUNA_CONJUNTO = "conjunto"
ULTIMA_ANTES_DOS_ATRIBUTOS = "endereco_no_treino"
PRIMEIRO_ROTULO = "familia"
ROTULOS = ["familia", "familia_grupo", "ransomware"]
CONJUNTOS = ["treino", "teste", "monitoramento"]


def colunas_atributos(base: pd.DataFrame) -> list[str]:
    """Colunas de atributos: as que ficam entre `endereco_no_treino` e `familia`."""
    colunas = list(base.columns)
    inicio = colunas.index(ULTIMA_ANTES_DOS_ATRIBUTOS) + 1
    fim = colunas.index(PRIMEIRO_ROTULO)
    if fim <= inicio:
        raise ValueError("A base não tem atributos entre `endereco_no_treino` e `familia`.")
    return colunas[inicio:fim]


def ler_split(pasta: str | Path = "../data/processed") -> dict:
    """Anos de treino, teste e monitoramento gravados pelo notebook 03."""
    return json.loads((Path(pasta) / ARQUIVO_SPLIT).read_text(encoding="utf-8"))


def carregar_base_preparada(
    pasta: str | Path = "../data/processed",
    conjuntos: list[str] | None = None,
    com_endereco: bool = False,
) -> pd.DataFrame:
    """Lê a base preparada e confere a coluna `conjunto` contra `split_temporal.json`.

    - `conjuntos`: só as linhas desses conjuntos (por padrão, todas);
    - `com_endereco`: inclui a coluna `address`. Fica de fora por padrão: não é atributo e,
      como texto, ocupa quase metade da memória da base.
    """
    pasta = Path(pasta)
    arquivo = pasta / ARQUIVO_BASE
    colunas = pq.read_schema(arquivo).names
    if not com_endereco:
        colunas = [c for c in colunas if c != "address"]
    filtro = [(COLUNA_CONJUNTO, "in", list(conjuntos))] if conjuntos else None
    base = pd.read_parquet(arquivo, columns=colunas, filters=filtro)
    base[COLUNA_CONJUNTO] = base[COLUNA_CONJUNTO].astype(str)

    split = ler_split(pasta)
    for conjunto in CONJUNTOS:
        das_linhas = base[COLUNA_CONJUNTO].eq(conjunto)
        if not base.loc[das_linhas, "year"].isin(split[conjunto]).all():
            raise ValueError(f"A coluna `conjunto` não bate com {ARQUIVO_SPLIT} ({conjunto}).")
    return base.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Divisão para a validação: a mesma regra de ajuste e validação, com grupos diferentes
# ---------------------------------------------------------------------------


def divisoes_validacao(
    grupos,
    validar_em,
    no_ajuste=None,
    na_validacao=None,
    so_passado: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rodadas de validação, no formato que o `cv` do scikit-learn aceita.

    Para cada grupo `g` de `validar_em`, a rodada ajusta nas linhas de outros grupos e valida
    nas linhas do grupo `g`:

    - `so_passado=True` (janela crescente no tempo): ajusta só nos grupos **menores** que `g`,
      como anos anteriores; o modelo nunca vê o futuro;
    - `so_passado=False`: ajusta em todos os outros grupos (k-fold comum);
    - `no_ajuste` e `na_validacao`: máscaras de linhas que podem entrar no ajuste e na
      validação. Servem para ajustar numa amostra (por exemplo, com menos `white`) e validar
      noutra, com a proporção real das classes.

    Devolve uma lista de pares (posições de ajuste, posições de validação).
    """
    grupos = np.asarray(grupos)
    n = len(grupos)
    no_ajuste = np.ones(n, bool) if no_ajuste is None else np.asarray(no_ajuste, bool)
    na_validacao = np.ones(n, bool) if na_validacao is None else np.asarray(na_validacao, bool)
    rodadas = []
    for g in validar_em:
        outros = grupos < g if so_passado else grupos != g
        ajuste = np.flatnonzero(no_ajuste & outros)
        validacao = np.flatnonzero(na_validacao & (grupos == g))
        if len(ajuste) == 0 or len(validacao) == 0:
            raise ValueError(f"A rodada do grupo {g} ficou sem linhas de ajuste ou de validação.")
        rodadas.append((ajuste, validacao))
    return rodadas


# ---------------------------------------------------------------------------
# Modo rápido: uma rodada curta só para validar a estrutura dos notebooks
# ---------------------------------------------------------------------------


def grade_rapida(grade):
    """Reduz uma grade de hiperparâmetros à primeira combinação (dicionário ou lista deles)."""
    if grade is None:
        return None
    if isinstance(grade, list):
        return [grade_rapida(grade[0])] if grade else grade
    return {parametro: list(valores)[:1] for parametro, valores in grade.items()}


def n_combinacoes(grade) -> int:
    """Quantas combinações uma grade (dicionário ou lista de dicionários) testa."""
    if not grade:
        return 0
    if isinstance(grade, list):
        return sum(n_combinacoes(g) for g in grade)
    return math.prod(len(list(v)) for v in grade.values())


def amostra_rapida(df: pd.DataFrame, por, frac: float, random_state=None) -> pd.DataFrame:
    """Sorteia `frac` das linhas de cada grupo de `por`, com pelo menos uma linha por grupo.

    Mantém todos os grupos (anos, classes raras) e a ordem original das linhas.
    """
    if not 0 < frac <= 1:
        raise ValueError("frac precisa estar em (0, 1].")
    partes = [
        g.sample(max(1, math.ceil(len(g) * frac)), random_state=random_state)
        for _, g in df.groupby(por, observed=True, sort=False)
    ]
    return df.loc[pd.concat(partes).index.sort_values()]


# ---------------------------------------------------------------------------
# Treino em amostra: para modelos cujo custo cresce com n² ou n³
# ---------------------------------------------------------------------------


def _tem(metodo):
    return lambda self: hasattr(self.estimador, metodo)


class TreinoEmAmostra(MetaEstimatorMixin, BaseEstimator):
    """Treina o `estimador` em no máximo `n_max` linhas sorteadas do treino.

    Serve para modelos que não cabem no tempo com dezenas de milhares de linhas (SVM com
    kernel, processo gaussiano, regressão quantílica). Para classificadores, o sorteio é
    estratificado com teto por classe: as classes raras entram inteiras. A previsão usa o
    modelo treinado na amostra, para qualquer número de linhas.
    """

    def __init__(self, estimador, n_max=5000, random_state=None):
        self.estimador = estimador
        self.n_max = n_max
        self.random_state = random_state

    def _indices(self, n, y):
        rng = np.random.RandomState(self.random_state)
        if n <= self.n_max:
            return np.arange(n)
        if y is not None and is_classifier(self.estimador):
            y = np.asarray(y)
            classes = np.unique(y)
            teto = math.ceil(self.n_max / len(classes))
            partes = []
            for c in classes:
                da_classe = np.flatnonzero(y == c)
                tamanho = min(len(da_classe), teto)
                partes.append(rng.choice(da_classe, tamanho, replace=False))
            return np.sort(np.concatenate(partes))
        return np.sort(rng.choice(n, self.n_max, replace=False))

    def fit(self, X, y=None):
        idx = self._indices(len(X), y)
        X_amostra = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]
        if y is None:
            self.estimador_ = clone(self.estimador).fit(X_amostra)
        else:
            y_amostra = y.iloc[idx] if hasattr(y, "iloc") else np.asarray(y)[idx]
            self.estimador_ = clone(self.estimador).fit(X_amostra, y_amostra)
        self.n_treino_ = len(idx)
        if hasattr(self.estimador_, "classes_"):
            self.classes_ = self.estimador_.classes_
        return self

    def predict(self, X):
        return self.estimador_.predict(X)

    @available_if(_tem("predict_proba"))
    def predict_proba(self, X):
        return self.estimador_.predict_proba(X)

    @available_if(_tem("decision_function"))
    def decision_function(self, X):
        return self.estimador_.decision_function(X)

    @available_if(_tem("score_samples"))
    def score_samples(self, X):
        return self.estimador_.score_samples(X)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        interno = get_tags(self.estimador)
        tags.estimator_type = interno.estimator_type
        tags.classifier_tags = interno.classifier_tags
        tags.regressor_tags = interno.regressor_tags
        return tags
