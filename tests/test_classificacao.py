import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import Perceptron

from src.model.classificacao import (
    ClassificadorBalanceado,
    limiar_maior_f1,
    probabilidades,
    subamostrar_maioria,
)


def _dados():
    rng = np.random.RandomState(0)
    X = np.vstack([rng.normal(0, 1, (90, 2)), rng.normal(5, 1, (10, 2))])
    y = np.array(["normal"] * 90 + ["ataque"] * 10)
    return X, y


def test_classificador_balanceado_devolve_os_nomes_das_classes():
    X, y = _dados()
    modelo = ClassificadorBalanceado(AdaBoostClassifier(random_state=0)).fit(X, y)
    assert set(modelo.predict(X)) <= {"normal", "ataque"}
    assert list(modelo.classes_) == ["ataque", "normal"]
    assert (modelo.predict(X) == y).mean() > 0.95
    assert np.allclose(modelo.predict_proba(X).sum(axis=1), 1)


def test_probabilidades_sem_predict_proba_usa_softmax():
    X, y = _dados()
    modelo = Perceptron(random_state=0).fit(X, y)
    proba = probabilidades(modelo, X)
    assert proba.shape == (100, 2)
    assert np.allclose(proba.sum(axis=1), 1)


def test_subamostrar_maioria_mantem_a_minoria_inteira():
    y = np.array([0] * 10_000 + [1] * 50)
    mascara = subamostrar_maioria(y, 0.1, random_state=0)
    assert mascara[y == 1].all()
    assert 800 < mascara[y == 0].sum() < 1200


def test_limiar_maior_f1_separa_classes_perfeitas():
    y = np.array([0, 0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    limiar, f1 = limiar_maior_f1(y, score)
    assert limiar == 0.8
    assert f1 == 1.0
