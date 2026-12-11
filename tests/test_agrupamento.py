"""Testes dos três algoritmos de agrupamento próprios e das métricas sem resposta certa.

O scikit-learn não traz K-Medoids, Fuzzy C-Means nem SOM, então `src/model/agrupamento.py`
implementa os três no padrão dele (`fit`, `labels_`, `predict`). Estes testes conferem o
contrato — não a qualidade do agrupamento, que o notebook 04-3 avalia.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import DBSCAN, KMeans

from src.model.agrupamento import (
    METRICAS,
    SOM,
    BaseInteira,
    FuzzyCMeans,
    KMedoids,
    Subamostras,
    concordancia,
    maior_grupo,
    n_grupos,
    ranking,
    rotulos,
    ruido,
    silhueta,
)

RANDOM_STATE = 42


@pytest.fixture
def tres_bolhas():
    """Três bolhas bem separadas em 2D: qualquer algoritmo razoável acha as três."""
    rng = np.random.default_rng(RANDOM_STATE)
    centros = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    X = np.vstack([c + rng.normal(scale=0.4, size=(40, 2)) for c in centros])
    y = np.repeat([0, 1, 2], 40)
    return X, y


@pytest.mark.parametrize(
    "fabrica",
    [
        lambda: KMedoids(n_clusters=3, random_state=RANDOM_STATE),
        lambda: FuzzyCMeans(n_clusters=3, random_state=RANDOM_STATE),
        lambda: SOM(linhas=1, colunas=3, n_iter=300, random_state=RANDOM_STATE),
    ],
    ids=["KMedoids", "FuzzyCMeans", "SOM"],
)
def test_algoritmos_proprios_acham_as_tres_bolhas(fabrica, tres_bolhas):
    """Com bolhas separadas, os três recuperam a partição original (concordância alta)."""
    X, y = tres_bolhas
    modelo = fabrica().fit(X)
    assert len(modelo.labels_) == len(X)
    assert len(np.unique(modelo.labels_)) == 3
    assert concordancia(modelo.labels_, y) > 0.95


@pytest.mark.parametrize(
    "fabrica",
    [
        lambda: KMedoids(n_clusters=3, random_state=RANDOM_STATE),
        lambda: FuzzyCMeans(n_clusters=3, random_state=RANDOM_STATE),
        lambda: SOM(linhas=1, colunas=3, n_iter=300, random_state=RANDOM_STATE),
    ],
    ids=["KMedoids", "FuzzyCMeans", "SOM"],
)
def test_predict_repete_o_labels_do_treino(fabrica, tres_bolhas):
    """`predict` nos mesmos dados do `fit` devolve os mesmos grupos: é o que o notebook 04-3
    usa para pontuar registros novos sem treinar de novo."""
    X, _ = tres_bolhas
    modelo = fabrica().fit(X)
    assert np.array_equal(modelo.predict(X), modelo.labels_)


@pytest.mark.parametrize(
    "fabrica",
    [
        lambda s: KMedoids(n_clusters=3, random_state=s),
        lambda s: FuzzyCMeans(n_clusters=3, random_state=s),
        lambda s: SOM(linhas=1, colunas=3, n_iter=300, random_state=s),
    ],
    ids=["KMedoids", "FuzzyCMeans", "SOM"],
)
def test_random_state_torna_o_resultado_reproduzivel(fabrica, tres_bolhas):
    X, _ = tres_bolhas
    a = fabrica(RANDOM_STATE).fit(X).labels_
    b = fabrica(RANDOM_STATE).fit(X).labels_
    assert np.array_equal(a, b)


def test_kmedoids_usa_registros_reais_como_centro(tres_bolhas):
    """O medoide é um registro da base, não uma média: é a diferença em relação ao K-means."""
    X, _ = tres_bolhas
    modelo = KMedoids(n_clusters=3, random_state=RANDOM_STATE).fit(X)
    for centro in modelo.cluster_centers_:
        assert np.isclose(X, centro).all(axis=1).any()


def test_fuzzy_devolve_pertinencias_que_somam_um(tres_bolhas):
    """Cada registro pertence a todos os grupos, com graus que somam 1."""
    X, _ = tres_bolhas
    modelo = FuzzyCMeans(n_clusters=3, random_state=RANDOM_STATE).fit(X)
    assert modelo.pertinencia_.shape == (len(X), 3)
    assert np.allclose(modelo.pertinencia_.sum(axis=1), 1.0)
    assert (modelo.pertinencia_ >= 0).all()
    assert np.array_equal(modelo.labels_, modelo.pertinencia_.argmax(axis=1))


def test_som_vizinhos_na_grade_ficam_parecidos(tres_bolhas):
    """Numa grade 1 × 3, o neurônio do meio fica entre os das pontas: é o efeito da
    vizinhança, o que distingue o SOM do K-means."""
    X, _ = tres_bolhas
    modelo = SOM(linhas=1, colunas=3, n_iter=500, random_state=RANDOM_STATE).fit(X)
    pesos = modelo.cluster_centers_
    assert pesos.shape == (3, 2)
    d_vizinhos = np.linalg.norm(pesos[1] - pesos[0]) + np.linalg.norm(pesos[2] - pesos[1])
    d_pontas = np.linalg.norm(pesos[2] - pesos[0])
    assert d_vizinhos >= d_pontas - 1e-9  # o do meio está no caminho entre as pontas


def test_rotulos_funciona_com_e_sem_predict(tres_bolhas):
    """O DBSCAN não tem `predict`; `rotulos` cai no `fit_predict` e devolve o mesmo tamanho."""
    X, _ = tres_bolhas
    _, grupos_km = rotulos(KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE).fit(X), X)
    _, grupos_db = rotulos(DBSCAN(eps=1.5, min_samples=5).fit(X), X)
    assert len(grupos_km) == len(grupos_db) == len(X)
    assert len(np.unique(grupos_km)) == 3


def test_metricas_ignoram_o_ruido_e_contam_grupos(tres_bolhas):
    """A silhueta é calculada sem o ruído (−1), e `ruido` informa a fração descartada."""
    X, _ = tres_bolhas
    X_com_longe = np.vstack([X, [[100.0, 100.0], [-100.0, -100.0]]])
    db = DBSCAN(eps=1.5, min_samples=5).fit(X_com_longe)
    assert ruido(db, X_com_longe) == pytest.approx(2 / len(X_com_longe))
    assert n_grupos(db, X_com_longe) == 3  # os dois pontos longe são ruído, não um grupo
    assert silhueta(db, X_com_longe) > 0.8  # alta justamente porque o difícil virou ruído
    # o denominador de `maior_grupo` é o que ficou em algum grupo (120), não as 122 linhas
    assert maior_grupo(db, X_com_longe) == pytest.approx(40 / len(X))


def test_silhueta_de_um_grupo_unico_nao_quebra(tres_bolhas):
    """Com um grupo só, a silhueta não existe: a métrica devolve o pior valor possível (−1)
    em vez de estourar, senão o `GridSearchCV` morre no meio da disputa — e um algoritmo que
    põe tudo num grupo não pode vencer por acidente."""
    X, _ = tres_bolhas
    tudo_num_grupo = DBSCAN(eps=1000, min_samples=2).fit(X)
    assert silhueta(tudo_num_grupo, X) == -1.0
    assert n_grupos(tudo_num_grupo, X) == 1
    assert maior_grupo(tudo_num_grupo, X) == pytest.approx(1.0)


def test_todas_as_metricas_declaradas_rodam(tres_bolhas):
    """O dicionário `METRICAS` é o que vai para o `scoring` do `GridSearchCV`: todas as
    entradas precisam aceitar a assinatura (estimador, X, y)."""
    X, y = tres_bolhas
    modelo = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE).fit(X)
    for nome, funcao in METRICAS.items():
        valor = funcao(modelo, X, y)
        assert np.isfinite(valor), nome


def test_base_inteira_usa_todas_as_linhas_nos_dois_papeis(tres_bolhas):
    """Sem resposta certa não há teste a reservar: a 'divisão' é a base inteira duas vezes."""
    X, _ = tres_bolhas
    divisao = BaseInteira()
    assert divisao.get_n_splits(X) == 1
    ((treino, teste),) = list(divisao.split(X))
    assert np.array_equal(treino, teste)
    assert len(treino) == len(X)


def test_subamostras_sorteia_a_fracao_pedida(tres_bolhas):
    X, _ = tres_bolhas
    divisao = Subamostras(n_splits=4, frac=0.8, random_state=RANDOM_STATE)
    dobras = list(divisao.split(X))
    assert divisao.get_n_splits(X) == len(dobras) == 4
    for treino, teste in dobras:
        assert len(treino) == int(round(0.8 * len(X)))
        assert np.array_equal(treino, teste)  # sem resposta certa, treina e avalia na mesma
    assert not np.array_equal(dobras[0][0], dobras[1][0])  # subamostras diferentes


def test_concordancia_e_simetrica_e_vale_um_para_identicos():
    a = np.array([0, 0, 1, 1, 2, 2])
    b = np.array([2, 2, 0, 0, 1, 1])  # os mesmos grupos, com outros números
    assert concordancia(a, b) == pytest.approx(1.0)
    assert concordancia(a, b) == pytest.approx(concordancia(b, a))


def test_concordancia_ignora_o_ruido():
    """Quem é ruído nos dois lados não entra na conta; se sobrar ninguém, devolve 0."""
    a = np.array([-1, -1, 0, 0])
    b = np.array([-1, -1, 1, 1])
    assert concordancia(a, b) == pytest.approx(0.5)  # 2 de 4 registros concordando
    assert concordancia(np.array([-1, -1]), np.array([-1, -1])) == 0.0


def test_ranking_conta_vitorias_e_desempata_pela_silhueta():
    tabela = pd.DataFrame(
        {
            "silhueta": [0.9, 0.5, 0.9],
            "Calinski-Harabasz": [10.0, 50.0, 10.0],
            "Davies-Bouldin": [0.2, 2.0, 0.5],
        },
        index=["A", "B", "C"],
    )
    posto = ranking(tabela)
    assert list(posto.index)[0] == "A"  # vence silhueta e Davies-Bouldin
    assert posto.loc["A", "vitórias"] == 2
    assert posto.loc["B", "vitórias"] == 1  # só o Calinski-Harabasz
    assert list(posto.index).index("A") < list(posto.index).index("C")  # empate: silhueta
