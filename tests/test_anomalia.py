"""Testes dos detectores de anomalia próprios, da validação temporal e da medida de atraso.

Os detectores aprendem só com os registros `white` e pontuam registros novos. Estes testes
conferem o contrato do scikit-learn (`score_samples` maior = mais normal, `predict` −1 para
anomalia) e as duas peças que dependem do domínio: a validação progressiva por ano e os dias
até o primeiro alarme em cada família.
"""

import numpy as np
import pandas as pd
import pytest

from src.model.anomalia import (
    IQRDetector,
    NormaisProgressivo,
    ZScoreDetector,
    dias_ate_primeiro_alarme,
    metricas_detector,
    score_anomalia,
)

RANDOM_STATE = 42


@pytest.fixture
def normais_e_extremos():
    """200 registros normais numa nuvem estreita, mais 3 muito fora em colunas diferentes."""
    rng = np.random.default_rng(RANDOM_STATE)
    normais = rng.normal(loc=[0.0, 5.0, 100.0], scale=[1.0, 0.5, 10.0], size=(200, 3))
    extremos = np.array([[40.0, 5.0, 100.0], [0.0, 30.0, 100.0], [0.0, 5.0, 900.0]])
    return normais, extremos


@pytest.mark.parametrize(
    "fabrica",
    [
        lambda: ZScoreDetector(),
        lambda: ZScoreDetector(robust=True),
        lambda: IQRDetector(),
        lambda: IQRDetector(aggregation="sum"),
    ],
    ids=["z", "z-robusto", "iqr-max", "iqr-sum"],
)
def test_detectores_marcam_o_extremo_e_poupam_o_normal(fabrica, normais_e_extremos):
    """Treinado só no normal, o detector marca −1 nos extremos e 1 na maioria dos normais."""
    normais, extremos = normais_e_extremos
    detector = fabrica().fit(normais)
    assert (detector.predict(extremos) == -1).all()
    assert (detector.predict(normais) == 1).mean() > 0.9


@pytest.mark.parametrize(
    "fabrica",
    [lambda: ZScoreDetector(), lambda: IQRDetector()],
    ids=["z", "iqr"],
)
def test_contrato_de_sinais_do_scikit_learn(fabrica, normais_e_extremos):
    """`score_samples`: maior = mais normal. `decision_function`: negativo = anomalia.
    `score_anomalia`: o oposto, maior = mais suspeito — é o que vai para a PR-AUC."""
    normais, extremos = normais_e_extremos
    detector = fabrica().fit(normais)
    assert detector.score_samples(extremos).max() < detector.score_samples(normais).min()
    assert (detector.decision_function(extremos) < 0).all()
    assert np.allclose(score_anomalia(detector, normais), -detector.score_samples(normais))
    marcado = detector.predict(normais) == -1
    negativo = detector.decision_function(normais) < 0
    assert np.array_equal(marcado, negativo)


def test_zscore_robusto_resiste_a_contaminacao_do_treino():
    """Com alguns extremos no treino, a média e o desvio incham e o z comum deixa de marcar;
    a mediana e o MAD não se mexem. É o motivo de o notebook 04-4 testar os dois."""
    rng = np.random.default_rng(RANDOM_STATE)
    treino = np.vstack([rng.normal(size=(200, 1)), np.full((12, 1), 60.0)])
    alvo = np.array([[30.0]])
    assert ZScoreDetector().fit(treino).predict(alvo)[0] == 1  # o comum deixa passar
    assert ZScoreDetector(robust=True).fit(treino).predict(alvo)[0] == -1  # o robusto marca


def test_coluna_constante_no_treino_nao_divide_por_zero():
    """Uma métrica constante entre os `white` tem escala 0: sem a `escala_minima`, o z seria
    infinito ou NaN e o GridSearchCV morreria."""
    treino = np.hstack([np.random.default_rng(1).normal(size=(50, 1)), np.zeros((50, 1))])
    for detector in (ZScoreDetector().fit(treino), IQRDetector().fit(treino)):
        assert np.isfinite(detector.scale_).all()
        assert (detector.scale_ > 0).all()
        assert np.isfinite(detector.score_samples([[0.0, 7.0]])).all()
        assert detector.predict([[0.0, 7.0]])[0] == -1  # valor nunca visto no normal


def test_iqr_sum_acumula_o_excesso_de_varias_colunas():
    """`max` olha só a coluna mais distante; `sum` soma todas, então um registro meio fora em
    três colunas pode ser mais suspeito que um muito fora em uma só."""
    rng = np.random.default_rng(RANDOM_STATE)
    treino = rng.normal(size=(400, 3))
    espalhado = np.array([[4.0, 4.0, 4.0]])
    concentrado = np.array([[6.0, 0.0, 0.0]])
    por_max = IQRDetector(aggregation="max").fit(treino)
    por_soma = IQRDetector(aggregation="sum").fit(treino)
    assert score_anomalia(por_max, espalhado)[0] < score_anomalia(por_max, concentrado)[0]
    assert score_anomalia(por_soma, espalhado)[0] > score_anomalia(por_soma, concentrado)[0]


# ---------------------------------------------------------------------------------------------
# Validação progressiva: treina no normal do passado, avalia em tudo do ano seguinte
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def anos_e_rotulos():
    """12 registros: 3 por ano de 2011 a 2014, o último de cada ano é ransomware."""
    anos = np.repeat([2011, 2012, 2013, 2014], 3)
    y = np.tile([0, 0, 1], 4)
    X = np.arange(12, dtype=float).reshape(-1, 1)
    return X, y, anos


def test_progressivo_treina_no_passado_e_avalia_no_ano_seguinte(anos_e_rotulos):
    X, y, anos = anos_e_rotulos
    divisao = NormaisProgressivo()
    dobras = list(divisao.split(X, y, anos))
    assert divisao.get_n_splits(X, y, anos) == len(dobras) == 3  # 4 anos → 3 rodadas

    for k, (treino, avaliacao) in enumerate(dobras, start=1):
        anos_treino = set(anos[treino])
        anos_avaliados = set(anos[avaliacao])
        assert anos_avaliados == {2011 + k}
        assert anos_treino == set(range(2011, 2011 + k))
        assert max(anos_treino) < min(anos_avaliados)  # nunca treina no futuro
        assert (y[treino] == 0).all()  # nunca vê ransomware no treino
        assert set(y[avaliacao]) == {0, 1}  # avalia os dois rótulos
        assert not set(treino) & set(avaliacao)


def test_progressivo_exige_y_e_groups(anos_e_rotulos):
    X, y, anos = anos_e_rotulos
    with pytest.raises(ValueError, match="y"):
        list(NormaisProgressivo().split(X, None, anos))
    with pytest.raises(ValueError, match="groups"):
        list(NormaisProgressivo().split(X, y, None))


def test_um_ano_so_nao_rende_dobra_nenhuma():
    """Sem um ano seguinte não há o que avaliar: devolve zero dobras em vez de inventar uma."""
    anos = np.array([2011, 2011, 2011])
    divisao = NormaisProgressivo()
    assert divisao.get_n_splits(None, None, anos) == 0
    assert list(divisao.split(np.zeros((3, 1)), np.array([0, 0, 1]), anos)) == []


def test_metricas_detector_rodam_com_a_assinatura_do_gridsearch(normais_e_extremos):
    normais, extremos = normais_e_extremos
    X = np.vstack([normais, extremos])
    y = np.r_[np.zeros(len(normais)), np.ones(len(extremos))]
    detector = ZScoreDetector().fit(normais)
    notas = {nome: f(detector, X, y) for nome, f in metricas_detector().items()}
    assert notas["average_precision"] == pytest.approx(1.0)  # os extremos são o topo da fila
    assert notas["roc_auc"] == pytest.approx(1.0)
    assert notas["revocacao"] == pytest.approx(1.0)
    assert 0 < notas["marcadas"] < 0.2


# ---------------------------------------------------------------------------------------------
# Dias até o primeiro alarme, por família
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def registros_com_familias():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2017-01-01",  # white
                    "2017-03-10",  # cerber: primeiro dia, sem alarme
                    "2017-03-12",  # cerber: alarme 2 dias depois
                    "2017-03-20",  # cerber: alarme mais tarde, não conta
                    "2017-05-01",  # locky: primeiro dia, com alarme no mesmo dia
                    "2017-06-01",  # apt: nunca dispara
                    "2017-06-09",  # apt: nunca dispara
                ]
            ),
            "label": ["white", "cerber", "cerber", "cerber", "locky", "apt", "apt"],
        }
    )


def test_atraso_conta_do_primeiro_dia_da_familia(registros_com_familias):
    alarme = np.array([True, False, True, True, True, False, False])
    tabela = dias_ate_primeiro_alarme(registros_com_familias, alarme)

    assert list(tabela.index) == ["apt", "cerber", "locky"]  # o `white` fica fora
    assert tabela.loc["cerber", "atraso_dias"] == 2  # 10 → 12 de março
    assert tabela.loc["cerber", "registros_em_alarme"] == 2
    assert tabela.loc["locky", "atraso_dias"] == 0  # pego no primeiro dia
    assert pd.isna(tabela.loc["apt", "atraso_dias"])  # nunca detectada
    assert tabela.loc["apt", "registros_em_alarme"] == 0


def test_periodo_e_dias_ativos_por_familia(registros_com_familias):
    alarme = np.zeros(len(registros_com_familias), dtype=bool)
    tabela = dias_ate_primeiro_alarme(registros_com_familias, alarme)
    assert str(tabela.loc["cerber", "primeiro_dia"]) == "2017-03-10"
    assert str(tabela.loc["cerber", "ultimo_dia"]) == "2017-03-20"
    assert tabela.loc["cerber", "dias_ativos"] == 3
    assert tabela.loc["cerber", "registros"] == 3
    assert tabela["atraso_dias"].isna().all()  # nenhum alarme: nenhuma família detectada


def test_alarme_so_no_white_nao_detecta_familia_nenhuma(registros_com_familias):
    """Um detector que só marca endereços `white` tem alarme, mas atraso vazio em tudo: é a
    diferença entre 'disparar' e 'detectar'."""
    alarme = registros_com_familias["label"].eq("white").to_numpy()
    tabela = dias_ate_primeiro_alarme(registros_com_familias, alarme)
    assert tabela["atraso_dias"].isna().all()
    assert (tabela["registros_em_alarme"] == 0).all()


def test_colunas_faltando_dao_erro_claro(registros_com_familias):
    with pytest.raises(KeyError, match="date"):
        dias_ate_primeiro_alarme(
            registros_com_familias.drop(columns="date"), np.zeros(7, dtype=bool)
        )
    with pytest.raises(KeyError, match="familia"):
        dias_ate_primeiro_alarme(
            registros_com_familias, np.zeros(7, dtype=bool), coluna_familia="familia"
        )
