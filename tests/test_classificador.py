"""Testes do serviço de classificação em produção.

Dois pontos importam mais que os outros:

- o serviço **descarta a coluna `label`** se ela vier. É a forma mais fácil de o rótulo vazar
  para dentro da produção sem ninguém notar;
- o serviço **avisa** quando um lote tem valores acima do que o treino viu, em vez de calar.
  Numa base em que o comportamento da rede muda ano a ano, esse aviso é metade do valor do
  monitoramento.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler

from src.data.tratamento import METRICAS
from src.deployment.classificador import ClassificadorEnderecos


@pytest.fixture
def lote():
    """Oito endereços de 2017, com `income` crescente."""
    return pd.DataFrame(
        {
            "address": [f"a{i}" for i in range(8)],
            "year": 2017,
            "day": [10, 10, 11, 11, 12, 12, 13, 13],
            "length": [0, 1, 2, 4, 8, 16, 32, 64],
            "weight": [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8],
            "count": [1, 1, 2, 2, 4, 4, 8, 8],
            "looped": [0, 0, 0, 1, 1, 2, 2, 3],
            "neighbors": [1, 1, 2, 2, 3, 3, 4, 4],
            "income": [1e7 * 2**i for i in range(8)],
        }
    )


@pytest.fixture
def servico(lote):
    """Um serviço com um pré-processador e um modelo de brinquedo, ajustados no `lote`."""
    pre = ColumnTransformer(
        [
            (
                "metricas",
                Pipeline(
                    [
                        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("mm", MinMaxScaler()),
                    ]
                ),
                METRICAS,
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    from src.data.tratamento import tratar

    X = pre.fit_transform(tratar(lote, com_rotulo=False))
    y = np.array(["white", "ransomware"] * 4)
    modelo = DummyClassifier(strategy="stratified", random_state=0).fit(X, y)
    return ClassificadorEnderecos(pre, modelo, atributos=METRICAS, limiar=0.5)


def test_fila_sai_ordenada_pelo_risco(servico, lote):
    fila = servico.classificar(lote)
    assert len(fila) == len(lote)
    assert fila["p_ransomware"].is_monotonic_decreasing
    assert fila["p_ransomware"].between(0, 1).all()
    assert "address" in fila.columns  # sem o endereço, não há o que investigar
    assert fila["alarme"].dtype == bool


def test_label_que_chega_por_engano_e_descartada(servico, lote):
    """O rótulo não pode entrar no serviço: a saída precisa ser idêntica com e sem ele."""
    sem = servico.classificar(lote)
    servico.ultima_data_, servico.vistos_, servico.historico_ = None, {}, []
    com = servico.classificar(lote.assign(label=["white", "princetonLocky"] * 4))
    assert "label" not in com.columns
    assert "is_ransomware" not in com.columns
    assert np.allclose(sem["p_ransomware"], com["p_ransomware"])
    assert list(sem["address"]) == list(com["address"])


def test_classe_positiva_inexistente_da_erro_na_construcao(servico):
    with pytest.raises(ValueError, match="positiva"):
        ClassificadorEnderecos(
            servico.preprocessador, servico.modelo, METRICAS, positiva="nao_existe"
        )


def test_avisa_valores_acima_do_que_o_treino_viu(servico, lote):
    """O MinMaxScaler põe o treino em [0, 1]: passar de 1 é extrapolação, e tem de aparecer."""
    servico.classificar(lote)
    assert servico.historico_[-1]["enderecos_fora_da_faixa_do_treino"] == 0

    gigante = lote.assign(income=lote["income"] * 1_000, looped=lote["looped"] + 500)
    servico.classificar(gigante)
    aviso = servico.historico_[-1]
    assert aviso["enderecos_fora_da_faixa_do_treino"] == len(lote)
    assert "income" in aviso["colunas_fora_da_faixa"]
    assert "looped" in aviso["colunas_fora_da_faixa"]


def test_conta_linhas_atrasadas_entre_lotes(servico, lote):
    """Um lote com datas anteriores ao último já classificado é dado chegando fora de ordem."""
    servico.classificar(lote)  # até 2017-01-13
    assert servico.historico_[-1]["linhas_atrasadas"] == 0

    atrasado = lote.assign(year=2016, day=200)
    servico.classificar(atrasado)
    assert servico.historico_[-1]["linhas_atrasadas"] == len(atrasado)
    # a data mais recente não retrocede: o relógio do serviço só anda para frente
    assert str(servico.ultima_data_.date()) == "2017-01-13"


def test_conta_enderecos_repetidos_entre_lotes(servico, lote):
    """Um endereço que volta em muitas janelas é um sinal por si: o serviço o carrega."""
    primeira = servico.classificar(lote)
    assert (primeira["ja_visto_em_lotes_anteriores"] == 0).all()

    segunda = servico.classificar(lote.assign(day=lote["day"] + 10))
    assert (segunda["ja_visto_em_lotes_anteriores"] == 1).all()
    terceira = servico.classificar(lote.assign(day=lote["day"] + 20))
    assert (terceira["ja_visto_em_lotes_anteriores"] == 2).all()


def test_monitoramento_tem_uma_linha_por_lote(servico, lote):
    for i in range(3):
        servico.classificar(lote.assign(day=lote["day"] + i), lote=f"lote-{i}")
    painel = servico.monitoramento()
    assert len(painel) == 3
    assert list(painel["lote"]) == ["lote-0", "lote-1", "lote-2"]
    assert (painel["enderecos"] == len(lote)).all()
    assert (painel["segundos"] > 0).all()
    assert {"data_mais_antiga", "data_mais_recente", "alarmes"} <= set(painel.columns)


def test_coluna_que_o_preprocessador_espera_e_nao_veio_da_erro(servico, lote):
    with pytest.raises(ValueError, match="looped"):
        servico.classificar(lote.drop(columns="looped"))
