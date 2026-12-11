import pandas as pd
import pytest

from src.data.bitcoinheist import (
    data_calendario,
    faixa,
    familia,
    fonte_rotulo,
    niveis,
    tipo_endereco,
)


def test_fonte_e_familia_separam_o_rotulo():
    label = pd.Series(
        ["princetonLocky", "montrealJigSaw", "paduaJigsaw", "montrealJigSaw", "white"]
    )
    assert fonte_rotulo(label).tolist() == ["princeton", "montreal", "padua", "montreal", "white"]
    # As duas grafias de JigSaw viram a mais frequente
    assert familia(label).tolist() == ["Locky", "JigSaw", "JigSaw", "JigSaw", "white"]


def test_data_calendario():
    datas = data_calendario(pd.Series([2016, 2017]), pd.Series([1, 365]))
    assert datas.dt.strftime("%Y-%m-%d").tolist() == ["2016-01-01", "2017-12-31"]


def test_tipo_endereco():
    enderecos = pd.Series(["1abc", "3xyz", "unknown"])
    assert tipo_endereco(enderecos).tolist() == ["P2PKH", "P2SH", "desconhecido"]


def test_faixa_respeita_limites_e_ordem():
    btc = pd.Series([0.3, 0.999, 1.0, 10.0, 999.9, 1000.0])
    resultado = faixa(btc, "faixa_income")
    assert resultado.cat.ordered
    assert list(resultado.cat.categories) == niveis("faixa_income")
    assert resultado.astype(str).tolist() == [
        "ate_1_btc",
        "ate_1_btc",
        "1_a_10_btc",
        "10_a_100_btc",
        "100_a_1000_btc",
        "acima_de_1000_btc",
    ]


def test_faixa_length_isola_zero_e_teto():
    resultado = faixa(pd.Series([0, 2, 10, 12, 50, 52, 142, 144]), "faixa_length")
    assert resultado.astype(str).tolist() == [
        "sem_mistura",
        "curta",
        "curta",
        "media",
        "media",
        "longa",
        "longa",
        "teto_144",
    ]


def test_faixa_recusa_valor_abaixo_da_escala():
    with pytest.raises(ValueError):
        faixa(pd.Series([-1.0]), "faixa_income")
