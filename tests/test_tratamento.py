"""Testes do tratamento das linhas brutas (as regras do notebook 02).

O teste que mais importa é o último: ele compara o resultado deste módulo com a base tratada em
disco. Se o notebook 02 mudar um corte e o módulo não, o serviço de produção passaria a ver uma
coluna diferente da do treino — e é esse teste que fica vermelho.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.tratamento import (
    CORTES_INCOME,
    ESCALA_INCOME,
    SATOSHIS_POR_BTC,
    tratar,
)

TRATADO = Path("data/processed/bitcoinheist_tratado.parquet")


@pytest.fixture
def bruto():
    return pd.DataFrame(
        {
            "address": ["a1", "a2", "a3", "a4"],
            "year": [2016, 2013, 2013, 2018],
            "day": [366, 1, 100, 31],  # 2016 é bissexto: o dia 366 existe
            "length": [0, 2, 144, 1],
            "weight": [1.0, 0.5, 8.0, 0.25],
            "count": [1, 2, 9, 1],
            "looped": [0, 0, 3, 0],
            "neighbors": [1, 2, 7, 1],
            "income": [10_000_000, 300_000_000, 1_500_000_000_0, 49_999_999],
            "label": ["white", "princetonCerber", "white", "paduaJigsaw"],
        }
    )


def test_data_vem_de_year_mais_day(bruto):
    tratado = tratar(bruto)
    por_endereco = tratado.set_index("address")["date"]
    assert str(por_endereco["a2"].date()) == "2013-01-01"  # dia 1 = 1º de janeiro
    assert str(por_endereco["a3"].date()) == "2013-04-10"  # dia 100 de 2013
    assert str(por_endereco["a1"].date()) == "2016-12-31"  # dia 366 do ano bissexto


def test_dia_fora_da_faixa_da_erro_claro(bruto):
    for dia in (0, 367, -1):
        ruim = bruto.assign(day=[dia, 1, 100, 31])
        with pytest.raises(ValueError, match="day"):
            tratar(ruim)


def test_income_btc_e_a_conversao_de_satoshis(bruto):
    tratado = tratar(bruto).set_index("address")
    assert tratado.loc["a1", "income_btc"] == pytest.approx(0.1)
    assert np.allclose(tratado["income_btc"], tratado["income"] / SATOSHIS_POR_BTC)


def test_income_faixa_usa_os_cortes_fixos_do_notebook_02(bruto):
    tratado = tratar(bruto).set_index("address")
    assert tratado.loc["a1", "income_faixa"] == "baixo"  # 0,1 BTC
    assert tratado.loc["a4", "income_faixa"] == "baixo"  # 0,49999999 BTC, logo abaixo do corte
    assert tratado.loc["a2", "income_faixa"] == "alto"  # 3 BTC: a faixa (2, 10]
    assert tratado.loc["a3", "income_faixa"] == "critico"  # 150 BTC
    assert list(tratado["income_faixa"].cat.categories) == ESCALA_INCOME
    assert tratado["income_faixa"].cat.ordered


def test_income_zero_entra_na_faixa_baixa():
    """O primeiro corte é −0,01 justamente para que `income = 0` não caia fora da escala."""
    zero = pd.DataFrame(
        {
            "address": ["z"],
            "year": [2015],
            "day": [5],
            "length": [0],
            "weight": [0.0],
            "count": [0],
            "looped": [0],
            "neighbors": [0],
            "income": [0],
            "label": ["white"],
        }
    )
    assert tratar(zero)["income_faixa"].iloc[0] == "baixo"
    assert CORTES_INCOME[0] < 0


def test_is_ransomware_e_tudo_que_nao_e_white(bruto):
    tratado = tratar(bruto).set_index("address")
    assert tratado.loc["a1", "is_ransomware"] == 0
    assert tratado.loc["a3", "is_ransomware"] == 0
    assert tratado.loc["a2", "is_ransomware"] == 1
    assert tratado.loc["a4", "is_ransomware"] == 1


def test_sem_rotulo_nao_exige_nem_cria_label(bruto):
    """É o caso da produção: a linha chega sem resposta, e o tratamento não a inventa."""
    tratado = tratar(bruto.drop(columns="label"), com_rotulo=False)
    assert "label" not in tratado.columns
    assert "is_ransomware" not in tratado.columns
    assert {"date", "income_btc", "income_faixa"} <= set(tratado.columns)


def test_coluna_faltando_da_erro_claro(bruto):
    with pytest.raises(ValueError, match="looped"):
        tratar(bruto.drop(columns="looped"))
    with pytest.raises(ValueError, match="label"):
        tratar(bruto.drop(columns="label"))


def test_saida_ordenada_por_year_e_day(bruto):
    tratado = tratar(bruto)
    assert tratado[["year", "day"]].apply(tuple, axis=1).is_monotonic_increasing
    assert list(tratado.index) == list(range(len(tratado)))


@pytest.mark.skipif(not TRATADO.exists(), reason="base tratada ainda não foi gerada")
def test_bate_com_a_base_tratada_do_notebook_02():
    """A prova real: refazer o tratamento de uma amostra da base original e comparar com o que
    o notebook 02 gravou. Qualquer divergência de regra aparece aqui."""
    gravado = pd.read_parquet(TRATADO).sample(5000, random_state=42).sort_index()
    bruto = gravado[["year", "day", "length", "weight", "count", "looped", "neighbors", "income"]]
    refeito = tratar(bruto.assign(address="?", label=gravado["label"].astype(str)))
    gravado = gravado.sort_values(["year", "day"]).reset_index(drop=True)

    assert (refeito["date"].to_numpy() == gravado["date"].to_numpy()).all()
    assert (refeito["is_ransomware"].to_numpy() == gravado["is_ransomware"].to_numpy()).all()
    assert (
        refeito["income_faixa"].astype(str).to_numpy()
        == gravado["income_faixa"].astype(str).to_numpy()
    ).all()
    if "income_btc" in gravado.columns:
        assert np.allclose(refeito["income_btc"], gravado["income_btc"])
