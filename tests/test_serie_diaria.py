"""Testes da série diária: grade de calendário completa, defasagens e alvo sem vazamento."""

import numpy as np
import pandas as pd
import pytest

from src.data.serie_diaria import (
    SATOSHIS_POR_BTC,
    adicionar_alvo,
    adicionar_defasagens,
    atributos,
    montar_serie_diaria,
    montar_tabela,
)


def base(registros):
    """Monta uma base tratada mínima: (data, label, income em BTC) por registro."""
    linhas = [
        {
            "date": pd.Timestamp(data),
            "label": label,
            "is_ransomware": 0 if label == "white" else 1,
            "income": income_btc * SATOSHIS_POR_BTC,
        }
        for data, label, income_btc in registros
    ]
    return pd.DataFrame(linhas)


def test_grade_de_calendario_nao_tem_buracos():
    # 03/01 fica de fora de propósito: a grade precisa criá-lo com zero.
    serie = montar_serie_diaria(
        base(
            [
                ("2016-01-01", "white", 1.0),
                ("2016-01-02", "cerber", 2.0),
                ("2016-01-04", "white", 3.0),
            ]
        )
    )
    assert list(serie["date"]) == list(pd.date_range("2016-01-01", "2016-01-04", freq="D"))
    vazio = serie[serie["date"].eq(pd.Timestamp("2016-01-03"))].iloc[0]
    assert (vazio["enderecos"], vazio["ransomware"], vazio["familias"]) == (0, 0, 0)


def test_contagens_e_familias_por_dia():
    serie = montar_serie_diaria(
        base(
            [
                ("2016-01-01", "white", 1.0),
                ("2016-01-01", "cerber", 2.0),
                ("2016-01-01", "locky", 3.0),
                ("2016-01-01", "cerber", 4.0),
            ]
        )
    )
    dia = serie.iloc[0]
    assert dia["enderecos"] == 4
    assert dia["ransomware"] == 3
    assert dia["familias"] == 2  # cerber e locky; o white não conta
    assert dia["income_mediano_btc"] == pytest.approx(2.5)


def test_defasagens_nao_olham_o_futuro():
    serie = montar_serie_diaria(
        base(
            [
                ("2016-01-01", "cerber", 1.0),
                ("2016-01-02", "white", 1.0),
                ("2016-01-03", "locky", 1.0),
                ("2016-01-04", "locky", 1.0),
            ]
        )
    )
    com_lag = adicionar_defasagens(serie, defasagens=2, janela=3)
    assert list(com_lag["ransomware"]) == [1, 0, 1, 1]
    assert list(com_lag["ransomware_lag1"]) == [0, 1, 0, 1]
    assert list(com_lag["ransomware_lag2"]) == [0, 0, 1, 0]
    # a soma móvel de 3 dias inclui o próprio dia e os dois anteriores, nunca o seguinte
    assert list(com_lag["soma_ultima_semana"]) == [1, 1, 2, 2]
    assert list(com_lag["max_ultima_semana"]) == [1, 1, 1, 1]


def test_dias_desde_ransomware():
    serie = montar_serie_diaria(
        base(
            [
                ("2016-01-01", "white", 1.0),
                ("2016-01-02", "cerber", 1.0),
                ("2016-01-03", "white", 1.0),
                ("2016-01-04", "white", 1.0),
            ]
        )
    )
    com_lag = adicionar_defasagens(serie)
    # antes da primeira ocorrência conta desde o início; depois, dias desde a última
    assert list(com_lag["dias_desde_ransomware"]) == [1, 0, 1, 2]


def test_alvo_e_o_dia_seguinte_e_o_ultimo_fica_vazio():
    serie = montar_serie_diaria(
        base(
            [
                ("2016-01-01", "cerber", 1.0),
                ("2016-01-02", "white", 1.0),
                ("2016-01-03", "locky", 1.0),
            ]
        )
    )
    com_alvo = adicionar_alvo(serie)
    assert list(com_alvo["alvo_ransomware"][:2]) == [0, 1]
    assert pd.isna(com_alvo["alvo_ransomware"].iloc[-1])


def test_alvo_bate_com_a_contagem_deslocada_um_dia():
    tabela = montar_tabela(
        base([(f"2016-01-{d:02d}", "cerber" if d % 2 else "white", 1.0) for d in range(1, 11)])
    )
    esperado = tabela["ransomware"].shift(-1)
    assert np.allclose(
        tabela["alvo_ransomware"].dropna().to_numpy(float),
        esperado.dropna().to_numpy(float),
    )


def test_atributos_nao_incluem_o_alvo_nem_a_data():
    tabela = montar_tabela(
        base(
            [
                ("2016-01-01", "cerber", 1.0),
                ("2016-01-02", "white", 1.0),
                ("2016-01-03", "locky", 1.0),
            ]
        )
    )
    cols = atributos(tabela)
    assert "alvo_ransomware" not in cols
    assert "date" not in cols
    assert "ano" not in cols  # é só para a divisão treino/teste, não é atributo
    assert "ransomware" in cols  # o dia atual é conhecido no fim do dia: é o ingênuo
    assert "ransomware_lag1" in cols


def test_base_sem_as_colunas_necessarias_falha_claro():
    with pytest.raises(KeyError, match="is_ransomware"):
        montar_serie_diaria(pd.DataFrame({"date": [], "label": [], "income": []}))
