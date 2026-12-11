"""Tratamento das linhas brutas do BitcoinHeist: as regras do notebook 02, reutilizáveis.

O notebook [`02-ajustes-dados`](../../notebooks/02-ajustes-dados.ipynb) faz esse tratamento
**inline**, de propósito: ele é material didático, e esconder as contas num módulo tiraria o
que ele tem para ensinar. Este módulo existe para o outro lado: o serviço de produção
(`src/deployment/classificador.py`) precisa refazer exatamente as mesmas regras em linhas que
chegam sem rótulo, e não pode depender de um notebook.

As constantes são a fonte única das duas pontas. Se um corte de `income_faixa` mudar no
notebook 02, ele muda aqui — e `tests/test_tratamento.py` compara o resultado deste módulo com
a base tratada em disco, para que a divergência apareça como teste vermelho e não como um
modelo errado em produção.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Colunas da base original, na ordem do CSV do UCI.
COLUNAS_BRUTAS = [
    "address",
    "year",
    "day",
    "length",
    "weight",
    "count",
    "looped",
    "neighbors",
    "income",
    "label",
]
#: As seis métricas de comportamento: é o que o modelo usa.
METRICAS = ["length", "weight", "count", "looped", "neighbors", "income"]
#: Colunas de rótulo, que em produção não existem.
ROTULOS = ["label", "is_ransomware", "income_faixa"]

BRANCO = "white"
SATOSHIS_POR_BTC = 100_000_000

#: Faixas de `income_btc`, em BTC. Os cortes são do notebook 02 e são fixos, não quantis: um
#: corte por quantil mudaria de lote para lote e o modelo veria uma coluna diferente a cada dia.
ESCALA_INCOME = ["baixo", "medio", "alto", "critico"]
CORTES_INCOME = [-0.01, 0.5, 2.0, 10.0, np.inf]


def tratar(bruto: pd.DataFrame, com_rotulo: bool = True) -> pd.DataFrame:
    """Leva linhas brutas ao formato de `bitcoinheist_tratado.parquet`.

    Cria `date` (de `year` + `day`), `income_btc` e `income_faixa`; com `com_rotulo`, cria
    também `is_ransomware`. `address` é mantido: quem chama decide se o descarta (o modelo
    descarta, o relatório para o analista não).

    Com `com_rotulo=False`, a coluna `label` não é exigida nem criada: é o caso da produção,
    em que ninguém sabe a resposta.
    """
    obrigatorias = [c for c in COLUNAS_BRUTAS if c != "label" or com_rotulo]
    faltam = [c for c in obrigatorias if c not in bruto.columns]
    if faltam:
        raise ValueError(f"Faltam colunas nas linhas brutas: {faltam}")

    df = bruto.copy()
    df["year"] = pd.to_numeric(df["year"]).astype("int64")
    df["day"] = pd.to_numeric(df["day"]).astype("int64")
    fora = ~df["day"].between(1, 366)
    if fora.any():
        raise ValueError(f"{int(fora.sum())} linhas com `day` fora de 1..366.")
    for coluna in METRICAS:
        df[coluna] = pd.to_numeric(df[coluna])

    df["date"] = pd.to_datetime(df["year"].astype(str), format="%Y") + pd.to_timedelta(
        df["day"] - 1, unit="D"
    )
    df["income_btc"] = df["income"] / SATOSHIS_POR_BTC
    df["income_faixa"] = pd.cut(
        df["income_btc"], bins=CORTES_INCOME, labels=ESCALA_INCOME, ordered=True
    ).astype("category")
    if com_rotulo:
        df["is_ransomware"] = (df["label"].astype(str) != BRANCO).astype("int8")
        df["label"] = df["label"].astype("category")
    return df.sort_values(["year", "day"]).reset_index(drop=True)
