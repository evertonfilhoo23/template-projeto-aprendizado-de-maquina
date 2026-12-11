"""Variáveis derivadas da base BitcoinHeist, comuns ao dicionário, à EDA e à preparação.

A base bruta (`data/raw/BitcoinHeistData.csv`) tem uma linha por endereço Bitcoin e janela
de 24 horas. As funções abaixo criam, sem alterar a base:

- `fonte_rotulo` e `familia`: o rótulo `label` mistura a fonte que identificou o endereço
  (`princeton`, `montreal`, `padua`) com o nome da família de ransomware;
- `data_calendario`: a data real a partir de `year` e `day` (dia do ano);
- `tipo_endereco`: o formato do endereço pelo primeiro caractere;
- `faixa`: as variáveis ordinais, por faixas de uma variável numérica (`ESCALAS`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BRANCO = "white"
FONTES = ("princeton", "montreal", "padua")
SATOSHIS_POR_BTC = 100_000_000

#: Escalas ordinais derivadas: coluna -> (coluna de origem, [(nível, limite inferior), ...]).
#: Cada nível vale do seu limite inferior (inclusive) até o limite do nível seguinte.
ESCALAS = {
    # Valor recebido no dia, em BTC. A base só tem endereços com pelo menos 0,3 BTC.
    "faixa_income": (
        "income_btc",
        [
            ("ate_1_btc", 0.0),
            ("1_a_10_btc", 1.0),
            ("10_a_100_btc", 10.0),
            ("100_a_1000_btc", 100.0),
            ("acima_de_1000_btc", 1000.0),
        ],
    ),
    # Rodadas de mistura (`length`, sempre par, de 0 a 144). 144 é o teto do cálculo.
    "faixa_length": (
        "length",
        [
            ("sem_mistura", 0),
            ("curta", 1),
            ("media", 11),
            ("longa", 51),
            ("teto_144", 144),
        ],
    ),
}

TIPOS_ENDERECO = {"1": "P2PKH", "3": "P2SH"}


def fonte_rotulo(label: pd.Series) -> pd.Series:
    """Fonte que identificou o endereço como ransomware, ou `white` se não identificado."""
    fonte = label.astype(str).str.extract(f"^({'|'.join(FONTES)})", expand=False)
    return fonte.fillna(BRANCO).rename("fonte_rotulo")


def familia(label: pd.Series) -> pd.Series:
    """Família de ransomware sem o prefixo da fonte, com grafias unificadas.

    A mesma família aparece com grafias diferentes conforme a fonte (`montrealJigSaw` e
    `paduaJigsaw`): os nomes iguais sem diferença de maiúsculas viram a grafia mais frequente.
    """
    nome = label.astype(str).str.replace(f"^({'|'.join(FONTES)})", "", regex=True)
    contagem = nome.value_counts()
    chave = contagem.index.str.lower()
    grafia = pd.Series(contagem.index, index=contagem.index).groupby(chave).transform("first")
    return nome.map(grafia).rename("familia")


def data_calendario(year: pd.Series, day: pd.Series) -> pd.Series:
    """Data real: 1º de janeiro do `year` mais `day` − 1 dias."""
    inicio = pd.to_datetime(year.astype(str), format="%Y")
    return (inicio + pd.to_timedelta(day - 1, unit="D")).rename("data")


def tipo_endereco(address: pd.Series) -> pd.Series:
    """Formato do endereço pelo 1º caractere: `1` = P2PKH, `3` = P2SH; outro = desconhecido."""
    primeiro = address.astype(str).str[0]
    return primeiro.map(TIPOS_ENDERECO).fillna("desconhecido").rename("tipo_endereco")


def niveis(coluna: str) -> list[str]:
    """Níveis da escala ordinal `coluna`, do menor para o maior."""
    return [nivel for nivel, _ in ESCALAS[coluna][1]]


def faixa(valores: pd.Series, coluna: str) -> pd.Series:
    """Converte uma variável numérica na ordinal `coluna` de `ESCALAS` (categoria ordenada)."""
    _, escala = ESCALAS[coluna]
    limites = [inferior for _, inferior in escala] + [np.inf]
    rotulos = [nivel for nivel, _ in escala]
    if (valores < limites[0]).any():
        raise ValueError(f"{coluna}: há valores abaixo do primeiro limite ({limites[0]}).")
    return pd.cut(valores, bins=limites, labels=rotulos, right=False).rename(coluna)
