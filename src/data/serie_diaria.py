"""Série diária de endereços de ransomware: a unidade da tarefa de predição.

A base tratada tem uma linha por **endereço × janela de 24 horas**. Para responder "quantos
endereços de ransomware vamos observar amanhã?", a unidade é outra: **um dia**, em grade de
calendário completa, do primeiro ao último dia observado. Os dias sem nenhum registro valem
zero — e eles existem: a base tem 2.885 dias com dados em 2.887 dias de calendário.

Os atributos de um dia usam só o que já aconteceu **até o fim dele** (o próprio dia e os
anteriores). O alvo é a contagem do dia seguinte. A série de endereços de ransomware tem
autocorrelação de 0,93 em um dia e de 0,93 em sete, o que faz do "repete ontem"
(`src.model.regressao.Ingenuo`) um adversário de verdade, e não um espantalho.

O que **não** entra como atributo: nada do dia seguinte, e nada que dependa do rótulo futuro.
A contagem de `enderecos` do próprio dia entra porque, no fim do dia d, ela é conhecida.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CHAVE = "date"
SATOSHIS_POR_BTC = 100_000_000
BRANCO = "white"


def montar_serie_diaria(tratado: pd.DataFrame) -> pd.DataFrame:
    """Agrega a base tratada em uma linha por dia de calendário, em grade completa.

    Espera as colunas que o notebook 02 grava: `date`, `label`, `is_ransomware` e `income`.

    Colunas devolvidas, nesta ordem: `date`, `ano`, `mes`, `dia_semana`, `dia_do_ano`,
    `enderecos` (registros no dia), `ransomware` (quantos são de ransomware), `familias`
    (famílias distintas de ransomware ativas no dia) e `income_mediano_btc` (mediana do valor
    recebido, em BTC; 0 nos dias sem registro).
    """
    faltando = {"date", "label", "is_ransomware", "income"} - set(tratado.columns)
    if faltando:
        raise KeyError(f"A base tratada não tem as colunas {sorted(faltando)}.")

    dados = tratado[["date", "label", "is_ransomware", "income"]].copy()
    dados["date"] = pd.to_datetime(dados["date"]).dt.normalize()
    dados["e_ransomware"] = dados["is_ransomware"].astype(int).eq(1)
    familia = dados["label"].astype(str).where(dados["e_ransomware"])

    por_dia = dados.groupby("date")
    serie = pd.DataFrame(
        {
            "enderecos": por_dia.size(),
            "ransomware": por_dia["e_ransomware"].sum().astype("int64"),
            "familias": familia.groupby(dados["date"]).nunique(),
            "income_mediano_btc": por_dia["income"].median() / SATOSHIS_POR_BTC,
        }
    )

    # Grade de calendário completa: os dias sem nenhum registro valem zero.
    calendario = pd.date_range(serie.index.min(), serie.index.max(), freq="D", name="date")
    serie = serie.reindex(calendario).fillna(0)
    serie[["enderecos", "ransomware", "familias"]] = serie[
        ["enderecos", "ransomware", "familias"]
    ].astype("int64")

    serie = serie.reset_index()
    serie.insert(1, "ano", serie["date"].dt.year.astype("int64"))
    serie.insert(2, "mes", serie["date"].dt.month.astype("int64"))
    serie.insert(3, "dia_semana", serie["date"].dt.dayofweek.astype("int64"))
    serie.insert(4, "dia_do_ano", serie["date"].dt.dayofyear.astype("int64"))
    return serie


def adicionar_defasagens(serie: pd.DataFrame, defasagens: int = 7, janela: int = 7) -> pd.DataFrame:
    """Acrescenta o histórico da série, sem olhar para o futuro.

    - `ransomware_lag<k>`: endereços de ransomware em d − k (0 antes do início da série);
    - `soma_ultima_semana` e `media_ultima_semana`: soma e média dos `janela` dias até d;
    - `max_ultima_semana`: o pico dos `janela` dias até d;
    - `enderecos_lag1`: o volume total de ontem, o denominador do dia anterior;
    - `dias_desde_ransomware`: dias desde o último dia com ransomware (0 se o próprio dia tem;
      antes do primeiro, conta desde o início da série).
    """
    if defasagens < 1 or janela < 1:
        raise ValueError("`defasagens` e `janela` precisam ser pelo menos 1.")
    s = serie.sort_values(CHAVE).reset_index(drop=True)

    for k in range(1, defasagens + 1):
        s[f"ransomware_lag{k}"] = s["ransomware"].shift(k).fillna(0).astype("int64")
    movel = s["ransomware"].rolling(janela, min_periods=1)
    s["soma_ultima_semana"] = movel.sum().astype("int64")
    s["media_ultima_semana"] = movel.mean()
    s["max_ultima_semana"] = movel.max().astype("int64")
    s["enderecos_lag1"] = s["enderecos"].shift(1).fillna(0).astype("int64")

    posicao = pd.Series(np.arange(len(s)), index=s.index)
    ultima = posicao.where(s["ransomware"] > 0).ffill()
    s["dias_desde_ransomware"] = (posicao - ultima.fillna(-1)).astype("int64")
    sem_ocorrencia_ainda = ultima.isna()
    s.loc[sem_ocorrencia_ainda, "dias_desde_ransomware"] = posicao[sem_ocorrencia_ainda] + 1
    return s


def adicionar_alvo(serie: pd.DataFrame) -> pd.DataFrame:
    """Alvo do dia d: `alvo_ransomware`, os endereços de ransomware em d + 1.

    O último dia da série fica com alvo vazio: é o "amanhã" ainda desconhecido, e é a linha
    que o modelo responde em produção.
    """
    s = serie.sort_values(CHAVE).reset_index(drop=True)
    s["alvo_ransomware"] = s["ransomware"].shift(-1).astype("Int64")
    return s


def montar_tabela(tratado: pd.DataFrame, defasagens: int = 7, janela: int = 7) -> pd.DataFrame:
    """A série diária pronta para modelar: grade completa, defasagens e alvo."""
    return adicionar_alvo(
        adicionar_defasagens(montar_serie_diaria(tratado), defasagens=defasagens, janela=janela)
    )


def atributos(serie: pd.DataFrame) -> list[str]:
    """As colunas que podem entrar como X: tudo menos a data, o alvo e os rótulos do dia."""
    fora = {CHAVE, "alvo_ransomware", "ano"}
    return [c for c in serie.columns if c not in fora]
