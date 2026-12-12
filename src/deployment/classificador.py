"""Serviço de classificação de endereços Bitcoin em produção (notebook 06).

Recebe registros brutos, no formato do BitcoinHeist (um endereço em um dia) e **sem rótulos**,
e refaz o caminho do treino, peça por peça:

1. tratamento (notebook 02): `income` em satoshis vira `income_btc`, o primeiro caractere do
   endereço dá o `tipo_endereco` e `year` + `day` viram a `data`;
2. o pré-processador ajustado no treino (notebook 03): `log1p`, `MinMaxScaler` e *one-hot*;
3. o modelo de classificação (notebook 04-1), que devolve P(ransomware);
4. o limiar da política de alarme (notebook 05).

O serviço registra um resumo de cada lote para o monitoramento: registros, alarmes, tempo,
tipos de endereço desconhecidos e atributos fora da faixa vista no treino.

Uso pela linha de comando, a partir da raiz do repositório:

    uv run python -m src.deployment.classificador entrada.csv saida.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.bitcoinheist import SATOSHIS_POR_BTC, data_calendario, tipo_endereco
from src.model.classificacao import probabilidades

COLUNAS_OBRIGATORIAS = [
    "address",
    "year",
    "day",
    "length",
    "weight",
    "count",
    "looped",
    "neighbors",
    "income",
]
NUMERICAS = ["length", "weight", "count", "looped", "neighbors", "income"]
LIMIAR_PADRAO = 0.5
ARQUIVO_PREPROCESSADOR = "preprocessador_bitcoinheist.joblib"
ARQUIVO_MODELO = "classificacao_ransomware.joblib"
ARQUIVO_POLITICA = "politica_alarme.json"


def tratar_registros(registros: pd.DataFrame) -> pd.DataFrame:
    """Confere as colunas e deriva `income_btc`, `tipo_endereco` e `data` (regras do notebook 02).

    Rótulos que vierem junto (`label`) são descartados: o serviço nunca os usa.
    """
    faltando = [c for c in COLUNAS_OBRIGATORIAS if c not in registros.columns]
    if faltando:
        raise ValueError(f"Colunas obrigatórias ausentes: {faltando}")
    tratados = registros[COLUNAS_OBRIGATORIAS].copy().reset_index(drop=True)
    for coluna in NUMERICAS:
        tratados[coluna] = pd.to_numeric(tratados[coluna], errors="coerce")
    if tratados[NUMERICAS].isna().any().any():
        raise ValueError("Há valores ausentes ou não numéricos nas medidas do endereço.")
    if (tratados[NUMERICAS] < 0).any().any():
        raise ValueError("As medidas do endereço não podem ser negativas.")
    tratados["income_btc"] = tratados["income"] / SATOSHIS_POR_BTC
    tratados["tipo_endereco"] = tipo_endereco(tratados["address"])
    tratados["data"] = data_calendario(tratados["year"], tratados["day"])
    return tratados


class ClassificadorEnderecos:
    """Pré-processador + modelo + limiar, com um registro de cada lote classificado."""

    def __init__(self, preprocessador, modelo, atributos, limiar=LIMIAR_PADRAO):
        self.preprocessador = preprocessador
        self.modelo = modelo
        self.atributos = list(atributos)
        self.limiar = float(limiar)
        self.historico_: list[dict] = []

    @classmethod
    def carregar(cls, pasta_modelos: str | Path = "models") -> ClassificadorEnderecos:
        """Lê os artefatos gravados pelos notebooks 03, 04-1 e 05 (a política é opcional)."""
        pasta = Path(pasta_modelos)
        preprocessador = joblib.load(pasta / ARQUIVO_PREPROCESSADOR)
        artefato = joblib.load(pasta / ARQUIVO_MODELO)
        limiar = LIMIAR_PADRAO
        if (pasta / ARQUIVO_POLITICA).exists():
            politica = json.loads((pasta / ARQUIVO_POLITICA).read_text(encoding="utf-8"))
            limiar = politica["limiar_p_ransomware"]
        return cls(preprocessador, artefato["modelo"], artefato["atributos"], limiar)

    def preparar(self, tratados: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Atributos preparados, na ordem do treino, e os avisos do lote."""
        X = self.preprocessador.transform(tratados)
        X = pd.DataFrame(X, columns=self.preprocessador.get_feature_names_out()).reset_index(
            drop=True
        )
        X = X[self.atributos]
        fora = (X < -1e-9) | (X > 1 + 1e-9)
        avisos = {
            "tipos_endereco_desconhecidos": int(tratados["tipo_endereco"].eq("desconhecido").sum()),
            "registros_fora_da_faixa_do_treino": int(fora.any(axis=1).sum()),
            "atributos_fora_da_faixa": sorted(X.columns[fora.any()].tolist()),
        }
        return X, avisos

    def classificar(self, registros: pd.DataFrame, lote=None) -> pd.DataFrame:
        """P(ransomware) e alarme de cada registro, do mais para o menos suspeito."""
        inicio = time.perf_counter()
        tratados = tratar_registros(registros)
        X, avisos = self.preparar(tratados)
        p = probabilidades(self.modelo, X)[:, 1] if len(X) else np.array([])
        fila = tratados[["address", "data", "income_btc", "tipo_endereco"]].assign(
            p_ransomware=p, alarme=p >= self.limiar
        )
        self.historico_.append(
            {
                "lote": lote if lote is not None else len(self.historico_),
                "registros": len(fila),
                "alarmes": int(fila["alarme"].sum()),
                "segundos": time.perf_counter() - inicio,
                **avisos,
            }
        )
        return fila.sort_values("p_ransomware", ascending=False, kind="stable").reset_index(
            drop=True
        )

    def monitoramento(self) -> pd.DataFrame:
        """Um resumo por lote classificado."""
        return pd.DataFrame(self.historico_)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Classifica endereços Bitcoin (BitcoinHeist).")
    parser.add_argument("entrada", help="CSV com address, year, day e as medidas do endereço")
    parser.add_argument("saida", help="CSV de saída com P(ransomware) e alarme")
    parser.add_argument("--modelos", default="models", help="pasta dos artefatos")
    args = parser.parse_args(argv)

    servico = ClassificadorEnderecos.carregar(args.modelos)
    fila = servico.classificar(pd.read_csv(args.entrada))
    fila.to_csv(args.saida, index=False)
    resumo = servico.historico_[-1]
    print(
        f"{resumo['registros']} registros classificados, {resumo['alarmes']} em alarme "
        f"(limiar {servico.limiar:.2f}) -> {args.saida}"
    )


if __name__ == "__main__":
    main()
