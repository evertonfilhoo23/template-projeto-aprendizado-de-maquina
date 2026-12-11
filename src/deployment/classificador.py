"""Serviço de classificação de endereços Bitcoin em produção (notebook 06).

Recebe linhas brutas, no formato do `BitcoinHeistData.csv` do UCI e **sem a coluna `label`**, e
refaz o caminho do treino, peça por peça:

1. tratamento das linhas (notebook 02, em `src/data/tratamento.py`): `date` a partir de `year`
   e `day`, `income_btc` e a faixa ordinal `income_faixa`;
2. o pré-processador ajustado no treino (notebook 03): `log1p` e `MinMaxScaler` nas seis
   métricas de comportamento;
3. o classificador (notebook 04-1), que devolve P(ransomware) para cada endereço;
4. o limiar da política de alarme (notebook 05), que transforma a probabilidade numa fila.

O `address` **não entra no modelo** — é um identificador, e o dicionário de dados do projeto
proíbe usá-lo como atributo —, mas atravessa o serviço até a saída: sem ele o analista não sabe
o que investigar.

O serviço guarda, entre um lote e outro, a data mais recente já classificada (para avisar de
linhas atrasadas) e quantas vezes cada endereço já apareceu (um endereço que volta em muitas
janelas é um sinal por si), e registra um resumo de cada lote para o monitoramento.

Uma ressalva que o serviço imprime e que precisa acompanhar qualquer uso real: no teste do
notebook 04-1, a **precisão nos 100 primeiros da fila foi zero**. O serviço entrega uma ordem
de revisão, não um veredito, e o limiar padrão existe para ser substituído pela política do
notebook 05, medida no ano mais recente.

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

from src.data.tratamento import METRICAS, ROTULOS, tratar
from src.model.classificacao import probabilidades

#: Classe positiva do modelo do notebook 04-1 (o alvo é `is_ransomware`, com rótulos de texto).
POSITIVA = "ransomware"
LIMIAR_PADRAO = 0.5
COLUNAS_SAIDA = ["address", "date", "year", "day", *METRICAS, "income_btc", "income_faixa"]


class ClassificadorEnderecos:
    """Classifica lotes de endereços Bitcoin (uma linha = um endereço numa janela de 24 h).

    - `preprocessador`: o `ColumnTransformer` do notebook 03, já ajustado;
    - `modelo`: o classificador do notebook 04-1; `atributos`: as colunas que ele espera;
    - `positiva`: o nome da classe de ransomware entre as `classes_` do modelo;
    - `limiar`: P(ransomware) a partir da qual o endereço vira alarme (política do notebook 05).
    """

    def __init__(self, preprocessador, modelo, atributos, positiva=POSITIVA, limiar=LIMIAR_PADRAO):
        self.preprocessador = preprocessador
        self.modelo = modelo
        self.atributos = list(atributos)
        self.limiar = float(limiar)
        self.classes = np.asarray(modelo.classes_).astype(str)
        if positiva not in set(self.classes):
            raise ValueError(f"classe positiva {positiva!r} não está em {list(self.classes)}")
        self.coluna_positiva = int(np.flatnonzero(self.classes == positiva)[0])
        self.entrada = list(preprocessador.feature_names_in_)
        self.ultima_data_: pd.Timestamp | None = None
        self.vistos_: dict[str, int] = {}
        self.historico_: list[dict] = []

    @classmethod
    def carregar(
        cls, pasta_modelos: str | Path = "models", pasta_dados: str | Path = "data/processed"
    ) -> ClassificadorEnderecos:
        """Lê o pré-processador, o modelo e, se existir, a política de alarme do notebook 05."""
        pasta_modelos = Path(pasta_modelos)
        artefato = joblib.load(pasta_modelos / "classificacao_bitcoinheist.joblib")
        politica = pasta_modelos / "politica_alarme.json"
        limiar = LIMIAR_PADRAO
        if politica.exists():
            limiar = json.loads(politica.read_text(encoding="utf-8"))["limiar"]
        return cls(
            preprocessador=joblib.load(pasta_modelos / "preprocessador_bitcoinheist.joblib"),
            modelo=artefato["modelo"],
            atributos=artefato["atributos"],
            positiva=artefato.get("positiva", POSITIVA),
            limiar=limiar,
        )

    def preparar(self, tratados: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Atributos do modelo para cada endereço, e os avisos do que fugiu do treino."""
        entrada = tratados.reindex(columns=self.entrada)
        faltando = [c for c in self.entrada if c not in tratados.columns]
        if faltando:
            raise ValueError(
                f"O pré-processador espera colunas que o lote não tem: {faltando}. "
                "Se entre elas houver `label`, `is_ransomware` ou `conjunto`, o problema está no "
                "notebook 03: ele ajustou o pré-processador na tabela inteira, e o "
                "ColumnTransformer passou a exigir no `transform` tudo o que viu no `fit`. "
                "Ajuste-o só nas colunas de atributo e gere o artefato de novo."
            )
        atributos = self.preprocessador.transform(entrada)[self.atributos]

        # O MinMaxScaler do treino põe tudo em [0, 1]: fora disso é valor maior que o visto no
        # treino. Não é erro — é a rede mudando —, mas o modelo extrapola, e isso tem de aparecer.
        fora_da_faixa = (atributos > 1 + 1e-9) | (atributos < -1e-9)
        avisos = {
            "enderecos_fora_da_faixa_do_treino": int(fora_da_faixa.any(axis=1).sum()),
            "colunas_fora_da_faixa": sorted(fora_da_faixa.columns[fora_da_faixa.any()]),
            "income_faixa_vazia": int(tratados["income_faixa"].isna().sum()),
            "data_mais_antiga": str(tratados["date"].min().date()),
            "data_mais_recente": str(tratados["date"].max().date()),
        }
        return atributos, avisos

    def classificar(self, bruto: pd.DataFrame, lote=None) -> pd.DataFrame:
        """Classifica um lote: uma linha por endereço, do mais suspeito para o menos.

        A coluna `label`, se vier, é descartada antes de qualquer conta: em produção ninguém a
        conhece, e deixá-la passar seria a forma mais fácil de vazar a resposta para dentro do
        serviço sem ninguém notar.
        """
        inicio = time.perf_counter()
        sem_rotulo = bruto.drop(columns=[c for c in ROTULOS if c in bruto.columns])
        tratados = tratar(sem_rotulo, com_rotulo=False)
        X, avisos = self.preparar(tratados)
        proba = probabilidades(self.modelo, X)
        p_ransomware = proba[:, self.coluna_positiva]

        atrasados = 0
        if self.ultima_data_ is not None:
            atrasados = int((tratados["date"] < self.ultima_data_).sum())

        saida = tratados.reindex(columns=[c for c in COLUNAS_SAIDA if c in tratados.columns])
        saida["p_ransomware"] = p_ransomware
        saida["alarme"] = saida["p_ransomware"] >= self.limiar
        saida["ja_visto_em_lotes_anteriores"] = (
            tratados["address"].astype(str).map(self.vistos_).fillna(0).astype(int)
            if "address" in tratados.columns
            else 0
        )

        # Estado para o próximo lote
        self.ultima_data_ = max(tratados["date"].max(), self.ultima_data_ or tratados["date"].max())
        if "address" in tratados.columns:
            for endereco, vezes in tratados["address"].astype(str).value_counts().items():
                self.vistos_[endereco] = self.vistos_.get(endereco, 0) + int(vezes)

        self.historico_.append(
            {
                "lote": lote if lote is not None else len(self.historico_),
                "enderecos": len(saida),
                "alarmes": int(saida["alarme"].sum()),
                "p_mediana": float(np.median(p_ransomware)),
                "segundos": time.perf_counter() - inicio,
                "linhas_atrasadas": atrasados,
                **avisos,
            }
        )
        return saida.sort_values("p_ransomware", ascending=False, ignore_index=True)

    def monitoramento(self) -> pd.DataFrame:
        """Um resumo por lote classificado: volume, alarmes, tempo e avisos."""
        return pd.DataFrame(self.historico_)


def main(argv=None) -> None:
    """Classifica um CSV de endereços brutos e grava a fila de revisão em outro CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("entrada", help="CSV no formato do BitcoinHeistData.csv, sem `label`")
    parser.add_argument("saida", help="CSV de saída: uma linha por endereço, ordenada pelo risco")
    parser.add_argument("--modelos", default="models", help="pasta dos modelos")
    parser.add_argument("--dados", default="data/processed", help="pasta do escala.csv")
    args = parser.parse_args(argv)

    servico = ClassificadorEnderecos.carregar(args.modelos, args.dados)
    fila = servico.classificar(pd.read_csv(args.entrada))
    fila.to_csv(args.saida, index=False)
    print(f"{len(fila)} endereços, {int(fila['alarme'].sum())} em alarme -> {args.saida}")
    print("a saída é uma ordem de revisão, não um veredito: veja a ressalva no topo do módulo")
    neutros = ("lote", "enderecos", "alarmes", "p_mediana", "segundos")
    for aviso, valor in servico.historico_[-1].items():
        if aviso not in neutros and valor:
            print(f"aviso: {aviso} = {valor}")


if __name__ == "__main__":
    main()
