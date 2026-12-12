import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder

from src.deployment.classificador import ClassificadorEnderecos, main, tratar_registros

ATRIBUTOS = ["count", "income_btc", "length", "tipo_endereco_P2PKH", "tipo_endereco_P2SH"]


def _registros(n=40, seed=0):
    rng = np.random.RandomState(seed)
    return pd.DataFrame(
        {
            "address": rng.choice(["1abc", "3def"], n),
            "year": 2016,
            "day": rng.randint(1, 366, n),
            "length": rng.randint(0, 145, n),
            "weight": rng.random_sample(n),
            "count": rng.randint(1, 50, n),
            "looped": 0,
            "neighbors": rng.randint(1, 5, n),
            "income": rng.randint(30_000_000, 10_000_000_000, n),
        }
    )


@pytest.fixture
def pasta_modelos(tmp_path):
    treino = tratar_registros(_registros())
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    preprocessador = ColumnTransformer(
        [
            (
                "cauda",
                Pipeline([("log", log), ("escala", MinMaxScaler())]),
                ["count", "income_btc"],
            ),
            ("limitada", MinMaxScaler(), ["length"]),
            (
                "nominal",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["tipo_endereco"],
            ),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    X = preprocessador.fit_transform(treino)[ATRIBUTOS]
    y = (treino["income_btc"] > treino["income_btc"].median()).astype(int)
    modelo = LogisticRegression().fit(X, y)
    joblib.dump(preprocessador, tmp_path / "preprocessador_bitcoinheist.joblib")
    joblib.dump(
        {"modelo": modelo, "atributos": ATRIBUTOS}, tmp_path / "classificacao_ransomware.joblib"
    )
    return tmp_path


def test_tratar_registros_deriva_as_colunas_do_notebook_02():
    tratados = tratar_registros(_registros(3).assign(label="white"))
    assert "label" not in tratados.columns
    assert np.allclose(tratados["income_btc"], tratados["income"] / 1e8)
    assert set(tratados["tipo_endereco"]) <= {"P2PKH", "P2SH"}
    assert tratados["data"].dt.year.eq(2016).all()


def test_tratar_registros_recusa_colunas_ausentes_e_negativos():
    with pytest.raises(ValueError):
        tratar_registros(_registros(3).drop(columns="income"))
    with pytest.raises(ValueError):
        tratar_registros(_registros(3).assign(count=-1))


def test_classificar_ordena_e_registra_o_lote(pasta_modelos):
    servico = ClassificadorEnderecos.carregar(pasta_modelos)
    assert servico.limiar == 0.5  # sem política gravada, o limiar padrão
    novos = _registros(5, seed=1)
    novos.loc[0, "address"] = "bc1qnovo"  # formato que o treino não viu
    novos.loc[1, "count"] = 10_000  # muito acima do máximo do treino
    fila = servico.classificar(novos, lote="teste")
    assert len(fila) == 5
    assert fila["p_ransomware"].is_monotonic_decreasing
    assert (fila["alarme"] == (fila["p_ransomware"] >= 0.5)).all()
    lote = servico.monitoramento().iloc[0]
    assert lote["lote"] == "teste"
    assert lote["tipos_endereco_desconhecidos"] == 1
    assert lote["registros_fora_da_faixa_do_treino"] >= 1
    assert "count" in lote["atributos_fora_da_faixa"]


def test_carregar_le_o_limiar_da_politica(pasta_modelos):
    (pasta_modelos / "politica_alarme.json").write_text(json.dumps({"limiar_p_ransomware": 0.8}))
    assert ClassificadorEnderecos.carregar(pasta_modelos).limiar == 0.8


def test_linha_de_comando(pasta_modelos, tmp_path):
    _registros(4, seed=2).to_csv(tmp_path / "entrada.csv", index=False)
    main(
        [
            str(tmp_path / "entrada.csv"),
            str(tmp_path / "saida.csv"),
            "--modelos",
            str(pasta_modelos),
        ]
    )
    saida = pd.read_csv(tmp_path / "saida.csv")
    assert len(saida) == 4
    assert {"p_ransomware", "alarme"} <= set(saida.columns)
