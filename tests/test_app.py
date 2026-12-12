"""Teste de fumaça do app Streamlit: roda as quatro abas com os artefatos de models/."""

from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
ARTEFATOS = ["preprocessador_bitcoinheist.joblib", "classificacao_ransomware.joblib"]

pytestmark = pytest.mark.skipif(
    not all((RAIZ / "models" / a).exists() for a in ARTEFATOS),
    reason="models/ sem os artefatos: rode os notebooks 03 e 04-1 (RAPIDO = False)",
)


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(RAIZ / "src" / "deployment" / "app.py"), default_timeout=120)


def test_app_abre_sem_erro():
    app = _app().run()
    assert not app.exception
    assert [aba.label for aba in app.tabs] == [
        "Um endereço",
        "Um lote",
        "Monitoramento",
        "O modelo",
    ]


def test_app_classifica_o_formulario_e_o_exemplo():
    app = _app().run()
    app.button[0].click().run()  # envia o formulário com os valores padrão
    assert not app.exception
    assert any(m.label == "P(ransomware)" for m in app.metric)

    app.radio[0].set_value("Exemplo pequeno").run()
    assert not app.exception
    assert any(m.label == "Registros" and m.value == "5" for m in app.metric)


@pytest.mark.skipif(
    not (RAIZ / "data" / "processed" / "bitcoinheist_tratado.parquet").exists(),
    reason="sem a base tratada: rode os notebooks 00 a 03",
)
def test_app_lote_de_2018_e_monitoramento():
    app = _app().run()
    app.radio[0].set_value("Amostra de 2018 da base (monitoramento)").run()
    assert not app.exception
    assert any(m.label == "Registros" and m.value == "5.000" for m in app.metric)
    # a aba de monitoramento mostra a tabela de PSI do lote contra o treino
    psi = [df.value for df in app.dataframe if "PSI" in df.value.columns]
    assert psi and set(psi[0]["situação"]) <= {"estável", "atenção", "mudança"}
