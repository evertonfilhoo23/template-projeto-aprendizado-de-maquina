"""Testes da tela da fila de revisão (`src/deployment/app.py`).

O que importa aqui não é o layout: é a promessa de que **nenhum número da tela é escrito à
mão**. A frase de ressalva lê o `metricas_classificacao.json`, e quando ele não existe ela tem
de dizer que a medida não existe — e não inventar um valor nem quebrar.
"""

import json

import pytest

from src.deployment import app


@pytest.fixture
def metricas(tmp_path, monkeypatch):
    """Aponta a tela para uma pasta de modelos de mentira, controlada pelo teste."""

    def escrever(conteudo):
        (tmp_path / "metricas_classificacao.json").write_text(
            json.dumps(conteudo, ensure_ascii=False), encoding="utf-8"
        )

    monkeypatch.setattr(app, "PASTA_MODELOS", tmp_path)
    return escrever


def test_le_os_numeros_do_artefato(metricas):
    metricas({"fila_revisao": {"precisão (ransomware)": 0.0070, "recall (ransomware)": 0.6389}})
    frase = app.precisao_medida_no_topo()
    # Porcentagem com vírgula decimal, como o resto do projeto
    assert "0,70%" in frase
    assert "63,9%" in frase


def test_sem_artefato_diz_que_nao_foi_medido(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "PASTA_MODELOS", tmp_path / "nao-existe")
    assert "ainda não foi medido" in app.precisao_medida_no_topo()


def test_artefato_sem_as_metricas_nao_inventa_numero(metricas):
    metricas({"fila_revisao": {"registros de ransomware no teste": 0.005}})
    frase = app.precisao_medida_no_topo()
    assert "ainda não foi medido" in frase
    assert "%" not in frase


def test_colunas_esperadas_nao_incluem_o_rotulo():
    """A tela pede o formato bruto do UCI, e `label` não faz parte do que produção conhece."""
    assert "label" not in app.COLUNAS_ESPERADAS
    assert "address" in app.COLUNAS_ESPERADAS
