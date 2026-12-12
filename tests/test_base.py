import json

import numpy as np
import pandas as pd
import pytest

from src.model.base import carregar_base_preparada, colunas_atributos, divisoes_validacao


def _base():
    return pd.DataFrame(
        {
            "address": ["x", "y", "z"],
            "year": [2015, 2016, 2017],
            "conjunto": ["treino", "treino", "teste"],
            "endereco_no_treino": [0, 0, 1],
            "count": [0.1, 0.2, 0.3],
            "length": [0.5, 0.5, 0.1],
            "familia": ["white", "Locky", "Cerber"],
            "familia_grupo": ["white", "Locky", "Cerber"],
            "ransomware": [0, 1, 1],
        }
    )


def test_colunas_atributos_ficam_entre_endereco_no_treino_e_familia():
    assert colunas_atributos(_base()) == ["count", "length"]


def test_colunas_atributos_sem_atributos_falha():
    with pytest.raises(ValueError):
        colunas_atributos(_base().drop(columns=["count", "length"]))


def _gravar(pasta, base, teste):
    base.to_parquet(pasta / "bitcoinheist_preparado.parquet", index=False)
    split = {"treino": [2015, 2016], "teste": teste, "monitoramento": [2018]}
    (pasta / "split_temporal.json").write_text(json.dumps(split), encoding="utf-8")


def test_carregar_base_confere_o_split_e_tira_o_endereco(tmp_path):
    _gravar(tmp_path, _base(), [2017])
    base = carregar_base_preparada(tmp_path)
    assert len(base) == 3
    assert "address" not in base.columns
    assert "address" in carregar_base_preparada(tmp_path, com_endereco=True).columns


def test_carregar_base_filtra_conjuntos(tmp_path):
    _gravar(tmp_path, _base(), [2017])
    base = carregar_base_preparada(tmp_path, conjuntos=["teste"])
    assert base["conjunto"].tolist() == ["teste"]


def test_carregar_base_com_split_divergente_falha(tmp_path):
    _gravar(tmp_path, _base(), [2016])
    with pytest.raises(ValueError):
        carregar_base_preparada(tmp_path)


def test_divisoes_validacao_janela_crescente_nao_ve_o_futuro():
    anos = np.array([2013, 2014, 2014, 2015, 2015, 2016])
    rodadas = divisoes_validacao(anos, [2015, 2016])
    assert [a.tolist() for a, _ in rodadas] == [[0, 1, 2], [0, 1, 2, 3, 4]]
    assert [v.tolist() for _, v in rodadas] == [[3, 4], [5]]


def test_divisoes_validacao_respeita_as_mascaras_e_o_kfold():
    grupos = np.array([0, 0, 1, 1, 2, 2])
    no_ajuste = np.array([True, False, True, False, True, False])
    na_validacao = ~no_ajuste
    rodadas = divisoes_validacao(grupos, [1], no_ajuste, na_validacao, so_passado=False)
    ajuste, validacao = rodadas[0]
    assert ajuste.tolist() == [0, 4]
    assert validacao.tolist() == [3]


def test_divisoes_validacao_sem_linhas_falha():
    with pytest.raises(ValueError):
        divisoes_validacao(np.array([2015, 2016]), [2015])


def test_grade_rapida_fica_com_a_primeira_combinacao():
    from src.model.base import grade_rapida, n_combinacoes

    grade = {"a": [1, 2, 3], "b": ["x", "y"]}
    assert grade_rapida(grade) == {"a": [1], "b": ["x"]}
    assert grade_rapida([grade, {"c": [0]}]) == [{"a": [1], "b": ["x"]}]
    assert grade_rapida(None) is None
    assert n_combinacoes(grade) == 6
    assert n_combinacoes([grade, {"c": [0, 1]}]) == 8


def test_amostra_rapida_mantem_todos_os_grupos():
    from src.model.base import amostra_rapida

    df = pd.DataFrame({"g": ["a"] * 100 + ["raro"], "v": range(101)})
    amostra = amostra_rapida(df, "g", 0.1, random_state=0)
    assert (amostra["g"] == "a").sum() == 10
    assert (amostra["g"] == "raro").sum() == 1
    assert amostra.index.is_monotonic_increasing


def test_treino_em_amostra_limita_e_preserva_classes_raras():
    import numpy as np
    from sklearn.base import is_classifier
    from sklearn.tree import DecisionTreeClassifier

    from src.model.base import TreinoEmAmostra

    X = np.arange(1010).reshape(-1, 1)
    y = np.array(["comum"] * 1000 + ["rara"] * 10)
    modelo = TreinoEmAmostra(DecisionTreeClassifier(), n_max=100, random_state=0).fit(X, y)
    assert is_classifier(modelo)
    assert modelo.n_treino_ == 60  # 50 da classe comum (teto por classe) + as 10 raras
    assert list(modelo.classes_) == ["comum", "rara"]
    assert modelo.predict_proba(X).shape == (1010, 2)
