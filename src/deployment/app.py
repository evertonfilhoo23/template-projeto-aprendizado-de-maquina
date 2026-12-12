"""Interface Streamlit do classificador de endereços Bitcoin (protótipo do notebook 06).

Usa o mesmo serviço do notebook 06 (`ClassificadorEnderecos`): os registros entram no formato
bruto do BitcoinHeist, sem rótulo, e saem com P(ransomware) e o alarme pelo limiar da política
do notebook 05.

Execute a partir da raiz do repositório, depois de rodar os notebooks 03, 04-1 e 05 no modo
completo (eles gravam os artefatos em `models/`):

    uv run invoke app
    # ou: uv run streamlit run src/deployment/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.deployment.classificador import (
    ARQUIVO_MODELO,
    ARQUIVO_POLITICA,
    ARQUIVO_PREPROCESSADOR,
    COLUNAS_OBRIGATORIAS,
    ClassificadorEnderecos,
)
from src.deployment.monitoramento import (
    indice_estabilidade,
    indice_estabilidade_categorias,
    situacao_psi,
)
from src.formatacao import br, br_pct

RAIZ = Path(__file__).resolve().parents[2]
PASTA_MODELOS = RAIZ / "models"
BASE_TRATADA = RAIZ / "data" / "processed" / "bitcoinheist_tratado.parquet"
ANOS_TREINO = range(2011, 2017)
MEDIDAS = ["length", "weight", "count", "looped", "neighbors", "income_btc"]

EXEMPLO = pd.DataFrame(
    [
        ("1ExemploEnderecoComum", 2018, 10, 0, 1.0, 1, 0, 2, 150_000_000),
        ("1ExemploResgateTipico", 2018, 11, 8, 0.12, 1, 0, 2, 80_000_000),
        ("3ExemploMultisig", 2018, 12, 2, 0.5, 1, 0, 1, 5_000_000_000),
        ("1ExemploMistura", 2018, 13, 144, 30.0, 4000, 3900, 500, 90_000_000_000),
        ("bc1qexemploformatonovo", 2018, 14, 4, 0.3, 1, 0, 1, 60_000_000),
    ],
    columns=COLUNAS_OBRIGATORIAS,
)


# ---------------------------------------------------------------------------
# Carga (em cache: lida uma vez por sessão do servidor)
# ---------------------------------------------------------------------------


def artefatos_faltando() -> list[str]:
    """Artefatos obrigatórios que ainda não existem em `models/`."""
    return [a for a in (ARQUIVO_PREPROCESSADOR, ARQUIVO_MODELO) if not (PASTA_MODELOS / a).exists()]


@st.cache_resource
def carregar_servico() -> ClassificadorEnderecos:
    return ClassificadorEnderecos.carregar(PASTA_MODELOS)


@st.cache_data
def ler_json(nome: str) -> dict | None:
    arquivo = PASTA_MODELOS / nome
    return json.loads(arquivo.read_text(encoding="utf-8")) if arquivo.exists() else None


@st.cache_data
def referencia_treino(n: int = 200_000) -> pd.DataFrame | None:
    """Amostra do treino (2011 a 2016, sem rótulos suspeitos), a referência do PSI."""
    if not BASE_TRATADA.exists():
        return None
    base = pd.read_parquet(
        BASE_TRATADA, columns=["year", "rotulo_suspeito", *MEDIDAS, "tipo_endereco"]
    )
    treino = base[base["year"].isin(ANOS_TREINO) & base["rotulo_suspeito"].eq(0)]
    return treino.sample(min(n, len(treino)), random_state=42).reset_index(drop=True)


@st.cache_data
def amostra_2018(n: int) -> pd.DataFrame | None:
    """Registros brutos de 2018 (monitoramento), sem rótulo, para demonstrar um lote."""
    if not BASE_TRATADA.exists():
        return None
    base = pd.read_parquet(
        BASE_TRATADA, columns=COLUNAS_OBRIGATORIAS, filters=[("year", "==", 2018)]
    )
    return base.sample(min(n, len(base)), random_state=42).reset_index(drop=True)


def classificar(registros: pd.DataFrame, lote: str) -> tuple[pd.DataFrame, dict]:
    """Classifica num serviço novo (sem histórico de outros lotes) e devolve a fila e o resumo."""
    servico = carregar_servico()
    novo = ClassificadorEnderecos(
        servico.preprocessador, servico.modelo, servico.atributos, servico.limiar
    )
    fila = novo.classificar(registros, lote=lote)
    return fila, novo.historico_[-1]


def tabela_psi(fila: pd.DataFrame, registros: pd.DataFrame) -> pd.DataFrame | None:
    """PSI de cada medida (em log1p) e do tipo de endereço, do lote contra o treino."""
    referencia = referencia_treino()
    if referencia is None or len(fila) < 50:
        return None
    atual = registros.assign(income_btc=registros["income"] / 1e8)
    linhas = [
        {
            "variável": v,
            "PSI": indice_estabilidade(np.log1p(referencia[v]), np.log1p(atual[v].astype(float))),
        }
        for v in MEDIDAS
    ]
    linhas.append(
        {
            "variável": "tipo_endereco",
            "PSI": indice_estabilidade_categorias(
                referencia["tipo_endereco"], fila["tipo_endereco"]
            ),
        }
    )
    psi = pd.DataFrame(linhas)
    psi["situação"] = psi["PSI"].map(situacao_psi)
    return psi


def mostrar_fila(fila: pd.DataFrame) -> None:
    exibir = fila.assign(
        data=fila["data"].dt.strftime("%d/%m/%Y"),
        alarme=np.where(fila["alarme"], "ALARME", ""),
    )
    st.dataframe(
        exibir,
        hide_index=True,
        column_config={
            "address": "endereço",
            "income_btc": st.column_config.NumberColumn("income (BTC)", format="%.4f"),
            "tipo_endereco": "tipo",
            "p_ransomware": st.column_config.ProgressColumn(
                "P(ransomware)", min_value=0.0, max_value=1.0, format="%.3f"
            ),
        },
    )


# ---------------------------------------------------------------------------
# Páginas
# ---------------------------------------------------------------------------


def aba_endereco(servico: ClassificadorEnderecos) -> None:
    st.subheader("Classificar um endereço")
    st.caption(
        "Medidas de um endereço Bitcoin em um dia, no formato bruto do BitcoinHeist "
        "(`income` em satoshis)."
    )
    with st.form("endereco"):
        endereco = st.text_input("Endereço", "1ExemploResgateTipico")
        c1, c2 = st.columns(2)
        ano = c1.number_input("Ano", 2009, 2030, 2018)
        dia = c2.number_input("Dia do ano", 1, 366, 100)
        c1, c2, c3 = st.columns(3)
        length = c1.number_input("length (rodadas de mistura)", 0, 144, 8, step=2)
        weight = c2.number_input("weight", 0.0, 10_000.0, 0.12, format="%.4f")
        count = c3.number_input("count", 1, 100_000, 1)
        c1, c2, c3 = st.columns(3)
        looped = c1.number_input("looped", 0, 100_000, 0)
        neighbors = c2.number_input("neighbors", 1, 100_000, 2)
        income_btc = c3.number_input("income (BTC)", 0.0, 1e7, 0.8, format="%.4f")
        enviar = st.form_submit_button("Classificar")
    if not enviar:
        return
    if looped > count:
        st.error("`looped` não pode ser maior que `count` (regra de consistência da base).")
        return
    registro = pd.DataFrame(
        [(endereco, ano, dia, length, weight, count, looped, neighbors, income_btc * 1e8)],
        columns=COLUNAS_OBRIGATORIAS,
    )
    fila, resumo = classificar(registro, "formulário")
    linha = fila.iloc[0]
    c1, c2 = st.columns(2)
    c1.metric("P(ransomware)", br(linha["p_ransomware"], 3))
    c2.metric(
        f"Limiar da política: {br(servico.limiar, 2)}", "ALARME" if linha["alarme"] else "normal"
    )
    if linha["alarme"]:
        st.warning("Este endereço entra na fila de investigação.")
    else:
        st.success("Abaixo do limiar: não entra na fila.")
    if resumo["tipos_endereco_desconhecidos"]:
        st.info(
            "Formato de endereço desconhecido (o treino só tem P2PKH e P2SH): o modelo o trata "
            "como uma linha de zeros no tipo de endereço."
        )
    if resumo["atributos_fora_da_faixa"]:
        fora = ", ".join(resumo["atributos_fora_da_faixa"])
        st.info(f"Valores acima do máximo visto no treino: {fora}.")


def aba_lote() -> None:
    st.subheader("Classificar um lote")
    st.caption(
        "CSV com as colunas " + ", ".join(f"`{c}`" for c in COLUNAS_OBRIGATORIAS) + ". Rótulos que "
        "vierem junto são ignorados."
    )
    origem = st.radio(
        "Origem dos registros",
        ["Enviar um CSV", "Amostra de 2018 da base (monitoramento)", "Exemplo pequeno"],
        horizontal=True,
    )
    registros = None
    if origem == "Enviar um CSV":
        st.download_button(
            "Baixar um CSV de exemplo",
            EXEMPLO.to_csv(index=False).encode("utf-8"),
            "exemplo_enderecos.csv",
            "text/csv",
        )
        arquivo = st.file_uploader("Arquivo CSV", type="csv")
        if arquivo is not None:
            registros = pd.read_csv(arquivo)
    elif origem.startswith("Amostra"):
        n = st.slider("Registros", 500, 20_000, 5_000, step=500)
        registros = amostra_2018(n)
        if registros is None:
            st.error("A base tratada não existe: rode os notebooks 00 a 03.")
    else:
        registros = EXEMPLO

    if registros is None:
        return
    try:
        fila, resumo = classificar(registros, origem)
    except ValueError as erro:
        st.error(f"O arquivo não pôde ser classificado: {erro}")
        return
    st.session_state["ultimo_lote"] = (fila, resumo, registros)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registros", br(resumo["registros"]))
    c2.metric("Em alarme", br(resumo["alarmes"]))
    c3.metric("Fração em alarme", br_pct(resumo["alarmes"] / max(resumo["registros"], 1)))
    c4.metric("Tempo", f"{br(resumo['segundos'] * 1000, 0)} ms")
    st.markdown("**Fila de revisão**, do mais para o menos suspeito:")
    mostrar_fila(fila)
    st.download_button(
        "Baixar a fila (CSV)",
        fila.to_csv(index=False).encode("utf-8"),
        "fila_revisao.csv",
        "text/csv",
    )


def aba_monitoramento() -> None:
    st.subheader("Monitoramento do último lote")
    if "ultimo_lote" not in st.session_state:
        st.info("Classifique um lote na aba anterior para ver o monitoramento.")
        return
    fila, resumo, registros = st.session_state["ultimo_lote"]
    st.markdown(
        f"- **Origem:** {resumo['lote']}\n"
        f"- **Tipos de endereço desconhecidos:** {resumo['tipos_endereco_desconhecidos']}\n"
        f"- **Registros com valores fora da faixa do treino:** "
        f"{resumo['registros_fora_da_faixa_do_treino']}"
        + (
            f" (`{', '.join(resumo['atributos_fora_da_faixa'])}`)"
            if resumo["atributos_fora_da_faixa"]
            else ""
        )
    )
    st.markdown(
        "**PSI** (*Population Stability Index*) de cada variável contra uma amostra do treino: "
        "abaixo de 0,10, estável; de 0,10 a 0,25, atenção; acima de 0,25, mudança."
    )
    psi = tabela_psi(fila, registros)
    if psi is None:
        st.info("O PSI precisa de pelo menos 50 registros e da base tratada em `data/processed/`.")
    else:
        st.dataframe(
            psi,
            hide_index=True,
            column_config={"PSI": st.column_config.NumberColumn(format="%.3f")},
        )
    st.markdown("**Distribuição de P(ransomware) no lote**")
    faixas = pd.cut(fila["p_ransomware"], np.linspace(0, 1, 11), include_lowest=True)
    contagem = faixas.value_counts().sort_index()
    contagem.index = [f"{br(i.left, 1)} a {br(i.right, 1)}" for i in contagem.index]
    st.bar_chart(contagem)


def aba_modelo(servico: ClassificadorEnderecos) -> None:
    st.subheader("O modelo")
    metricas = ler_json("metricas_classificacao.json")
    politica = ler_json(ARQUIVO_POLITICA)
    st.markdown(
        f"- **Modelo:** {metricas['modelo'] if metricas else type(servico.modelo).__name__}\n"
        f"- **Atributos:** {', '.join(f'`{a}`' for a in servico.atributos)}\n"
        f"- **Limiar de alarme:** P(ransomware) ≥ {br(servico.limiar, 2)} "
        + ("(política do notebook 05)" if politica else "(padrão: a política do 05 não existe)")
    )
    if metricas:
        teste = metricas["teste"]
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "PR-AUC no teste (2017)", br(teste["PR-AUC"], 3), help="O acaso é cerca de 0,009."
        )
        c2.metric("Recall (corte padrão)", br(teste["recall (ransomware)"], 2))
        c3.metric("Precisão (corte padrão)", br(teste["precisão (ransomware)"], 3))
    if politica:
        st.markdown(f"**Decisão do notebook 05:** {politica['decisao']}")
        criterios = pd.DataFrame(politica["criterios"].values())
        criterios["atendido"] = np.where(criterios["atendido"], "sim", "não")
        st.dataframe(criterios, hide_index=True)
    st.caption(
        "Limitações: a base limita os white a 1.000 por dia, então a fração em alarme não vale "
        'para a rede real; e white quer dizer "não identificado", não "legítimo".'
    )


def main() -> None:
    """Ponto de entrada da aplicação."""
    st.set_page_config(page_title="Rastreamento de ransomware em Bitcoin", layout="wide")
    st.title("Rastreamento de ransomware em Bitcoin")
    st.caption(
        "Protótipo do classificador do projeto BitcoinHeist (Equipe Perai Perai). A avaliação "
        "decidiu **iterar**: use como demonstração, não como decisão final."
    )
    faltando = artefatos_faltando()
    if faltando:
        st.error(
            f"Faltam artefatos em `models/`: {', '.join(faltando)}. Rode os notebooks 03 e 04-1 "
            "(com `RAPIDO = False`) e, para o limiar, o 05."
        )
        st.stop()
    servico = carregar_servico()
    abas = st.tabs(["Um endereço", "Um lote", "Monitoramento", "O modelo"])
    with abas[0]:
        aba_endereco(servico)
    with abas[1]:
        aba_lote()
    with abas[2]:
        aba_monitoramento()
    with abas[3]:
        aba_modelo(servico)


if __name__ == "__main__":
    main()
