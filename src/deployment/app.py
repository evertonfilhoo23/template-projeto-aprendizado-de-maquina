"""Tela da fila de revisão: o lado humano do serviço em lotes do notebook 06.

O serviço de `src/deployment/classificador.py` devolve uma fila ordenada por P(ransomware).
Esta página existe para que alguém possa **olhar essa fila** sem abrir um notebook: ela carrega
os artefatos de `models/`, classifica um CSV de endereços brutos e mostra o resultado, junto com
os avisos de monitoramento do lote.

Execute com `uv run invoke app` ou `uv run streamlit run src/deployment/app.py`.

A ressalva do serviço vale aqui com mais força ainda, porque aqui há uma pessoa lendo: **a fila
é uma ordem de revisão, não um veredito**. A página mostra isso em letras grandes de propósito,
e lê a precisão no topo da fila do próprio `models/metricas_classificacao.json`, em vez de
repetir um número escrito à mão — uma tela que esconde o próprio limite é pior que não ter tela.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.deployment.classificador import ClassificadorEnderecos

PASTA_MODELOS = Path("models")
COLUNAS_ESPERADAS = [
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


def precisao_medida_no_topo() -> str:
    """O que o notebook 04-1 mediu no teste, lido do artefato em vez de escrito à mão.

    Se o artefato não estiver lá, a frase diz isso: nenhum número aqui é inventado.
    """
    arquivo = PASTA_MODELOS / "metricas_classificacao.json"
    if not arquivo.exists():
        return "O desempenho desta fila ainda não foi medido neste repositório."
    fila = json.loads(arquivo.read_text(encoding="utf-8")).get("fila_revisao", {})
    precisao = next((v for k, v in fila.items() if "precis" in k), None)
    recall = next((v for k, v in fila.items() if "recall" in k), None)
    if precisao is None or recall is None:
        return "O desempenho desta fila ainda não foi medido neste repositório."
    pct = f"{100 * precisao:.2f}".replace(".", ",")
    rec = f"{100 * recall:.1f}".replace(".", ",")
    return (
        f"No teste do notebook 04-1, **{pct}% dos endereços marcados eram realmente ransomware**, "
        f"e a marcação alcançou {rec}% das campanhas conhecidas."
    )


@st.cache_resource
def carregar_servico(pasta: str):
    """Carrega o serviço uma vez por sessão: os artefatos são grandes."""
    return ClassificadorEnderecos.carregar(pasta)


def main() -> None:
    """Ponto de entrada da aplicação."""
    st.set_page_config(page_title="Fila de revisão de endereços", layout="wide")
    st.title("Fila de revisão de endereços Bitcoin")
    st.warning(
        "**A fila é uma ordem de revisão, não um veredito.** "
        + precisao_medida_no_topo()
        + " Um endereço no topo é um endereço a olhar antes dos outros, nada mais. Os rótulos "
        "`white` da base são ruidosos, então a precisão medida é um piso — mas nenhum número "
        "aqui autoriza uma decisão automática."
    )

    if not (PASTA_MODELOS / "classificacao_bitcoinheist.joblib").exists():
        st.error(
            f"Não há artefatos em `{PASTA_MODELOS}/`. Execute os notebooks na ordem — "
            "`uv run invoke executar --rapido` basta para ver a tela funcionando."
        )
        return

    try:
        servico = carregar_servico(str(PASTA_MODELOS))
    except (OSError, KeyError, ValueError) as erro:
        st.error(f"Não foi possível carregar o serviço: {erro}")
        return

    politica = PASTA_MODELOS / "politica_alarme.json"
    col1, col2 = st.columns(2)
    col1.metric("Limiar de alarme", f"{servico.limiar:.6f}".replace(".", ","))
    col2.metric(
        "Origem do limiar",
        "política do notebook 05" if politica.exists() else "padrão (0,5), sem política medida",
    )
    if not politica.exists():
        st.info(
            "`models/politica_alarme.json` não existe, então o limiar é o padrão de 0,5, que não "
            "foi medido contra nenhuma capacidade de revisão. Execute o notebook 05 para gerá-lo."
        )

    arquivo = st.file_uploader(
        "CSV no formato do `BitcoinHeistData.csv`, **sem a coluna `label`**", type="csv"
    )
    if arquivo is None:
        st.caption(f"Colunas esperadas: {', '.join(COLUNAS_ESPERADAS)}.")
        return

    bruto = pd.read_csv(arquivo)
    faltando = [c for c in COLUNAS_ESPERADAS if c not in bruto.columns]
    if faltando:
        st.error(f"O CSV não tem as colunas {faltando}.")
        return
    if "label" in bruto.columns:
        st.info(
            "O CSV veio com `label`. O serviço a descarta antes de qualquer conta — em produção "
            "ninguém a conhece —, mas vale saber que ela estava aí."
        )

    fila = servico.classificar(bruto)
    quantos = st.slider("Quantos endereços mostrar", 10, min(500, len(fila)), min(100, len(fila)))

    c1, c2, c3 = st.columns(3)
    c1.metric("Endereços no lote", f"{len(fila):,}".replace(",", "."))
    c2.metric("Em alarme", f"{int(fila['alarme'].sum()):,}".replace(",", "."))
    c3.metric("P(ransomware) mediana", f"{fila['p_ransomware'].median():.4f}".replace(".", ","))

    st.subheader(f"Os {quantos} primeiros da fila")
    st.dataframe(fila.head(quantos), width="stretch", hide_index=True)
    st.download_button(
        "Baixar a fila inteira (CSV)",
        fila.to_csv(index=False).encode("utf-8"),
        file_name="fila_revisao.csv",
        mime="text/csv",
    )

    st.subheader("Monitoramento do lote")
    st.caption(
        "Endereços fora da faixa do treino são endereços com métricas maiores que tudo o que o "
        "modelo viu: não é erro, é a rede mudando, e é o primeiro sinal de que vale retreinar."
    )
    st.dataframe(servico.monitoramento(), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
