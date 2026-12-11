"""Tarefas do projeto executadas com o invoke.

Liste as tarefas disponíveis com `uv run invoke --list`.
"""

import shutil
import sys
import time
from pathlib import Path

from invoke import task

#: Os notebooks na ordem em que precisam rodar: 02 e 03 geram `data/processed/`, o 04-1 grava
#: em `models/`, o 05 lê o artefato do 04-1 e grava a política, e o 06 lê os três.
NOTEBOOKS = [
    "00-dicionario-dados",
    "01-analise-exploratoria",
    "02-ajustes-dados",
    "03-preparacao",
    "04-1-modelagem-classificacao",
    "04-2-modelagem-regressao",
    "04-3-modelagem-clusterizacao",
    "04-4-modelagem-deteccao-anomalia",
    "05-avaliacao",
    "06-implantacao",
]
#: O `ruff check` olha também os notebooks: é lá que mora a maior parte do código do projeto.
ALVOS_CHECK = "src tests tasks.py notebooks"
#: O `ruff format` **não** inclui os notebooks de propósito. O código das células é material
#: didático, com quebras de linha escolhidas para a leitura, e o formatador as refaria sem
#: ganho nenhum — o que importa (linha de 100 colunas, imports, variáveis não usadas) o
#: `ruff check` já cobra.
ALVOS_FORMAT = "src tests tasks.py"


@task
def lab(c):
    """Abre o JupyterLab."""
    c.run("jupyter lab")


@task
def app(c):
    """Executa a aplicação Streamlit definida em src/deployment/app.py."""
    c.run("streamlit run src/deployment/app.py")


@task
def docs(c):
    """Serve a documentação localmente em http://127.0.0.1:8000."""
    c.run("mkdocs serve")


@task
def build(c):
    """Gera o site estático da documentação no diretório site/.

    Em modo `--strict`: um link quebrado para uma página que não existe derruba a build. Vários
    arquivos de apoio do projeto (o dicionário de dados, em `references/`) ficam **fora** do
    `docs_dir` e por isso não podem ser linkados — eles aparecem nas páginas como caminho, em
    `code span`, não como link.
    """
    c.run("mkdocs build --strict")


@task
def lint(c):
    """Verifica código e notebooks com o ruff (lint e formatação)."""
    c.run(f"ruff check {ALVOS_CHECK}")
    c.run(f"ruff format --check {ALVOS_FORMAT}")


@task
def fmt(c):
    """Formata código e notebooks e aplica as correções automáticas do ruff."""
    c.run(f"ruff format {ALVOS_FORMAT}")
    c.run(f"ruff check --fix {ALVOS_CHECK}")


@task
def test(c):
    """Executa a suíte de testes com o pytest."""
    c.run("pytest")


@task(help={"rapido": "mantém o RAPIDO = True de cada notebook (padrão: troca para False)"})
def executar(c, rapido=False):
    """Executa os notebooks na ordem, do zero, e falha no primeiro que quebrar.

    Sem `--rapido`, cada notebook roda com `RAPIDO = False`: é a execução que vale para o
    relatório, e ela leva **horas** (a seleção de modelos do 04-1 e a escolha de *k* do 04-3 são
    as partes longas). Com `--rapido`, roda em minutos numa amostra, só para conferir que todas
    as células funcionam.

    Os notebooks são executados **em sequência**, nunca em paralelo: eles passam arquivos uns aos
    outros por `data/processed/` e `models/`, e os modelos usam todos os núcleos da máquina — dois
    notebooks ao mesmo tempo disputam CPU e os tempos deixam de significar qualquer coisa.
    """
    pasta = Path("notebooks")
    modo = "RAPIDO = True" if rapido else "RAPIDO = False"
    print(f"{len(NOTEBOOKS)} notebooks, em sequência, com {modo}")

    falhas = []
    for nome in NOTEBOOKS:
        origem = pasta / f"{nome}.ipynb"
        if not origem.exists():
            falhas.append((nome, "notebook não encontrado"))
            print(f"[FALHOU] {nome}: não encontrado")
            continue

        alvo = origem
        if not rapido:
            # Uma cópia com RAPIDO = False, para não deixar o notebook do repositório sujo
            alvo = pasta / f"_executar_{nome}.ipynb"
            texto = origem.read_text(encoding="utf-8")
            alvo.write_text(texto.replace('"RAPIDO = True', '"RAPIDO = False'), encoding="utf-8")

        inicio = time.time()
        resultado = c.run(
            "jupyter nbconvert --to notebook --execute --inplace "
            f'--ExecutePreprocessor.timeout=-1 "{alvo}"',
            warn=True,
            pty=False,
        )
        segundos = time.time() - inicio
        if alvo != origem:
            # A saída executada fica guardada ao lado, para quem quiser conferir os números
            shutil.move(str(alvo), str(pasta / "executados" / f"{nome}.ipynb"))

        if resultado.ok:
            print(f"[ok] {nome} em {segundos / 60:.1f} min")
        else:
            falhas.append((nome, f"código {resultado.return_code}"))
            print(f"[FALHOU] {nome} em {segundos / 60:.1f} min")
            break  # um notebook que falha deixa os seguintes sem os arquivos de que dependem

    if falhas:
        for nome, motivo in falhas:
            print(f"falhou: {nome} ({motivo})")
        sys.exit(1)
    print("todos os notebooks executaram")
