"""Download do BitcoinHeist Ransomware Address Dataset para data/raw/.

Baixa o pacote publicado pelo UCI Machine Learning Repository (ID 526), extrai o CSV e grava
em data/raw/BitcoinHeistData.csv, conferindo as dimensões esperadas e o domínio das colunas.

A base é **imutável**: só este script grava em data/raw/. Qualquer transformação lê de raw/ e
grava em data/processed/ (ver notebook 02).

Fonte (dados sob licença CC BY 4.0):
- UCI: https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset
- Artigo: Akcora, Li, Gel, Kantarcioglu. "BitcoinHeist: Topological Data Analysis for
  Ransomware Prediction on the Bitcoin Blockchain" (IJCAI 2020).

Grão: um endereço Bitcoin por janela de 24 horas. 2.916.697 linhas × 10 colunas (~225 MB).
As colunas vêm em inglês e **não são traduzidas**: os nomes originais (`length`, `weight`,
`count`, `looped`, `neighbors`, `income`, `label`) são os que o dicionário de dados em
`references/dicionario-dados.md` e todos os notebooks usam.

Uso:
    uv run python -m src.data.download            # baixa só se o arquivo não existir
    uv run python -m src.data.download --force    # baixa e grava de novo
"""

from __future__ import annotations

import argparse
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

URL_BITCOINHEIST = (
    "https://archive.ics.uci.edu/static/public/526/bitcoinheistransomwareaddressdataset.zip"
)
ARQUIVO = "BitcoinHeistData.csv"

COLUNAS = [
    "address",
    "year",
    "day",
    "length",
    "weight",
    "count",
    "looped",
    "neighbors",
    "income",
    "label",
]
LINHAS_ESPERADAS = 2_916_697
BRANCO = "white"


BLOCO = 1 << 20  # 1 MiB por leitura
TENTATIVAS = 5


def baixar_para(url: str, destino: Path) -> Path:
    """Baixa `url` em blocos para `destino`, retomando de onde parou se a conexão cair.

    O servidor do UCI serve o pacote com *chunked transfer encoding*, e lê-lo num só
    `resp.read()` falha com `IncompleteRead` na metade do arquivo. Em blocos, e com retomada
    por `Range`, o download de 116 MB completa.
    """
    print(f"[..] baixando {url}")
    for tentativa in range(1, TENTATIVAS + 1):
        baixado = destino.stat().st_size if destino.exists() else 0
        cabecalhos = {"User-Agent": "python-urllib"}
        if baixado:
            cabecalhos["Range"] = f"bytes={baixado}-"
        try:
            req = urllib.request.Request(url, headers=cabecalhos)
            with urllib.request.urlopen(req) as resp, destino.open("ab" if baixado else "wb") as f:
                shutil.copyfileobj(resp, f, BLOCO)
            if zipfile.is_zipfile(destino):
                print(f"[ok] {destino.stat().st_size / 1e6:.1f} MB baixados")
                return destino
            raise RuntimeError("o arquivo baixado não é um zip válido")
        except (urllib.error.URLError, OSError, RuntimeError) as erro:
            agora = destino.stat().st_size if destino.exists() else 0
            print(f"[!!] tentativa {tentativa}/{TENTATIVAS} parou em {agora / 1e6:.1f} MB: {erro}")
            if tentativa == TENTATIVAS:
                raise
            if agora <= baixado:  # não avançou nada: começa do zero
                destino.unlink(missing_ok=True)
    raise RuntimeError("download não completou")  # pragma: no cover


def extrair_csv(pacote_zip: Path) -> pd.DataFrame:
    """Lê o único CSV do pacote do UCI."""
    with zipfile.ZipFile(pacote_zip) as pacote:
        nomes = [n for n in pacote.namelist() if n.lower().endswith(".csv")]
        if len(nomes) != 1:
            raise RuntimeError(f"Esperava um CSV no pacote, encontrei {nomes}.")
        print(f"[..] lendo {nomes[0]}")
        with pacote.open(nomes[0]) as csv:
            return pd.read_csv(csv)


def conferir(df: pd.DataFrame) -> None:
    """Confere o que o dicionário de dados promete; falha alto se a fonte mudar.

    O projeto inteiro depende dessas garantias: a divisão temporal usa `year` e `day`, e a
    modelagem supõe as métricas não negativas e o rótulo `white` para o que não é ransomware.
    """
    if list(df.columns) != COLUNAS:
        raise RuntimeError(f"Colunas inesperadas: {list(df.columns)}")
    if len(df) != LINHAS_ESPERADAS:
        print(f"[!!] {len(df):,} linhas, esperava {LINHAS_ESPERADAS:,}: a fonte pode ter mudado")
    if df.isna().any().any():
        colunas = df.columns[df.isna().any()].tolist()
        raise RuntimeError(f"Valores ausentes em {colunas}; a base original não tem nenhum.")
    if not df["day"].between(1, 366).all():
        raise RuntimeError("`day` fora do domínio de 1 a 366.")
    for coluna in ["length", "weight", "count", "looped", "neighbors", "income"]:
        if (df[coluna] < 0).any():
            raise RuntimeError(f"`{coluna}` tem valor negativo.")
    if BRANCO not in set(df["label"].unique()):
        raise RuntimeError(f"O rótulo {BRANCO!r} não aparece em `label`.")

    familias = df.loc[df["label"].ne(BRANCO), "label"].nunique()
    ransomware = int(df["label"].ne(BRANCO).sum())
    print(
        f"[ok] {len(df):,} linhas × {df.shape[1]} colunas | "
        f"{df['year'].min()}–{df['year'].max()} | "
        f"{ransomware:,} de ransomware ({ransomware / len(df):.2%}) em {familias} famílias"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="baixa e grava de novo")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    destino = RAW_DIR / ARQUIVO

    if not args.force and destino.exists():
        print(f"[ok] {destino.name} já existe, pulando (use --force para refazer)")
        return

    pacote = RAW_DIR / "bitcoinheist.zip.parcial"
    try:
        df = extrair_csv(baixar_para(URL_BITCOINHEIST, pacote))
        conferir(df)
        df.to_csv(destino, index=False)
        print(f"[ok] gravado em {destino}")
    finally:
        pacote.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
