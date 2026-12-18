# Rastreamento de Ransomware em Criptoativos (BitcoinHeist)

Projeto da disciplina de **Aprendizado de Máquina** (Especialização em Segurança Cibernética com foco em DevOps — UNIFOR), desenvolvido pela **Equipe Perai Perai** sobre o **Tema 08 — Ransomware e rastreamento de criptoativos**.

O projeto aplica a metodologia **CRISP-DM** sobre dados reais de transações Bitcoin (**BitcoinHeist Ransomware Address Dataset**, UCI ID 526) para detectar endereços ligados a ransomware, identificar perfis semelhantes entre famílias e mapear seus períodos históricos de atividade (2011–2018).

## Objetivos e resultados-chave

- **Detectar endereços de ransomware (supervisionado)**
  - Divisão estritamente temporal: treino de 2011 a 2016, teste em 2017 e monitoramento em
    2018, sem embaralhar e sem a coluna `address`.
  - 15 classificadores comparados com validação em janela crescente por ano, avaliados por
    **PR-AUC** e **recall** da classe ransomware.
  - Resultado: o melhor (KNN) ordena os endereços cerca de 2,7 vezes melhor que o acaso no teste
    (PR-AUC de 0,025 contra 0,009), abaixo das metas de negócio. Decisão: **iterar**.
  - Por família (dado que é ransomware), com divisão por endereço: F1-macro de 0,455 contra
    0,054 do classificador trivial.
- **Agrupar endereços e detectar anomalias sem rótulos (não supervisionado)**
  - Rótulos fora do ajuste, `log1p` + escalonamento, 12 algoritmos de agrupamento e 7
    detectores de anomalia, validados depois com os rótulos.
  - Resultado: três perfis de movimentação de moedas, que não reproduzem as famílias; o
    ransomware não aparece como anomalia nessas medidas.
- **Comparar as famílias entre si (agrupamento hierárquico)**
  - Resultado: Cerber e CryptXXX são as mais parecidas, seguidas de CryptoWall e CryptoLocker.
    Cada dupla é da mesma época, o que pode explicar parte da semelhança.
- **Mapear a atividade temporal das famílias (análise exploratória)**
  - Data real (`year` + `day`), período de atividade de cada família, distribuições em escala
    log e limitações da base (`white` limitado a 1.000 por dia, rótulo ruidoso).

Detalhes na documentação: [Modelagem](docs/modelagem.md) e [Avaliação](docs/avaliacao.md).

## Conteúdo

- `data/raw/BitcoinHeistData.csv`: base bruta imutável (2.916.697 registros × 10 colunas).
- `references/dicionario-dados.md`: dicionário das variáveis originais e derivadas.
- `notebooks/`: a sequência do CRISP-DM, para executar em ordem:
  - `00-dicionario-dados.ipynb`: descrição de cada coluna e escalas ordinais;
  - `01-analise-exploratoria.ipynb`: análise exploratória em oito etapas;
  - `02-ajustes-dados.ipynb`: correções da base e variáveis derivadas (base tratada);
  - `03-preparacao.ipynb`: papel das colunas, divisão no tempo e escalonamento (base preparada);
  - `04-1-modelagem-classificacao.ipynb`: classificação ransomware × `white` e por família;
  - `04-2-modelagem-regressao.ipynb`: regressão do valor recebido (`income_btc`);
  - `04-3-modelagem-clusterizacao.ipynb`: agrupamento dos endereços;
  - `04-4-modelagem-deteccao-anomalia.ipynb`: detecção de anomalias;
  - `04-5-familias-parecidas.ipynb`: que famílias se comportam de forma parecida;
  - `05-avaliacao.ipynb`: critérios de sucesso, incerteza e política de alarme;
  - `06-implantacao.ipynb`: o classificador como serviço, aplicado a 2018;
  - `arquivo/`: a sequência anterior de notebooks, só para consulta.
- `src/`: regras de dados (`data/`), peças da modelagem (`model/`) e o serviço de implantação
  (`deployment/`), com testes em `tests/`.
- `docs/`: documentação do projeto publicada com MkDocs Material; a apresentação de fechamento
  está em `docs/apresentacoes/apresentacao-final.pptx`.

Os notebooks de modelagem têm um modo rápido (`RAPIDO = True`), que roda em poucos minutos para
conferir as células. Os resultados da documentação vêm da execução completa (`RAPIDO = False`).

As pastas `data/processed/` e `models/` e a maior parte das figuras e tabelas da análise
exploratória não são versionadas: executar os notebooks de `00` a `06`, em ordem, recria tudo. As
figuras usadas na documentação são versionadas.

## Utilização

Este projeto utiliza o [`uv`](https://docs.astral.sh/uv/) para gerenciar a versão do Python (`.python-version`) e todas as dependências (`pyproject.toml` e `uv.lock`).

### Dados

A base não é versionada. Baixe o ZIP do
[BitcoinHeist Ransomware Address Dataset](https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset)
(UCI, licença CC BY 4.0) e extraia o `BitcoinHeistData.csv` em `data/raw/`.

### Reproduzir os resultados

1. `uv sync`, para instalar as dependências;
2. execute os notebooks em ordem: `00`, `01`, `02`, `03`, `04-1` a `04-5`, `05` e `06`. Nos de
   modelagem, use `RAPIDO = False` para a execução completa (a do `04-1` leva cerca de 12
   minutos; a sequência inteira, cerca de 35);
3. com os modelos gravados em `models/`, a interface web (`uv run invoke app`) e a documentação
   (`uv run invoke docs`) ficam completas.

### Comandos

```bash
# Criar o ambiente virtual e instalar todas as dependências
uv sync

# Listar as tarefas disponíveis do projeto
uv run invoke --list

# Abrir o JupyterLab para executar os notebooks
uv run invoke lab

# Abrir a interface web do classificador (depois de rodar os notebooks)
uv run invoke app

# Rodar os testes
uv run invoke test

# Subir a documentação MkDocs localmente
uv run invoke docs
```

## Desenvolvedores

**Equipe Perai Perai**, Especialização em Segurança Cibernética e DevOps (UNIFOR):

- **Hitalo Arruda**: ajustes de dados e preparação
- **Matheus Saraiva**: dicionário de dados e análise exploratória
- **Francisco Everton**: modelagem
- **Luiz Eduardo**: avaliação
- **Ygor Rodrigues**: implantação
