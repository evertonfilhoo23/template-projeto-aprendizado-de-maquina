# Rastreamento de Ransomware em Criptoativos (BitcoinHeist)

Projeto da disciplina de **Aprendizado de Máquina** (Especialização em Segurança Cibernética com foco em DevOps — UNIFOR), desenvolvido pela **Equipe Perai Perai** sobre o **Tema 08 — Ransomware e rastreamento de criptoativos**.

O projeto aplica a metodologia **CRISP-DM** sobre dados reais de transações Bitcoin (**BitcoinHeist Ransomware Address Dataset**, UCI ID 526) para detectar endereços ligados a ransomware, identificar perfis semelhantes entre famílias e mapear seus períodos históricos de atividade. A base cobre de **1º de janeiro de 2011 a 26 de novembro de 2018** — o artigo original fala em 2009, mas o arquivo publicado começa em 2011.

## Objetivos e resultados-chave

- **Detectar endereços e famílias de ransomware (Supervisionado)**
  - Divisão estritamente temporal (`year` ≤ 2016 para treino, > 2016 para teste), sem embaralhamento e sem a coluna `address`.
  - Validação **progressiva** (*walk-forward*): cada rodada treina nos anos anteriores e valida no ano seguinte. Comparação por **PR-AUC** e **recall** da classe positiva, nunca por acurácia.
- **Agrupar famílias e identificar anomalias sem rótulos (Não Supervisionado)**
  - `label` e `is_ransomware` fora da modelagem, voltando apenas na avaliação *a posteriori*; 12 algoritmos de agrupamento e 7 detectores de anomalia, cada um contra baselines de uma coluna.
- **Prever o volume diário de endereços de ransomware (Série temporal)**
  - Grade diária completa, defasagens sem vazamento e comparação obrigatória com a **persistência** (o palpite ingênuo "amanhã é igual a hoje").
- **Mapear a atividade temporal e o perfil das famílias (EDA)**
  - Data calendário real (`year` + `day`), distribuições em escala logarítmica e limitações metodológicas documentadas.

### O que os resultados mostraram

Os números completos estão nos notebooks e em `models/*.json`; o resumo honesto é:

- a **classificação** fica bem acima do acaso em PR-AUC e, no mesmo teste, tem **precisão muito baixa no topo da fila de revisão**. O sinal existe, mas é difuso: serve para ordenar o que olhar, não para decidir sozinho;
- a **detecção de anomalias** praticamente não separa nada nesta base: "ser raro" não tem relação com "ser ransomware" em seis métricas agregadas por 24 horas;
- nenhum **regressor** bate a persistência na série diária sob validação progressiva, por causa das mudanças de regime entre anos;
- o **agrupamento** não tem um número natural de grupos: a inércia cai sem cotovelo e as medidas de forma discordam.

Três limitações carregam todos esses números, e estão escritas ao lado deles em cada notebook:

1. o rótulo `white` é **ruidoso** — ele significa "não identificado como ransomware", não "legítimo". Toda precisão medida é um piso;
2. a **rotulagem para em 2018**: o ano tem 3 endereços de ransomware na base inteira, então metade do conjunto de teste não é avaliável;
3. os atributos são **seis resumos de 24 horas**, não o grafo de transações. A pergunta de negócio é sobre campanhas; a granularidade medida é endereço × janela.

## Conteúdo

### Notebooks (um por fase do CRISP-DM)

| Notebook | Fase | O que faz |
|:---|:---|:---|
| `00-dicionario-dados.ipynb` | 1–2 | dicionário das variáveis, gerado a partir da própria base |
| `01-analise-exploratoria.ipynb` | 2 | distribuições, séries temporais, bivariadas e correlações |
| `02-ajustes-dados.ipynb` | 3 | variáveis derivadas (`date`, `is_ransomware`, `income_btc`, `income_faixa`) |
| `03-preparacao.ipynb` | 3 | divisão temporal, `log1p`, `MinMaxScaler` e o pré-processador salvo |
| `04-1-modelagem-classificacao.ipynb` | 4 | `is_ransomware` com validação progressiva e recall por família |
| `04-2-modelagem-regressao.ipynb` | 4 | série diária de endereços de ransomware contra a persistência |
| `04-3-modelagem-clusterizacao.ipynb` | 4 | 12 algoritmos de agrupamento, escolha de *k* e perfis dos grupos |
| `04-4-modelagem-deteccao-anomalia.ipynb` | 4 | 7 detectores treinados só no `white`, contra baselines de uma coluna |
| `05-avaliacao.ipynb` | 5 | critérios declarados antes, *bootstrap*, política de alarme e decisão |
| `06-implantacao.ipynb` | 6 | o serviço de produção em lotes, com conferência e monitoramento |

Todos têm um `RAPIDO = True` no topo: com ele o notebook roda em minutos numa amostra, só para
conferir que as células funcionam, e **não grava** figuras nem modelos. Os números do relatório
exigem `RAPIDO = False`.

### Código e dados

- `data/raw/BitcoinHeistData.csv` — base bruta imutável (2.916.697 registros × 10 colunas), baixada por `src/data/download.py`.
- `references/dicionario-dados.md` — dicionário completo das variáveis originais, derivadas e limitações.
- `src/data/` — download, tratamento (as regras do notebook 02, reutilizáveis) e a série diária.
- `src/model/` — peças de apoio à classificação, regressão, agrupamento e detecção de anomalias, incluindo os algoritmos que o scikit-learn não traz (K-Medoids, Fuzzy C-Means, SOM, Z-Score, IQR, Autoencoder).
- `src/deployment/` — o serviço de classificação em lotes e as medidas de monitoramento (PSI).
- `tests/` — testes de tudo o que mora em `src/`, incluindo a comparação do tratamento com a base em disco.
- `docs/` — documentação viva do projeto, publicada com MkDocs Material.

## Utilização

Este projeto utiliza o [`uv`](https://docs.astral.sh/uv/) para gerenciar a versão do Python (`.python-version`) e todas as dependências (`pyproject.toml` e `uv.lock`).

```bash
# Criar o ambiente virtual e instalar todas as dependências
uv sync

# Listar as tarefas disponíveis do projeto
uv run invoke --list

# Baixar a base do UCI para data/raw/ (116 MB; pula se o CSV já existir)
uv run python -m src.data.download

# Rodar os testes e o lint
uv run invoke test
uv run invoke lint

# Abrir o JupyterLab para executar os notebooks
uv run invoke lab

# Abrir a tela da fila de revisão (precisa dos artefatos em models/)
uv run invoke app

# Executar todos os notebooks na ordem, em sequência
uv run invoke executar --rapido   # amostra, poucos minutos: só confere que tudo roda
uv run invoke executar            # RAPIDO = False, a execução que vale para o relatório (horas)

# Subir a documentação MkDocs localmente
uv run invoke docs
```

Os notebooks esperam ser executados **de dentro de `notebooks/`** (os caminhos são `../data/...`),
o que o JupyterLab já faz. A ordem importa: 02 e 03 geram os arquivos de `data/processed/`, e
04-1, 05 e 06 passam artefatos entre si por `models/`.

## Desenvolvedores

- **Equipe Perai Perai** — Especialização em Segurança Cibernética e DevOps (UNIFOR)
