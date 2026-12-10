# Rastreamento de Ransomware em Criptoativos (BitcoinHeist)

Projeto da disciplina de **Aprendizado de Máquina** (Especialização em Segurança Cibernética com foco em DevOps — UNIFOR), desenvolvido pela **Equipe Perai Perai** sobre o **Tema 08 — Ransomware e rastreamento de criptoativos**.

O projeto aplica a metodologia **CRISP-DM** sobre dados reais de transações Bitcoin (**BitcoinHeist Ransomware Address Dataset**, UCI ID 526) para detectar endereços ligados a ransomware, identificar perfis semelhantes entre famílias e mapear seus períodos históricos de atividade (2009–2018).

## Objetivos e resultados-chave

- **Detectar endereços e famílias de ransomware (Supervisionado)**
  - Dividir os dados respeitando estritamente o eixo temporal (`year` <= 2016 para treino; > 2016 para teste), sem embaralhamento aleatório e sem a coluna `address`.
  - Comparar modelos supervisionados com tratamento de desbalanceamento extremo usando **PR-AUC**, **Recall** da classe positiva e **F1-macro**.
- **Agrupar famílias e identificar anomalias sem rótulos (Não Supervisionado)**
  - Remover `label` antes da modelagem, aplicar `log1p` e padronização, e executar K-Means, GMM, PCA e Isolation Forest/LOF, validando os grupos *a posteriori*.
- **Mapear a atividade temporal e o perfil das famílias (EDA)**
  - Construir a data calendário real (`year` + `day`), analisar distribuições em escala logarítmica e documentar limitações metodológicas (`white` limitado a 1K/dia e rótulo ruidoso).

## Conteúdo

- `data/raw/BitcoinHeistData.csv` — Base bruta imutável (2.916.697 registros × 10 colunas).
- `references/dicionario-dados.md` — Dicionário completo das 10 variáveis originais, derivadas e limitações.
- `notebooks/01_estatistica_descritiva.ipynb` — Resumo numérico, comparação `white` vs. `ransomware` e frequências de `label` e `year`.
- `notebooks/02_visualizacao_dados.ipynb` — Distribuições em `log1p`, heatmap mensal das famílias e boxplots comparativos.
- `notebooks/03_limpeza_dados.ipynb` — Auditoria de nulos, infinitos, duplicados, domínio (`year`, `day`) e remoção de `address`.
- `notebooks/04_transformacao_dados.ipynb` — Engenharia de atributos (`date`, `is_ransomware`, `income_faixa`), `log1p` e exportação da divisão temporal para `data/processed/`.
- `notebooks/05_analise_exploratoria.ipynb` — Correlação de Spearman, perfil comportamental das famílias e análise das faixas de valor sobre o conjunto de treino.
- `docs/` — Documentação viva do projeto publicada com MkDocs Material.

## Utilização

Este projeto utiliza o [`uv`](https://docs.astral.sh/uv/) para gerenciar a versão do Python (`.python-version`) e todas as dependências (`pyproject.toml` e `uv.lock`).

```bash
# Criar o ambiente virtual e instalar todas as dependências
uv sync

# Listar as tarefas disponíveis do projeto
uv run invoke --list

# Abrir o JupyterLab para executar os notebooks
uv run invoke lab

# Subir a documentação MkDocs localmente
uv run invoke docs
```

## Desenvolvedores

- **Equipe Perai Perai** — Especialização em Segurança Cibernética e DevOps (UNIFOR)
