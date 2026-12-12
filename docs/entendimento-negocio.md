# Entendimento de negócio

## Marcos negociais

???+ abstract "Fase 1: Preparação do ambiente"
    - [x] Estruturar repositório a partir do `project-template`
    - [x] Instalar ferramentas do projeto (`uv sync`, JupyterLab, MkDocs)

???+ abstract "Fase 2: Entendimento de negócio"
    - [x] Elaborar projeto inicial (Canvas do problema e critérios de sucesso)
    - [x] Documentar requisitos, riscos e análise custo-benefício

???+ abstract "Fase 3: Entendimento dos dados"
    - [x] Carregar conjunto de dados bruto (`data/raw/BitcoinHeistData.csv`)
    - [x] Produzir dicionário de dados (`references/dicionario-dados.md`, notebook `00-dicionario-dados`)
    - [x] Produzir relatório de qualidade dos dados ([Entendimento dos dados](entendimento-dados.md))
    - [x] Realizar análise exploratória (EDA) (notebook `01-analise-exploratoria`)
    - [x] Produzir relatório do entendimento dos dados ([Análise exploratória](analise-exploratoria.md))

???+ abstract "Fase 4: Preparação dos dados"
    - [x] Gerar notebook de limpeza e transformação (`02-ajustes-dados`, `03-preparacao`: `data`, `log1p`, divisão temporal)
    - [x] Gerar conjunto de dados processado (`data/processed/bitcoinheist_preparado.parquet`)
    - [x] Produzir relatório de preparação dos dados ([Preparação dos dados](preparacao.md))

???+ abstract "Fase 5: Modelagem"
    - [x] Gerar desenho do experimento da modelagem (supervisionado e não supervisionado)
    - [x] Gerar notebooks da modelagem (`04-1` a `04-4`)
    - [x] Produzir relatório com os resultados ([Modelagem dos dados](modelagem.md))

???+ abstract "Fase 6: Avaliação"
    - [x] Produzir relatório da avaliação dos resultados (notebook `05-avaliacao`, [Avaliação](avaliacao.md))
    - [x] Produzir relatório das próximas etapas (decisão: iterar)

???+ abstract "Fase 7: Implementação"
    - [x] Desenvolver demonstração e plano de implantação (notebook `06-implantacao`, [Implementação](implementacao.md))
    - [x] Produzir relatório final contendo todas as fases anteriores (este site)
    - [x] Preparar a apresentação de fechamento (`docs/apresentacoes/apresentacao-final.pptx`)

## Avaliar a situação

A avaliação da situação contextualiza os recursos disponíveis, os requisitos técnicos e éticos, os riscos específicos da base de criptoativos e o equilíbrio entre custo de falsos positivos e falsos negativos na triagem de compliance.

### Recursos

#### Equipe técnica

**Equipe:** Perai Perai

| Nome               | Cargo / Função                               | E-mail                  |
| :----------------- | :------------------------------------------- | :---------------------- |
| Equipe Perai Perai | Análise Exploratória, Engenharia de Dados e Modelagem | equipe@peraiperai.local |

#### Especialistas de negócio

| Nome                    | Cargo / Função                  | E-mail                 |
| :---------------------- | :------------------------------ | :--------------------- |
| Analista de Compliance  | Validação de risco e priorização | compliance@exemplo.com |
| Investigador Forense    | Interpretação de padrões Bitcoin | forense@exemplo.com    |

#### Equipe de infraestrutura

| Nome               | Cargo / Função       | E-mail               |
| :----------------- | :------------------- | :------------------- |
| Equipe Perai Perai | Ambiente Python / uv | infra@peraiperai.local |

#### Recursos financeiros

Projeto acadêmico/didático executado em infraestrutura local utilizando exclusivamente software livre e base pública sob licença **CC BY 4.0**, sem custos de licenciamento ou infraestrutura em nuvem.

### Requisitos do projeto

#### Necessidades de negócio

- Identificar endereços Bitcoin com padrão compatível com ransomware para apoiar investigações de resgate e alertas de compliance.
- Entender similaridades comportamentais entre famílias de ransomware (ex.: *CryptXXX*, *CryptoLocker*) e os períodos em que cada família esteve ativa.
- Detectar endereços atípicos entre os registros rotulados como `white` que possam indicar atividade suspeita não catalogada.

#### Requisitos funcionais

- Classificar endereços em `ransomware` vs. `white` (binário) e por família de ransomware (multiclasse).
- Agrupar transações/endereços sem uso do rótulo (`label`) para identificar perfis comportamentais.
- Gerar visão temporal da atividade das famílias entre 2009 e 2018 a partir de `year` e `day`.

#### Requisitos técnicos

| Ferramenta            | Descrição                                                                 |
| :-------------------- | :------------------------------------------------------------------------ |
| `uv` / Python 3.12+   | Gerenciamento de ambiente virtual e dependências reprodutíveis (`uv.lock`). |
| JupyterLab            | Ambiente interativo para exploração, preparação e experimentação em `notebooks/`. |
| Bibliotecas principais | `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn` (e `xgboost`/`lightgbm` se adicionados). |
| MkDocs Material       | Documentação viva do projeto seguindo as etapas do CRISP-DM em `docs/`.   |

#### Requisitos de dados

- Base `BitcoinHeistData.csv` (2.916.697 linhas × 10 colunas) preservada imutável em `data/raw/`.
- Dicionário de dados completo documentado em `references/dicionario-dados.md`.
- Remoção obrigatória de `address` antes da modelagem e separação estritamente temporal entre treino e teste.

### Riscos

- **Desbalanceamento extremo:** a classe `white` representa a imensa maioria dos registros; usar acurácia mascara falhas graves na detecção de ransomware. *Mitigação:* usar **PR-AUC**, **Recall** da classe positiva e pesos de classe.
- **Rótulo ruidoso (`white`):** `white` significa "não identificado como ransomware", não "garantidamente legítimo". *Mitigação:* declarar a limitação e aplicar detecção de anomalias (Isolation Forest / LOF) sobre `white`.
- **Amostragem artificial na origem:** a UCI limitou `white` a 1.000 endereços/dia (contra ~800 mil/dia reais). *Mitigação:* não extrapolar taxas absolutas de prevalência para produção sem recalibração.
- **Vazamento de dados (*data leakage*):** embaralhar aleatoriamente linhas do mesmo ataque ou usar `address` como feature. *Mitigação:* divisão cronológica por `year`/`date` e remoção de `address`.
- **Assimetria extrema (*right skewness*):** `income` (em satoshis) e `weight` têm cauda longuíssima que distorce K-Means e PCA. *Mitigação:* aplicar transformação `log1p` e padronização antes de algoritmos baseados em distância.

### Análise custo-benefício

Em compliance e resposta a incidentes de ransomware:
- **Custo de um Falso Negativo (não detectar um endereço de ransomware):** alto — perda de rastreabilidade do pagamento de resgate, falha em bloquear carteiras associadas e risco regulatório.
- **Custo de um Falso Positivo (sinalizar um endereço `white`):** moderado — gera esforço de triagem manual pelo analista forense, mas é aceitável desde que a precisão em alertas priorizados seja gerenciável (avaliado via curva Precision-Recall).

## Mineração de dados

As metas técnicas de mineração de dados combinam duas frentes complementares sobre a mesma base:

1. **Aprendizado Supervisionado:** modelos de classificação (Regressão Logística, Random Forest, XGBoost, KNN) treinados com divisão temporal e avaliados com foco em **PR-AUC**, **Recall** e **F1-macro** (na classificação de famílias).
2. **Aprendizado Não Supervisionado:** detecção de anomalias (Isolation Forest, LOF) sobre endereços `white` e agrupamento (K-Means, GMM, Hierárquica com PCA/`log1p`) sem o atributo `label`, utilizando o rótulo apenas *a posteriori* para validar a coerência dos grupos encontrados.
