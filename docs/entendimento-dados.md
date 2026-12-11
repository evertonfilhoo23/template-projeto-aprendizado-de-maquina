# Entendimento dos dados

Esta página responde a três perguntas sobre o conjunto de dados: **o que existe**, **em que qualidade** e **o que isso impede ou permite** dentro dos objetivos do projeto.

## Dados iniciais

Os dados analisados aqui vêm da camada bruta imutável `data/raw/BitcoinHeistData.csv`, apurados nos notebooks:
- `notebooks/01_estatistica_descritiva.ipynb` (resumo numérico e frequências);
- `notebooks/02_visualizacao_dados.ipynb` (distribuições em `log1p`, série temporal e boxplots);
- `notebooks/03_limpeza_dados.ipynb` (auditoria de nulos, infinitos, duplicados e domínio).

## Descrição dos dados

### Grão

Cada linha é um(a) **endereço Bitcoin em uma janela de 24 horas** (identificado por `address` + `year` + `day`).

A tabela é **achatada**, reunindo dimensão de identidade, dimensão temporal, métricas do grafo de transações e rótulo da classe em uma única estrutura tabular.

### Grupos de colunas

| Dimensão | Exemplos de colunas |
|:---|:---|
| Identificação | `address` |
| Temporal | `year`, `day` (e `date` derivada na preparação) |
| Alvo / Classe | `label` (família ou `white`), `is_ransomware` (derivada) |
| Métricas de grafo e valor | `length`, `weight`, `count`, `looped`, `neighbors`, `income` |

### Cobertura frente aos critérios de sucesso

| Requisito | Situação |
|:---|:---|
| 1. Detecção supervisionada de ransomware (`PR-AUC`, `Recall`, `F1-macro`) | **atendida** — há rótulos por família e `white`, além de `year`/`day` para divisão temporal |
| 2. Agrupamento e detecção de anomalias sem rótulos | **atendida** — métricas numéricas contínuas/discretas permitem clusterização após `log1p` e padronização |
| 3. Mapeamento temporal e perfil das famílias (2011–2018) | **atendida** — `year` + `day` cobrem quase 8 anos de transações (2.885 dias com dado) |

## Qualidade dos dados

### Valores sentinela e ausência

A documentação oficial da UCI e a auditoria prevista em `03_limpeza_dados.ipynb` indicam **ausência de valores nulos (`NaN`)**. Não há códigos sentinela negativos conhecidos; eventuais valores infinitos ou duplicados exatos são verificados explicitamente antes da etapa de transformação.

### Achados que mudam a análise

1. **Desbalanceamento extremo (`white` vs. ransomware):** a imensa maioria das linhas é `white`. Por isso, acurácia é descartada e as métricas principais passam a ser **PR-AUC** e **Recall** da classe positiva (e **F1-macro** para famílias).
2. **Assimetria forte à direita (*Right Skewness*):** `income` (em satoshis) e `weight` possuem cauda longuíssima. Sem `np.log1p`, algoritmos baseados em distância (K-Means, GMM, PCA, KNN) ficam dominados por valores extremos.
3. **Identificador `address`:** manter `address` na modelagem causa memorização de carteiras específicas em vez de aprendizado comportamental; a coluna deve ser removida antes de modelar.
4. **Risco de vazamento temporal:** embaralhar linhas aleatoriamente coloca transações do mesmo ataque/período no treino e no teste. A separação precisa ser cronológica (`year`/`date`).

## Dimensões-chave

As dimensões derivadas na etapa de preparação sustentam a análise temporal e a cobertura completa de tipos do CRISP-DM:

| Dimensão / Variável | Descrição | Regra de derivação |
|:---|:---|:---|
| `date` | Data calendário real da janela de 24h | `pd.to_datetime(year) + pd.to_timedelta(day - 1, unit="D")` |
| `is_ransomware` | Indicador binário de ransomware | `1` se `label != "white"`, `0` caso contrário |
| `income_faixa` | Faixa ordinal do valor recebido em BTC | Cortes sobre `income / 1e8`: `baixo < medio < alto < critico` |

## Limitações

1. **Amostragem artificial da classe `white`:** a rede Bitcoin tem ~800 mil endereços diários, mas os autores limitaram `white` a **1.000 por dia**. As proporções no CSV não representam a prevalência real da rede.
2. **Rótulo ruidoso (`white` ≠ benigno garantido):** `white` significa *"não identificado como ransomware"*. Endereços `white` apontados como anômalos não podem ser confirmados sem investigação externa na blockchain.
