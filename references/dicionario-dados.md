# Dicionário de Dados — BitcoinHeist Ransomware Address

## 1. Visão Geral da Fonte

| Propriedade | Descrição |
| :--- | :--- |
| **Nome da base** | BitcoinHeist Ransomware Address Dataset |
| **Origem** | UCI Machine Learning Repository (ID 526) |
| **Arquivo bruto** | `data/raw/BitcoinHeistData.csv` (~225 MB / 235.882.597 bytes) |
| **Grão** | Endereço Bitcoin × janela de 24 horas |
| **Dimensões esperadas** | 2.916.697 linhas × 10 colunas |
| **Período temporal** | 1º de janeiro de 2011 a 26 de novembro de 2018 (2.885 dias com dado em 2.887 dias de calendário) |
| **Licença** | CC BY 4.0 |

---

## 2. Dicionário das Colunas Originais

| Coluna | Tipo técnico | Tipo CRISP-DM | Significado oficial (UCI) | Unidade / Domínio e observações |
| :--- | :--- | :--- | :--- | :--- |
| `address` | `string` | Nominal (Identificador) | Endereço da carteira Bitcoin analisada | Hash de texto. **Não usar como feature** no modelo para evitar memorização/vazamento. |
| `year` | `int` | Tempo | Ano em que a janela de 24h foi observada | `2011` a `2018` no arquivo publicado. Combinar com `day` para gerar a data real e fazer a divisão temporal treino/teste. |
| `day` | `int` | Tempo | Dia do ano dentro do respectivo `year` | `1` a `365` (ou `366` em anos bissextos). |
| `length` | `int` | Discreta | Quantifica rodadas de mistura (*mixing rounds*): nº de transações não-iniciais na maior cadeia acíclica desde uma transação inicial até o endereço | Inteiro `>= 0`. Mede quantas vezes as moedas passaram por novos endereços para ocultar a origem. |
| `weight` | `float` | Contínua | Quantifica comportamento de fusão (*merge*): soma da fração de moedas vindas de transações iniciais que se acumulam no endereço por meio de fusões (mais entradas que saídas) | Decimal `> 0`. Possui cauda longa à direita — aplicar `log1p` antes de PCA/K-Means. |
| `count` | `int` | Discreta | Também quantifica padrões de fusão (*merge*), porém medindo a **quantidade de transações** envolvidas no fluxo (em vez da fração de valor, como `weight`) | Inteiro `>= 1`. |
| `looped` | `int` | Discreta | Quantifica comportamento cíclico (*loop*): nº de transações que dividem moedas, movem por caminhos distintos na rede e as fundem de volta em um único endereço | Inteiro `>= 0`. Padrão típico antes da conversão de criptoativos em moeda fiduciária. |
| `neighbors` | `int` | Discreta | Nº de transações vizinhas de entrada (transações que possuem o endereço alvo como uma de suas saídas na janela de 24h) | Inteiro `>= 1`. |
| `income` | `int` | Contínua | Quantidade total de moedas recebidas pelo endereço na janela de 24 horas | **Satoshis** (`1 BTC = 100.000.000 satoshis`). Cauda longuíssima à direita — aplicar `log1p` antes de PCA/K-Means. |
| `label` | `string` | Nominal (Alvo / Target) | Rótulo da amostra: nome da família de ransomware (ex.: `CryptXXX`, `CryptoLocker`) ou `white` | Multiclasse (famílias + `white`). `white` indica endereço não identificado como ransomware. |

---

## 3. Variáveis Derivadas (Preparação dos Dados)

Para atender aos cinco tipos de dados da disciplina e viabilizar a modelagem sem vazamento. As
regras abaixo são as que o notebook `02-ajustes-dados.ipynb` executa, e estão reunidas em
`src/data/tratamento.py` para que o serviço de produção refaça exatamente as mesmas contas
(`tests/test_tratamento.py` compara as duas pontas):

| Variável derivada | Tipo CRISP-DM | Regra de construção | Finalidade |
| :--- | :--- | :--- | :--- |
| `date` | Tempo | `1º de janeiro de year` + (`day` − 1) dias | Análise temporal de atividade das famílias e divisão cronológica treino/teste. |
| `is_ransomware` | Binária | `1` se `label != "white"`, `0` caso contrário | Alvo para classificação binária ("é ransomware ou não?"). |
| `income_btc` | Contínua | `income / 100.000.000` (satoshis para BTC) | Leitura humana do valor: a coluna original está em satoshis e varia seis ordens de grandeza. |
| `income_faixa` | Ordinal | Cortes **fixos** sobre `income_btc`, em BTC: `baixo` ≤ 0,5 < `medio` ≤ 2 < `alto` ≤ 10 < `critico` | Análise estratificada por porte do resgate e cobertura de variável ordinal. |

Os cortes de `income_faixa` são fixos, e não quantis, de propósito: um corte por quantil mudaria
de lote para lote em produção, e o modelo passaria a ver uma coluna diferente a cada dia. Os
níveis e a ordem ficam gravados em `data/processed/escala.csv`.

---

## 4. Notas Metodológicas e Limitações Declaradas

1. **Amostragem artificial da classe `white`:** A rede Bitcoin possui cerca de 800 mil endereços diários, mas os autores da base limitaram os endereços `white` a **1.000 por dia**. Portanto, a proporção `ransomware` vs. `white` no arquivo não reflete a prevalência real na blockchain.
2. **Rótulo ruidoso (`white` ≠ garantidamente benigno):** Embora haja certeza sobre os rótulos de ransomware, os autores alertam que não é possível garantir que nenhum endereço `white` esteja ligado a ransomware não descoberto.
3. **Desbalanceamento extremo:** A grande maioria dos registros é `white`. Acurácia não deve ser usada como métrica principal; priorizar **PR-AUC** e **Recall** da classe positiva.
4. **Assimetria à direita (*Right Skewness*):** Endereços de ransomware apresentam forte assimetria à direita nas distribuições das features numéricas (especialmente `income` e `weight`). Transformações como `np.log1p` são essenciais para algoritmos sensíveis à escala (K-Means, GMM, PCA, KNN).
5. **Regra de Ouro (Anti-vazamento):**
   - **Supervisionado:** dividir treino e teste respeitando o **tempo** (`year`/`date`), nunca por embaralhamento aleatório. Remover `address`.
   - **Não supervisionado:** remover `label` (e `is_ransomware`) antes da modelagem, utilizando o rótulo apenas *a posteriori* para validar clusters ou anomalias.
6. **A rotulagem para em 2018:** o ano de 2018 tem apenas **3 endereços de ransomware** em toda a base, contra milhares nos anos anteriores. Isso não é uma campanha que acabou — é a rotulagem dos autores que termina. A consequência prática é que, numa divisão com teste em 2017–2018, **só 2017 é avaliável**: qualquer métrica relativa calculada em 2018 divide por quase zero. Os notebooks reportam o teste **por ano**, nunca somado.
7. **O grão medido não é o grão da pergunta:** a base descreve `endereço × janela de 24 h` com seis métricas agregadas, e não o grafo de transações. A pergunta de investigação é sobre **campanhas**, que têm muitos endereços ligados entre si — ligação que a base não traz. É a maior distância entre o que se mede e o que importa, e precisa acompanhar qualquer resultado.
