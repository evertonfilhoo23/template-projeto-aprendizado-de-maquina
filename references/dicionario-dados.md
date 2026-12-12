# Dicionário de Dados — BitcoinHeist Ransomware Address

## 1. Visão Geral da Fonte

| Propriedade | Descrição |
| :--- | :--- |
| **Nome da base** | BitcoinHeist Ransomware Address Dataset |
| **Origem** | UCI Machine Learning Repository (ID 526) |
| **Arquivo bruto** | `data/raw/BitcoinHeistData.csv` (~225 MB / 235.882.597 bytes) |
| **Grão** | Endereço Bitcoin × janela de 24 horas |
| **Dimensões esperadas** | 2.916.697 linhas × 10 colunas |
| **Período temporal** | Janeiro de 2009 a dezembro de 2018 segundo a fonte; os registros vão de janeiro de 2011 a novembro de 2018 |
| **Licença** | CC BY 4.0 |

---

## 2. Dicionário das Colunas Originais

| Coluna | Tipo técnico | Tipo CRISP-DM | Significado oficial (UCI) | Unidade / Domínio e observações |
| :--- | :--- | :--- | :--- | :--- |
| `address` | `string` | Nominal (Identificador) | Endereço da carteira Bitcoin analisada | Hash de texto. **Não usar como feature** no modelo para evitar memorização/vazamento. |
| `year` | `int` | Tempo | Ano em que a janela de 24h foi observada | `2011` a `2018` nos registros (a fonte descreve `2009` a `2018`). Combinar com `day` para gerar a data real e fazer a divisão temporal treino/teste. |
| `day` | `int` | Tempo | Dia do ano dentro do respectivo `year` | `1` a `365`. |
| `length` | `int` | Discreta | Quantifica rodadas de mistura (*mixing rounds*): nº de transações não-iniciais na maior cadeia acíclica desde uma transação inicial até o endereço | Inteiro `>= 0`. Mede quantas vezes as moedas passaram por novos endereços para ocultar a origem. |
| `weight` | `float` | Contínua | Quantifica comportamento de fusão (*merge*): soma da fração de moedas vindas de transações iniciais que se acumulam no endereço por meio de fusões (mais entradas que saídas) | Decimal `> 0`. Possui cauda longa à direita — aplicar `log1p` antes de PCA/K-Means. |
| `count` | `int` | Discreta | Também quantifica padrões de fusão (*merge*), porém medindo a **quantidade de transações** envolvidas no fluxo (em vez da fração de valor, como `weight`) | Inteiro `>= 1`. |
| `looped` | `int` | Discreta | Quantifica comportamento cíclico (*loop*): nº de transações que dividem moedas, movem por caminhos distintos na rede e as fundem de volta em um único endereço | Inteiro `>= 0`. Padrão típico antes da conversão de criptoativos em moeda fiduciária. |
| `neighbors` | `int` | Discreta | Nº de transações vizinhas de entrada (transações que possuem o endereço alvo como uma de suas saídas na janela de 24h) | Inteiro `>= 1`. |
| `income` | `int` | Contínua | Quantidade total de moedas recebidas pelo endereço na janela de 24 horas | **Satoshis** (`1 BTC = 100.000.000 satoshis`). Cauda longuíssima à direita — aplicar `log1p` antes de PCA/K-Means. |
| `label` | `string` | Nominal (Alvo / Target) | Rótulo da amostra: nome da família de ransomware (ex.: `CryptXXX`, `CryptoLocker`) ou `white` | Multiclasse (famílias + `white`). `white` indica endereço não identificado como ransomware. |

---

## 3. Variáveis Derivadas (Preparação dos Dados)

Criadas no notebook `02-ajustes-dados.ipynb`, com as regras em `src/data/bitcoinheist.py`:

| Variável derivada | Tipo CRISP-DM | Regra de construção | Finalidade |
| :--- | :--- | :--- | :--- |
| `data`, `mes`, `dia_semana` | Tempo | 1º de janeiro do `year` + `day` − 1 dias | Atividade das famílias no tempo e divisão cronológica treino/teste. |
| `ransomware` | Binária | `1` se `label != "white"`, `0` caso contrário | Alvo da classificação binária ("é ransomware ou não?"). |
| `fonte_rotulo`, `familia` | Nominal | Prefixo da fonte (`princeton`, `montreal`, `padua`) e o resto do `label`, com grafias unificadas | A família é o alvo multiclasse; a fonte é vazamento e não entra no modelo. |
| `familia_grupo` | Nominal | Famílias com pelo menos 200 registros; as demais em `outras` | Alvo multiclasse com classes que dá para aprender. |
| `income_btc` | Contínua | `income` / 100.000.000 | Valor recebido em BTC. |
| `tipo_endereco` | Nominal | 1º caractere do endereço: `1` = P2PKH, `3` = P2SH | Atributo do modelo. |
| `faixa_income` | Ordinal | até 1 < 1 a 10 < 10 a 100 < 100 a 1.000 < acima de 1.000 BTC | Interpretação por porte do valor recebido. |
| `faixa_length` | Ordinal | sem mistura (0) < curta < média < longa < teto (144) | Interpretação pela profundidade da mistura. |
| `rotulo_suspeito` | Binária | `1` para CryptoLocker anterior a setembro de 2013 | Controle: tira o registro do treino. |

---

## 4. Notas Metodológicas e Limitações Declaradas

1. **Amostragem artificial da classe `white`:** A rede Bitcoin possui cerca de 800 mil endereços diários, mas os autores da base limitaram os endereços `white` a **1.000 por dia**. Portanto, a proporção `ransomware` vs. `white` no arquivo não reflete a prevalência real na blockchain.
2. **Rótulo ruidoso (`white` ≠ garantidamente benigno):** Embora haja certeza sobre os rótulos de ransomware, os autores alertam que não é possível garantir que nenhum endereço `white` esteja ligado a ransomware não descoberto.
3. **Desbalanceamento extremo:** A grande maioria dos registros é `white`. Acurácia não deve ser usada como métrica principal; priorizar **PR-AUC** e **Recall** da classe positiva.
4. **Assimetria à direita (*Right Skewness*):** Endereços de ransomware apresentam forte assimetria à direita nas distribuições das features numéricas (especialmente `income` e `weight`). Transformações como `np.log1p` são essenciais para algoritmos sensíveis à escala (K-Means, GMM, PCA, KNN).
5. **Regra de Ouro (Anti-vazamento):**
   - **Supervisionado:** dividir treino e teste respeitando o **tempo** (`year`/`date`), nunca por embaralhamento aleatório. Remover `address`.
   - **Não supervisionado:** remover `label` (e `ransomware`, `familia`, `familia_grupo`) antes da modelagem, utilizando o rótulo apenas *a posteriori* para validar clusters ou anomalias.
