# Modelagem dos dados

Esta página descreve **o desenho dos experimentos de modelagem**: quais objetivos exigem
modelo, sobre que unidade de análise cada um opera, quais variáveis entram, qual técnica foi
escolhida e como o resultado é avaliado.

Dos objetivos dos [critérios de sucesso](criterios-sucesso.md), **três exigem modelo** e **um
não**:

| Objetivo | Exige modelo? | Onde é resolvido |
|:---|:---|:---|
| 1. Detectar endereços de ransomware | **sim**, supervisionado | `notebooks/04-1-modelagem-classificacao.ipynb` |
| 2. Agrupar perfis semelhantes sem rótulo | **sim**, não supervisionado | `notebooks/04-3-modelagem-clusterizacao.ipynb` e `04-4-modelagem-deteccao-anomalia.ipynb` |
| 3. Mapear a atividade temporal das famílias | **não** — é descritivo | [análise exploratória](analise-exploratoria.md) |
| 4. Prever o volume diário de atividade | **sim**, série temporal | `notebooks/04-2-modelagem-regressao.ipynb` |

## Problema

**Dado um endereço Bitcoin observado numa janela de 24 horas, qual a probabilidade de ele estar
ligado a uma campanha de ransomware?** É o objetivo 1 dos critérios de sucesso, e o que gera a
entrega operacional: uma fila de endereços ordenada pelo risco, para uma equipe de investigação
revisar de cima para baixo.

Implementação: `notebooks/04-1-modelagem-classificacao.ipynb`, com as peças de apoio em
[`src/model/classificacao.py`](https://github.com/equipe-perai-perai/ransomware-bitcoinheist/blob/main/src/model/classificacao.py)
e [`src/model/base.py`](https://github.com/equipe-perai-perai/ransomware-bitcoinheist/blob/main/src/model/base.py).

## Unidade de análise

Um registro por **endereço Bitcoin × janela de 24 horas** (`data/processed/bitcoinheist_preparado.parquet`).

É o grão em que a base chega, e mantê-lo tem uma consequência que precisa ficar registrada: **a
pergunta de negócio é sobre campanhas, não sobre endereços isolados**. Uma campanha de
ransomware usa muitos endereços, e acertar um deles já permitiria seguir os demais pelo grafo de
transações — ligação que a base **não traz**.

A alternativa seria agregar por família, mas ela é inviável aqui por dois motivos: a família é
justamente o rótulo que não se pode usar como entrada, e em produção ninguém a conhece. Agregar
por endereço (somando as janelas de um mesmo endereço) também não serve: o `address` é
identificador e sai dos atributos pela regra de ouro do projeto.

A consequência prática: o modelo é avaliado em endereços e seria usado em campanhas, e essa
distância é a maior limitação do desenho — está registrada na seção 8 do notebook 05.

## Variáveis

Entram **seis** colunas, todas as métricas de grafo e valor que a base oferece:

| Critério pede | Variável usada | Observação |
|:---|:---|:---|
| ofuscação por mistura | `length` | rodadas de mistura no caminho até o endereço |
| fusão de fluxos | `weight` | quanto do fluxo inicial chega ao endereço |
| fusão de fluxos | `count` | transações no caminho de fusão |
| ciclos de lavagem | `looped` | quantas vezes o fluxo entrou em ciclo |
| topologia | `neighbors` | endereços vizinhos no grafo |
| porte da operação | `income` | valor recebido, em satoshis |

**Fora dos atributos, por regra:** `address` (identificador), `label` e `is_ransomware` (o
alvo), `income_faixa` (derivada do `income`, entraria duplicada) e `year`/`day`/`date` (o tempo
define a divisão treino/teste; usá-lo como atributo ensinaria o modelo a responder "em que ano
estamos", que ninguém precisa prever).

### Variáveis derivadas

| Derivada | Regra | O que ela separa |
|:---|:---|:---|
| `date` | `year` + (`day` − 1) dias | permite a divisão cronológica e a série diária do objetivo 4 |
| `is_ransomware` | `1` se `label != "white"` | o alvo binário, no lugar das 28 famílias — as menores têm poucas dezenas de registros e não sustentam uma classe |
| `income_btc` | `income / 10⁸` | leitura humana; não entra no modelo |
| `income_faixa` | cortes fixos em 0,5 / 2 / 10 BTC | única variável **ordinal** do projeto; usada na análise estratificada, não como atributo |

As regras estão em
[`src/data/tratamento.py`](https://github.com/equipe-perai-perai/ransomware-bitcoinheist/blob/main/src/data/tratamento.py),
e `tests/test_tratamento.py` compara o resultado com a base que o notebook 02 gravou — é o que
garante que a produção refaz as mesmas contas.

### Pré-processamento

| Transformação | Motivo |
|:---|:---|
| `log1p` nas seis métricas | todas têm cauda longa, e o `income` varia **seis ordens de grandeza** (de 3 × 10⁷ a 5 × 10¹³ satoshis). Sem isso, a distância euclidiana do agrupamento e a escala dos modelos lineares são decididas por uma coluna só |
| `MinMaxScaler` ajustado **só no treino** | põe tudo em [0, 1]; um valor acima de 1 em produção é sinal de que a rede mudou, e o serviço o reporta |
| nenhuma imputação | a base não tem nulos (conferido em `src/data/download.py` e no notebook 03) |
| nenhum balanceamento por reamostragem | a classe positiva é tratada por `class_weight`/pesos de amostra, que não inventam linhas nem descartam informação |

O pré-processador ajustado é serializado em `models/preprocessador_bitcoinheist.joblib` pelo
notebook 03, e é o **mesmo objeto** que o serviço de produção carrega.

## Técnica

A tarefa é **classificação binária supervisionada** sobre seis variáveis contínuas com cauda
longa, numa base extremamente desbalanceada (1,4% de positivos) e com estrutura temporal. Isso
elimina duas famílias de técnica de saída: nada que exija classes equilibradas sem correção de
peso, e nada que embaralhe as linhas.

O notebook 04-1 compara modelos lineares, baseados em distância, em árvores e em *ensembles*,
cada um com a sua grade de hiperparâmetros, sob a **mesma** validação.

```mermaid
flowchart LR
    A["seis métricas<br/>em satoshis e contagens"] --> B["log1p +<br/>MinMaxScaler<br/>(ajustado no treino)"]
    B --> C["classificador<br/>com class_weight"]
    C --> D["P(ransomware)<br/>por endereço"]
    D --> E["limiar da política<br/>(notebook 05)"]
    E --> F["fila de revisão<br/>ordenada"]
```

Cada etapa é ajustada **na base completa de treino** (2011–2016), exceto os modelos cujo custo
cresce com n² ou n³ (SVM com kernel, processo gaussiano), que passam por `TreinoEmAmostra`
(`src/model/base.py`) com teto estratificado por classe — as classes raras entram inteiras.

### Validação: progressiva, nunca aleatória

A divisão é **temporal**: treino 2011–2016, teste 2017–2018, gravada em
`data/processed/split_anos.json`. Dentro do treino, a validação é **progressiva**
(*walk-forward*): a rodada *k* treina nos anos até *k* e valida no ano *k* + 1.

São 5 rodadas (2012 a 2016). Uma validação cruzada comum embaralharia os anos e treinaria com o
futuro — e o comportamento típico da rede Bitcoin muda de ano para ano, então o número que
sairia seria otimista exatamente no ponto que interessa.

## Avaliação do modelo

| Métrica | Leitura |
|:---|:---|
| **PR-AUC** (*Average Precision*) | **maior é melhor**; área sob a curva precisão-revocação. Mede se existe sinal na ordenação. Sempre lida **contra o acaso** (a fração de positivos daquele recorte) |
| **Recall** da classe ransomware | **maior é melhor**; fração das campanhas conhecidas que o modelo acha. É a métrica mais robusta aqui, porque não sofre com o rótulo ruidoso |
| **Precisão nos *k* primeiros** | **maior é melhor**; o que o analista encontra descendo a fila. É a métrica que decide o uso real |
| **Recall por família** | **maior é melhor**; mede **cobertura**. Um recall total alto concentrado numa campanha só não resolve o problema |
| ROC-AUC | **maior é melhor**, e **enganosa aqui** — ver a ressalva abaixo |

!!! warning "Ressalvas de métrica"
    - **acurácia não é usada em nenhum lugar deste projeto.** Com 98,6% de `white`, um modelo
      que responde sempre "white" tem 98,6% de acurácia e serve para nada;
    - **a ROC-AUC é otimista em bases desbalanceadas.** Melhorar a ordem no meio de milhões de
      negativos a move muito e não muda nada na fila que alguém de fato revisa. Ela é reportada
      por completude, e o desempate é sempre pela PR-AUC;
    - **a precisão medida é um piso, não uma estimativa.** O rótulo `white` significa "não
      identificado como ransomware", então um alarme contado como falso pode ser um acerto sem
      rótulo. O recall não tem esse problema, e por isso pesa mais na decisão;
    - **2018 não é avaliável**: o ano tem 3 endereços de ransomware em toda a base, e qualquer
      métrica relativa ali divide por quase zero. Os notebooks reportam o teste **por ano**.

O critério de escolha do modelo final é a **PR-AUC média nas rodadas progressivas**, com
desempate pelo recall da classe positiva — declarado antes da disputa, não depois.

## Interpretação do resultado

Três traduções para o negócio, cada uma num lugar do notebook 04-1:

- **importância por permutação** (`permutation_importance`): qual métrica, se embaralhada,
  derruba mais a PR-AUC. É a resposta a "o que o modelo está usando", e é medida no teste, não
  no treino;
- **recall por família**: quais campanhas o modelo enxerga. É a leitura de cobertura, e a que
  sustenta ou derruba o objetivo 2 dos critérios;
- **a fila de revisão**: os endereços de maior P(ransomware), com as seis métricas em unidades
  originais ao lado. É a entrega, e é o formato em que um analista discute o resultado.

Nos notebooks não supervisionados, a caracterização é diferente: o 04-3 descreve cada grupo
pelas **medianas** das seis métricas em unidades originais e pela fração de ransomware do grupo
— e, deliberadamente, **não dá nomes automáticos aos grupos**, porque com seis métricas
contínuas e nenhuma categoria qualquer regra de nome seria arbitrária.

## Saídas

| Arquivo | Conteúdo |
|:---|:---|
| `data/processed/bitcoinheist_tratado.parquet` | base com as derivadas, em unidades originais |
| `data/processed/bitcoinheist_preparado.parquet` | a mesma base com os atributos escalonados e a coluna `conjunto` |
| `data/processed/split_anos.json` | os anos de treino e de teste |
| `data/processed/escala.csv` | níveis e ordem de `income_faixa` |
| `data/processed/serie_diaria_ransomware.parquet` | a série diária do objetivo 4 |
| `models/preprocessador_bitcoinheist.joblib` | o `ColumnTransformer` ajustado no treino |
| `models/classificacao_bitcoinheist.joblib` | o classificador escolhido, os atributos e as classes |
| `models/metricas_classificacao.json` | validação progressiva, teste por ano e recall por família |
| `models/agrupamento_bitcoinheist.joblib`, `metricas_agrupamento.json` | o agrupamento escolhido e as medidas |
| `models/anomalia_bitcoinheist.joblib`, `metricas_anomalia.json` | o detector, o limiar e o atraso por família |
| `models/regressao_serie_diaria.joblib`, `metricas_regressao.json` | o modelo da série diária e o ganho sobre a persistência |
| `docs/imagens/modelagem/`, `docs/imagens/eda/` | as figuras, geradas por código |

!!! note "Os números não estão nesta página"
    Os resultados medidos ficam nos notebooks e nos arquivos `models/*.json`, que são gerados
    pela execução com `RAPIDO = False`. Esta página descreve o **desenho**; copiar números para
    cá criaria uma segunda fonte de verdade que envelhece em silêncio. O confronto dos
    resultados com os critérios está em [Avaliação dos resultados](avaliacao.md).
