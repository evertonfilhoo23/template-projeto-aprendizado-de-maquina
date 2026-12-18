# Modelagem dos dados

Esta página descreve **o desenho do experimento de modelagem**: qual problema cada modelo
resolve, sobre que unidade de análise ele opera, quais variáveis entram, qual técnica foi
escolhida, como o resultado é avaliado e o que ele mostrou.

Dos três objetivos dos [critérios de sucesso](criterios-sucesso.md), dois exigem modelo. O
objetivo 3 (atividade das famílias no tempo) é descritivo e foi resolvido na
[análise exploratória](analise-exploratoria.md).

| Tarefa | Objetivo | Notebook | Módulos |
|:---|:-:|:---|:---|
| Classificação: o endereço é ransomware? De qual família? | 1 | `notebooks/04-1-modelagem-classificacao.ipynb` | `src/model/base.py`, `src/model/classificacao.py` |
| Regressão: quanto o endereço recebeu? | complementar | `notebooks/04-2-modelagem-regressao.ipynb` | `src/model/regressao.py` |
| Agrupamento: que perfis existem? | 2 | `notebooks/04-3-modelagem-clusterizacao.ipynb` | `src/model/agrupamento.py` |
| Famílias parecidas: quais se comportam de forma semelhante? | 2 | `notebooks/04-5-familias-parecidas.ipynb` | no próprio notebook (SciPy) |
| Anomalias: que endereços são atípicos? | 2 | `notebooks/04-4-modelagem-deteccao-anomalia.ipynb` | `src/model/anomalia.py` |

Todos os notebooks têm um **modo rápido** (`RAPIDO = True`), que roda em poucos minutos para
conferir as células. Os resultados desta página vêm da **execução completa** (`RAPIDO = False`).

## Problema

**Classificação (objetivo 1):** dado o comportamento de um endereço Bitcoin num dia, estimar a
probabilidade de ele ser ransomware, para ordenar uma fila de investigação de Compliance; e, dado
que é ransomware, dizer de qual família.

**Agrupamento e anomalias (objetivo 2):** sem usar o rótulo, descobrir perfis de comportamento
e endereços atípicos que possam ser ransomware não catalogado. O rótulo só volta no fim, para
validar.

**Regressão (complementar):** prever o valor recebido no dia (`income_btc`, em BTC) a partir das
outras medidas. Não é objetivo do negócio; completa a estrutura da disciplina e mede quanto as
medidas de transação explicam o valor.

## Unidade de análise

Um registro por **endereço Bitcoin em um dia** (`data/processed/bitcoinheist_preparado.parquet`).

É o grão da própria base e o da pergunta de Compliance: o analista quer saber se o endereço,
naquele dia, recebeu um resgate. Agregar por endereço misturaria dias antes e depois do ataque
(o mesmo problema que gerou os rótulos suspeitos de CryptoLocker) e daria aos `white`, sorteados
a cada dia, um histórico que eles não têm.

## Variáveis

| Critério pede | Variável usada | Observação |
|:---|:---|:---|
| padrão de transações | `length` | rodadas de mistura de moedas (0 a 144) |
| padrão de transações | `weight` | fusão de moedas, em fração |
| padrão de transações | `count` | fusão de moedas, em transações |
| padrão de transações | `looped` | ciclos de divisão e junção |
| padrão de transações | `neighbors` | transações que pagam o endereço |
| padrão de transações | `income_btc` | valor recebido no dia, em BTC (`income` / 10⁸) |
| — | `tipo_endereco` | acrescentada: formato do endereço (P2PKH ou P2SH), em *one-hot* |
| alvo (classificação) | `ransomware` | 1 = ransomware, 0 = `white` |
| validação (agrupamento) | `familia_grupo` | só para conferir os grupos; nunca entra como atributo |

Ficam de fora `address` (o modelo decoraria carteiras), `fonte_rotulo` (vazamento), `mes`,
`dia_semana` e `dias_endereco` (artefatos da amostragem dos `white`).

### Pré-processamento

Feito no notebook [`03-preparacao`](preparacao.md) e aprendido **só no treino**:

- `log1p` seguido de `MinMaxScaler` em `count`, `looped`, `neighbors`, `weight` e `income_btc`,
  que têm cauda muito longa;
- `MinMaxScaler` em `length`, que já é limitada (0 a 144);
- `OneHotEncoder` em `tipo_endereco`, com `handle_unknown="ignore"`.

O desbalanceamento **não** é corrigido na base. Na modelagem:

- os classificadores usam `class_weight="balanced"` ou peso por registro
  (`ClassificadorBalanceado`, para AdaBoost, XGBoost, LightGBM e CatBoost);
- o ajuste usa todos os ransomware do treino e 5% dos `white`
  (`subamostrar_maioria`): são 2,2 milhões de linhas, e 15 modelos com busca em grade não
  caberiam na máquina. A validação e o teste mantêm a **proporção real**.

## Desenho do experimento

```mermaid
flowchart LR
    A["treino 2011–2016<br/>2.215.592 registros"] --> B["amostra de ajuste<br/>todos os ransomware + 5% dos white"]
    A --> C["amostra de validação<br/>10% de cada ano, proporção real"]
    B --> D["janela crescente<br/>ajusta nos anos anteriores"]
    C --> D
    D --> E["valida em 2014, 2015 e 2016<br/>escolhe hiperparâmetros e vencedor"]
    E --> F["reajuste no treino inteiro"]
    F --> G["teste: 2017 inteiro<br/>uma única vez"]
```

A validação é em **janela crescente no tempo** (`divisoes_validacao`, em `src/model/base.py`):
para cada ano de validação, o modelo é ajustado só nos anos **anteriores**. Cada ano tem
famílias diferentes (CryptoWall em 2014–2015, Locky e Cerber em 2016), então a validação mede o
que o teste vai cobrar: reconhecer ransomware num período novo.

!!! warning "Por que não a validação aleatória"
    No 04-1, a mesma árvore de decisão tem PR-AUC de **0,080** com *k-fold* aleatório e de
    **0,036** com a janela crescente. A divisão aleatória promete mais que o dobro do que
    entrega, porque mistura dias da mesma campanha entre ajuste e validação.

## Técnica e resultados

### Classificação (04-1)

**Técnica.** Quinze classificadores, cada um com uma grade pequena de hiperparâmetros, escolhidos
pela PR-AUC média nas três rodadas da janela crescente (`GridSearchCV` com `cv=rodadas`):

- **lineares:** regressão logística, Perceptron e LDA;
- **outros:** QDA, Naive Bayes (`ComplementNB`), KNN e SVM (RBF, treinado em até 8.000 registros);
- **árvores:** árvore de decisão, floresta aleatória e Extra Trees;
- ***boosting*:** AdaBoost, XGBoost, LightGBM e CatBoost;
- **rede neural:** MLP.

A referência é o `DummyClassifier`, que responde sempre `white`: acurácia de 0,991, recall 0 e
PR-AUC igual à fração de ransomware (0,009).

| Modelo | PR-AUC na validação (média ± desvio) |
|:---|:-:|
| **KNN** (k = 45) | **0,053 ± 0,028** |
| Extra Trees | 0,050 ± 0,027 |
| MLP | 0,049 ± 0,027 |
| floresta aleatória | 0,049 ± 0,027 |
| CatBoost | 0,049 ± 0,026 |
| XGBoost, LightGBM, AdaBoost, árvore | 0,046 a 0,048 |
| SVM | 0,038 |
| LDA, regressão logística, QDA, Perceptron, Naive Bayes | 0,025 a 0,032 |

Os nove primeiros ficam dentro de um desvio uns dos outros: é um **empate técnico**. Os modelos
lineares ficam atrás, o que indica que as classes não se separam por fronteiras retas.

**Resultado no teste (2017, 368.485 registros, 3.486 de ransomware):**

| Métrica | KNN | Acaso / referência |
|:---|:-:|:-:|
| PR-AUC | **0,025** | 0,009 |
| recall (ransomware), corte padrão | 0,341 | 0 |
| precisão (ransomware), corte padrão | 0,026 | — |
| acurácia balanceada | 0,611 | 0,500 |
| acurácia (só para comparar) | 0,875 | 0,991 |

- **Por endereço:** recall de 0,340 nos endereços novos (3.423 registros) e de 0,413 nos já
  vistos no treino (63). O modelo não depende de reconhecer endereços repetidos.
- **Por família:** recall de 0,342 no Cerber (3.180 registros) e de 0,75 no Locky (40). Nas
  famílias inéditas, que são poucas, o recall foi de 0,107 no WannaCry (28 registros) e de 0,857
  no XLockerv5.0 (7).
- **Importância por permutação:** `income_btc` é de longe o atributo mais usado, seguido de
  `weight`, `neighbors` e `tipo_endereco`. `count`, `length` e `looped` quase não mudam a
  PR-AUC.

![Comparação dos classificadores](imagens/modelagem/classificacao/comparacao_modelos.png)

![Curva precisão-recall no teste](imagens/modelagem/classificacao/curva_pr.png)

### Classificação por família (04-1, seção 8)

**Problema.** Dado que o endereço é ransomware, de qual família ele é? O alvo é a
`familia_grupo`: as 8 famílias com pelo menos 200 registros e `outras`.

**Por que outra divisão.** Na divisão no tempo, CryptoWall, CryptoLocker e CryptXXX não têm
nenhum registro em 2017, e o teste é 91% Cerber: não há como avaliar as famílias. A divisão é
**por endereço** (`StratifiedGroupKFold`): todos os dias de um endereço ficam do mesmo lado, e a
proporção das famílias se mantém. Dos 38.794 registros de ransomware (20.823 endereços), um quinto
dos endereços fica para o teste (7.737 registros).

**Técnica.** Regressão logística, KNN, árvore, floresta e LightGBM, com pesos por classe,
escolhidos pelo **F1-macro** médio numa validação cruzada de 5 grupos, também por endereço. A
referência é responder sempre a família mais comum.

| Modelo | F1-macro na validação |
|:---|:-:|
| **LightGBM** | **0,458 ± 0,009** |
| floresta aleatória | 0,457 ± 0,010 |
| árvore de decisão | 0,422 ± 0,009 |
| KNN | 0,377 ± 0,008 |
| regressão logística | 0,216 ± 0,004 |

**Resultado no teste:** F1-macro de **0,455** contra **0,054** do trivial; acurácia balanceada de
0,503 contra 0,111. As famílias grandes são bem reconhecidas: recall de 0,915 no CryptXXX, de 0,837
no Cerber, de 0,807 no Locky e de 0,576 no CryptoWall. As pequenas, não: 0,036 no DMALocker
(28 registros no teste) e 0,200 em `outras`.

!!! warning "Ressalva"
    Cada família viveu numa época (veja a [análise exploratória](analise-exploratoria.md)). A data
    não entra como atributo, mas o comportamento de uma época (valores de resgate, uso da rede)
    pode ajudar a reconhecer a família. Este resultado mede **reconhecer famílias conhecidas**, e
    não prever famílias futuras.

![Matriz de confusão por família](imagens/modelagem/classificacao/matriz_confusao_familias.png)

### Regressão (04-2)

**Técnica.** Alvo: `income_btc` em BTC, da base tratada; atributos: os outros sete (sem o
`income_btc` escalonado). Dois *baselines* (média e mediana do treino) e dezessete regressores:

- **lineares:** linear, polinomial de grau 2, Ridge, Lasso, Elastic Net, Poisson, bayesiana e
  quantílica;
- **outros:** SVR, KNN, árvore, floresta, HistGB, XGBoost, LightGBM, MLP e processo gaussiano.

Quase todos aprendem o alvo em `log1p` (`TransformedTargetRegressor`). O ajuste usa 5% do treino,
a mesma janela crescente e 50.000 registros de 2017 no teste. O critério é o **MAE**, em BTC.

| | MAE (BTC) | RMSE | R² |
|:---|:-:|:-:|:-:|
| regressão quantílica (vencedora), teste | **17,17** | 342,7 | 0,014 |
| mediana do treino, teste | 17,40 | 345,6 | −0,002 |

O vencedor reduz o MAE da mediana em só **1,3%**, e o R² fica perto de zero. As medidas de
transação quase não explicam o valor recebido. Metade dos registros tem erro de até 1,99 BTC. Os
atributos que mais pesam são `neighbors`, `length` e `weight`.

### Agrupamento (04-3)

**Técnica.** Agrupamento pelas 6 medidas de comportamento. O `tipo_endereco` fica de fora: com
ele, os grupos repetem o tipo de endereço (ARI 0,153) em vez do comportamento.

- **Escolha de k:** K-means de k = 2 a 12, por inércia, silhueta, Davies-Bouldin e
  Calinski-Harabasz, numa amostra de 100 mil registros. A maior silhueta é em **k = 3 (0,724)**.
- **Disputa entre 12 algoritmos** numa amostra de 4.000 registros: K-means, hierárquico, DBSCAN,
  HDBSCAN, mistura gaussiana, BIRCH, K-Medoids, Fuzzy C-Means, SOM, OPTICS, Mean Shift e
  Spectral.
  - Os parâmetros de cada um saem pela silhueta, e a estabilidade em 10 subamostras de 80%.
  - Só pela forma, vence o DBSCAN, mas ele deixa 13,4% dos registros como ruído. Com os limites
    de negócio (até 5% de ruído e o maior grupo com até 90%), vence o HDBSCAN.
  - O notebook segue com o **K-means**, que tem `predict` barato, escala para a base inteira e
    tem silhueta próxima (0,734 contra 0,780 do HDBSCAN).

**Resultado.** Os grupos aprendidos até 2016 **generalizam**: silhueta de 0,720 no treino e de
0,789 no teste (2017). Mas eles **não reproduzem as famílias**: o ARI com `familia_grupo` e com
ransomware × `white` fica em 0,000.

| Grupo | Treino | Perfil (medianas) | % ransomware (treino · teste) |
|:---|:-:|:---|:-:|
| G0 | 74,8% | 1 transação, sem ciclos, 2,52 BTC, `length` 4 | 1,58 · 1,05 |
| G1 | 15,0% | 1.450 transações, sem ciclos, 1,88 BTC, `length` 144 | 2,14 · 0,71 |
| G2 | 10,2% | 2.158 transações, 1.894 ciclos, 1,90 BTC, `length` 144 | 0,88 · 0,33 |

Os grupos separam **como** o endereço movimenta moedas (pagamento simples, mistura profunda,
mistura com ciclos), e o ransomware se espalha pelos três na mesma proporção dos `white`. O
DBSCAN marcou como ruído registros sem nenhum ransomware, com valor mediano de 76,6 BTC: o que
foge do padrão são valores altos, e não os resgates.

![Grupos × famílias](imagens/modelagem/agrupamento/grupos_x_familias.png)

### Famílias parecidas (04-5)

**Problema.** Que famílias se comportam de forma parecida? O agrupamento de endereços não responde,
porque todas as famílias se concentram no mesmo grupo. Aqui cada ponto é uma **família inteira**.

**Técnica.** Agrupamento **hierárquico** (ligação média) das 8 famílias com pelo menos 200 registros.
A distância entre duas famílias é a média, nas seis medidas (em `log1p`, padronizadas), da distância
de Wasserstein entre as distribuições. A estabilidade vem de 200 reamostragens por endereço, com a
árvore cortada em três grupos.

| Famílias | Distância | Juntas nas reamostragens | Leitura |
|:---|:-:|:-:|:---|
| **Cerber e CryptXXX** | 0,134 | 100% | parecidas: perto de 1 BTC, `weight` baixo |
| **CryptoWall e CryptoLocker** | 0,249 | 93% | parecidas: cerca de 2 BTC, duas transações |
| DMALocker com CryptoWall | 0,262 | 77,5% | provável |
| Locky, DMALockerv3 e NoobCrypt | — | até 64% | sem par estável |

!!! warning "Ressalva"
    Os dois pares firmes são de famílias **da mesma época**. Parte da semelhança pode vir do preço
    do Bitcoin e do uso da rede no período; o resultado não prova ligação entre os grupos criminosos.

![Dendrograma e distância entre as famílias](imagens/modelagem/familias/dendrograma_familias.png)

### Detecção de anomalias (04-4)

**Técnica.** Detectores ajustados **só com `white`** (2% dos `white` do treino), avaliados pela
PR-AUC contra o rótulo de ransomware, na mesma janela crescente:

- **detectores:** Isolation Forest, LOF, One-Class SVM (`Nystroem` + `SGDOneClassSVM`),
  Elliptic Envelope (após PCA) e Autoencoder;
- **regras estatísticas:** Z-Score e IQR.

O limiar de alarme é o percentil 99 do score nos `white` do treino.

| Detector | AP na validação | ROC-AUC na validação |
|:---|:-:|:-:|
| **LOF** (100 vizinhos) | **0,028** | 0,517 |
| Isolation Forest | 0,026 | 0,433 |
| Autoencoder | 0,026 | 0,407 |
| One-Class SVM | 0,024 | 0,459 |

**Resultado no teste:** AP de 0,007 e ROC-AUC de **0,338**. As duas ficam **abaixo do acaso**
(0,009 e 0,5) e abaixo do *baseline* de uma coluna só (`length`: 0,009 e 0,485). O limiar põe
1,2% dos `white` em alarme, como previsto, mas só 0,3% dos ransomware.

O ransomware é **mais "normal"** que os `white`: resgates têm valores e transações típicos (1 a 10
BTC, uma transação). O Z-Score já mostrava isso: marca 1,18% dos `white` e só 0,14% dos ransomware.
A detecção de anomalias, nesta base, não encontra ransomware.

!!! note "Os alarmes do LOF não são endereços extremos"
    Os 15 registros de maior score no teste são `white` comuns: 1 transação e 1,00 BTC. O LOF
    compara a densidade de cada ponto com a dos vizinhos, e a base tem pilhas de registros quase
    iguais em valores redondos. Quem está ao lado de uma pilha parece isolado em relação a ela, sem
    ser incomum. Numa réplica do LOF com 60 mil `white` de 2017, só 2,5% dos 600 de maior valor
    entraram em alarme.

![Comparação dos detectores](imagens/modelagem/anomalias/comparacao_detectores.png)

## Avaliação do modelo

| Métrica | Leitura | Tarefa |
|:---|:---|:---|
| PR-AUC (*average precision*) | maior é melhor; mede a fila inteira, sem escolher limiar; o acaso é a fração de ransomware | classificação, anomalias |
| recall da classe ransomware | maior é melhor; fração dos ransomware achados | classificação, anomalias |
| precisão da classe ransomware | maior é melhor; fração dos alarmes que é ransomware | classificação |
| ROC-AUC | maior é melhor; 0,5 é o acaso | anomalias |
| MAE, RMSE, MedAE, R² | erros menores são melhores; R² maior é melhor (0 = a média) | regressão |
| silhueta, Calinski-Harabasz | maior é melhor | agrupamento |
| Davies-Bouldin | menor é melhor | agrupamento |
| ARI, AMI | concordância com o rótulo: 0 = acaso, 1 = idênticos | agrupamento (validação) |

!!! warning "Ressalvas de métrica"
    - **Acurácia** engana com 1% de positivos: responder sempre `white` dá 0,991. Ela só aparece
      para comparar.
    - **PR-AUC** depende da fração de positivos: só é comparável entre conjuntos com a mesma
      proporção. Por isso validação e teste mantêm a proporção real.
    - **Precisão e alarmes por dia** valem para a base, que tem 1.000 `white` por dia, e não
      para a rede real.
    - **Silhueta** premia algoritmos que jogam os pontos difíceis no ruído. Por isso há os
      limites de ruído e de tamanho do maior grupo, com a silhueta como desempate.

## Interpretação do resultado

- **O valor recebido é o principal sinal:** o classificador depende sobretudo do `income_btc`, e
  a análise exploratória já mostrava que os resgates se concentram entre 1 e 10 BTC.
- **O sinal é fraco:** o melhor classificador ordena os endereços cerca de 2,7 vezes melhor que o
  acaso no teste (PR-AUC de 0,025 contra 0,009). Isso não basta para uma fila de investigação
  sem muitos alarmes falsos (veja a [avaliação](avaliacao.md)).
- **Por família, o sinal é forte:** dado que é ransomware, as famílias grandes são reconhecidas
  pelo comportamento (F1-macro de 0,455 contra 0,054 do trivial), com a ressalva da época.
- **Perfis existem, mas não são de ransomware:** os três grupos descrevem formas de movimentar
  moedas, comuns a `white` e ransomware.
- **Duas duplas de famílias se parecem:** Cerber e CryptXXX, e CryptoWall e CryptoLocker, com a
  ressalva de que cada dupla é da mesma época.
- **Ransomware não é anomalia nessas medidas:** ele se parece com o pagamento típico. Já os
  alarmes do LOF refletem os valores redondos repetidos na base, e não comportamento extremo.

Os nomes dos grupos (`G0 · 2,52 BTC · 1 tx`) seguem uma regra explícita: o número do grupo, a
mediana do valor recebido e a mediana de transações.

## Saídas

| Arquivo | Conteúdo |
|:---|:---|
| `models/classificacao_ransomware.joblib` | KNN vencedor e lista de atributos; usado pelos notebooks 05 e 06 |
| `models/metricas_classificacao.json` | validação de todos os modelos, notas no teste, recall por família e por endereço, e a classificação por família |
| `models/regressao_income.joblib`, `metricas_regressao.json` | regressão quantílica e métricas |
| `models/agrupamento_enderecos.joblib`, `metricas_agrupamento.json` | `Pipeline` com seleção das colunas e K-means (k = 3); nomes e perfis dos grupos |
| `models/anomalia_enderecos.joblib`, `metricas_anomalia.json` | LOF, limiar e métricas |
| `docs/imagens/modelagem/<tarefa>/*.png` | figuras de cada notebook |

Os arquivos de `models/` não são versionados: executar os notebooks os recria. As figuras de
`docs/imagens/modelagem/` são versionadas, para aparecerem no site e no GitHub.
