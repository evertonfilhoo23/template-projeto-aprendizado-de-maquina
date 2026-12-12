# Preparação dos dados

Esta página descreve **o que foi feito com os dados** entre a origem (`data/raw`) e a base que
a modelagem consome (`data/processed`): as correções da base, as variáveis derivadas, a divisão
no tempo e o escalonamento.

A preparação está em dois notebooks:

- `notebooks/02-ajustes-dados.ipynb`: corrige a base e grava a
  **base tratada**, em unidades de negócio (BTC, transações);
- `notebooks/03-preparacao.ipynb`: define o papel de cada coluna,
  divide os registros no tempo e grava a **base preparada**, com os atributos escalonados.

As regras reutilizáveis (fonte e família do rótulo, tipo de endereço, data, faixas) estão em
`src/data/bitcoinheist.py`, com testes em
`tests/test_bitcoinheist.py`.

## Arquitetura em camadas

```mermaid
flowchart TD
    A["UCI ID 526<br/>BitcoinHeistData.csv"] -->|"download"| B
    B["data/raw/BitcoinHeistData.csv<br/>2.916.697 registros, imutável"] -->|"02-ajustes-dados"| C
    C["bitcoinheist_tratado.parquet<br/>2.916.693 registros, 22 colunas"] -->|"03-preparacao"| D
    D["bitcoinheist_preparado.parquet<br/>chaves, conjunto, 8 atributos escalonados, alvos"]
    C -->|"03-preparacao"| E["models/preprocessador_bitcoinheist.joblib<br/>ajustado só no treino"]
```

| Camada | Arquivo | Papel |
|:---|:---|:---|
| Bruta | `data/raw/BitcoinHeistData.csv` | cópia imutável da origem |
| Tratada | `data/processed/bitcoinheist_tratado.parquet` | base corrigida, em unidades de negócio, com as variáveis derivadas |
| Preparada | `data/processed/bitcoinheist_preparado.parquet` | chaves, `conjunto`, `endereco_no_treino`, atributos escalonados e alvos |
| Dicionário | `data/processed/dicionario_preparado.csv` | tipo, papel e motivo de cada coluna |
| Divisão | `data/processed/split_temporal.json` | anos de treino, teste e monitoramento |
| Pré-processador | `models/preprocessador_bitcoinheist.joblib` | o `ColumnTransformer` ajustado no treino, reusado na implantação |

Os arquivos de `data/` e `models/` não são versionados: rodar os notebooks 00 a 03 os recria.

## Ajustes na base (`02-ajustes-dados`)

| Ajuste | Registros | Motivo |
|:---|---:|:---|
| `label` separado em `fonte_rotulo` e `familia`; grafias da mesma família unificadas (`montrealJigSaw` e `paduaJigsaw`) | 2 com grafia unificada | O `label` junta quem identificou o endereço (a fonte) e a família. A fonte só existe para ransomware e entregaria a resposta ao modelo |
| Removidos os endereços `unknown` | 4 removidos | Não são endereços válidos (todo endereço da base começa com `1` ou `3`) e recebem milhares de BTC num dia: parecem um agregado da coleta. São todos `white` |
| CryptoLocker anterior a setembro de 2013 marcado com `rotulo_suspeito = 1` | 2.616 marcados | O CryptoLocker surgiu em setembro de 2013. O rótulo é do endereço, não do dia: os dias anteriores ao ataque não podem ser pagamento de resgate. Os registros ficam na base, mas saem do treino |
| Regras de consistência conferidas | nenhuma violação | Sem ausentes, sem linha repetida (endereço + ano + dia), `length` par de 0 a 144, `looped` ≤ `count`, `income` ≥ 0,3 BTC, um rótulo por endereço |

As famílias parecidas apontadas pelo `rapidfuzz` (como `DMALocker` e `DMALockerv3`) foram
mantidas separadas: têm períodos de atividade diferentes.

### Variáveis derivadas

| Variável | Regra | Para quê |
|:---|:---|:---|
| `ransomware` | 1 se o `label` não é `white` | alvo binário da classificação |
| `familia` | `label` sem o prefixo da fonte | família de ransomware (`white` para os demais) |
| `familia_grupo` | famílias com pelo menos 200 registros; as demais em `outras` | alvo multiclasse com classes que dá para aprender (8 famílias + `outras` + `white`) |
| `income_btc` | `income` / 100.000.000 | valor recebido em BTC, legível |
| `data`, `mes`, `dia_semana` | 1º de janeiro do `year` + `day` − 1 dias | divisão no tempo e gráficos |
| `tipo_endereco` | 1º caractere do endereço: `1` = P2PKH, `3` = P2SH | atributo do modelo |
| `faixa_income`, `faixa_length` | escalas ordinais do dicionário (`escala.csv`) | interpretação |

A `dias_endereco` (em quantos dias o endereço aparece), usada na análise exploratória, **não**
entra na base: ela separa as classes por causa da amostragem dos `white` (1.000 sorteados por
dia), e não pelo comportamento do endereço.

## Papel de cada coluna (`03-preparacao`, seção 1)

| Papel | Colunas | Motivo |
|:---|:---|:---|
| chave | `address`, `year`, `day`, `data` | identificam o registro; `address` nunca entra no modelo (ele decoraria carteiras) |
| entrada | `length`, `weight`, `count`, `looped`, `neighbors`, `income_btc`, `tipo_endereco` | comportamento do endereço no dia |
| alvo | `ransomware`, `familia`, `familia_grupo` | cada tarefa escolhe o seu; nenhum entra como atributo |
| excluída | `fonte_rotulo` | **vazamento**: só existe para ransomware |
| excluída | `mes`, `dia_semana` | **artefato da amostragem**: 98,6% dos dias têm exatamente 1.000 `white`, então a distribuição deles no calendário foi decidida por quem montou a base |
| excluída | `income`, `faixa_income`, `faixa_length` | repetem `income_btc` e `length` em outra escala (as faixas ficam para interpretar) |
| excluída | `label`, `rotulo_suspeito` | rótulo bruto e marca de controle |

## Divisão no tempo (`03-preparacao`, seção 2)

O modelo vai julgar endereços de um período que **não viu**, e as famílias mudam de um ano para
o outro. A divisão aleatória misturaria dias da mesma campanha (e do mesmo endereço) entre treino
e teste, e a nota sairia otimista.

| Conjunto | Anos | Registros | Ransomware | Uso |
|:---|:---|---:|---:|:---|
| `treino` | 2011 a 2016 | 2.215.592 | 35.308 (1,59%) | ajustar o pré-processamento e os modelos |
| `teste` | 2017 | 368.485 | 3.486 (0,95%) | avaliar, uma única vez, no fim |
| `monitoramento` | 2018 | 330.000 | 3 | simular o uso (notebook 06) |
| `excluido` | — | 2.616 | 2.616 | os rótulos suspeitos de CryptoLocker |

2018 não serve como teste: tem só 3 registros de ransomware. A divisão fica gravada em
`split_temporal.json`, para que todas as tarefas usem os mesmos anos.

!!! warning "O que o teste mede"
    O teste é sobretudo **famílias conhecidas num período novo**: o Cerber é cerca de 91% do
    ransomware de 2017, e o modelo o viu em 2016. As famílias inéditas (`CryptConsole`,
    `WannaCry`, `XLocker`, `XLockerv5.0`) somam só 43 registros (1,2% do ransomware do teste).
    A **classificação por família não funciona nessa divisão**: CryptoWall, CryptoLocker e
    CryptXXX não têm nenhum registro em 2017.

A coluna `endereco_no_treino` marca os registros cujo endereço já aparecia no treino. No teste
são 4.962 registros (1,35%), dos quais só 63 são ransomware: quase todo o ransomware de 2017 vem
de **endereços novos**.

## Desbalanceamento (`03-preparacao`, seção 3)

Responder sempre `white` acerta 99,05% do teste e não acha nenhum ransomware. O desbalanceamento
**não é corrigido na base**: reamostrar é decisão de modelagem e só pode ser feita no treino.
A modelagem usa peso por classe e subamostragem dos `white` no ajuste, e é avaliada pela
**PR-AUC** e pelo recall, nunca pela acurácia.

## Escalonamento e codificação (`03-preparacao`, seção 4)

As medidas do grafo têm cauda muito longa: no treino, a mediana do `income_btc` é 2,3 BTC e o
máximo, 499.644 BTC. Com o `MinMaxScaler` sozinho, quase todos os registros ficam espremidos
perto de 0; com `log1p` antes, eles se espalham. A mediana escalonada do `income_btc` passa de
0,0000 para 0,0724.

| Grupo | Colunas | Passos | Por quê |
|:---|:---|:---|:---|
| Discretas de cauda longa | `count`, `looped`, `neighbors` | `log1p` → `MinMaxScaler` | cauda longa |
| Contínuas de cauda longa | `income_btc`, `weight` | `log1p` → `MinMaxScaler` | cauda longa |
| Limitada | `length` | `MinMaxScaler` | já varia numa faixa fixa (0 a 144) |
| Nominal | `tipo_endereco` | `OneHotEncoder(handle_unknown="ignore")` | categorias sem ordem; um formato novo vira uma linha de zeros em vez de erro |

O pré-processador é ajustado **só no treino** e aplicado a todos os conjuntos. Fora do treino,
215 registros (0,031%) têm algum atributo acima de 1: endereços com mais movimento do que
qualquer um do treino. Eles não são cortados.

Resultado: **8 atributos** (`count`, `looped`, `neighbors`, `weight`, `income_btc`, `length`,
`tipo_endereco_P2PKH`, `tipo_endereco_P2SH`), todos entre 0 e 1 no treino.

## Como cada tarefa usa a base preparada

| Tarefa | Linhas | Alvo |
|:---|:---|:---|
| 04-1 · Classificação | `treino` para ajustar, `teste` para avaliar | `ransomware` |
| 04-2 · Regressão | `treino` e `teste` | `income_btc` em BTC, da base tratada |
| 04-3 · Agrupamento | `treino`, sem os alvos | nenhum; `familia_grupo` só para validar os grupos |
| 04-4 · Anomalias | `white` do `treino` | nenhum; `ransomware` só para medir |
| 06 · Implantação | `monitoramento` | alarmes e mudança dos dados em 2018 |

Os registros `excluido` não entram em nenhuma tarefa.
