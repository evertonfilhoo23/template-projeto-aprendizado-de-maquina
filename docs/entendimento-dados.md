# Entendimento dos dados

Esta página responde a três perguntas sobre o conjunto de dados: **o que existe**, **em que
qualidade** e **o que isso impede ou permite** dentro dos objetivos do projeto.

## Dados iniciais

Os dados vêm da camada bruta imutável `data/raw/BitcoinHeistData.csv` (2.916.697 registros,
10 colunas, sem ausentes), analisada nos notebooks:

- `notebooks/00-dicionario-dados.ipynb`: significado, faixa,
  cardinalidade, ausentes e tipo de cada coluna;
- `notebooks/01-analise-exploratoria.ipynb`: o roteiro de
  oito etapas da [análise exploratória](analise-exploratoria.md).

O dicionário completo está em
`references/dicionario-dados.md`.

## Descrição dos dados

### Grão

Cada linha é um **endereço Bitcoin em um dia** (identificado por `address` + `year` + `day`).
Não há linha repetida para essa chave.

A tabela é **achatada**: reúne identidade, tempo, métricas do grafo de transações e rótulo numa
única estrutura.

### Grupos de colunas

| Dimensão | Colunas |
|:---|:---|
| Identificação | `address` |
| Temporal | `year`, `day` (e `data` derivada na preparação) |
| Rótulo | `label` (fonte + família, ou `white`) |
| Métricas de grafo e valor | `length`, `weight`, `count`, `looped`, `neighbors`, `income` (satoshis) |

### Cobertura frente aos critérios de sucesso

| Requisito | Situação |
|:---|:---|
| 1. Detecção supervisionada de ransomware | **atendida**: há rótulo binário e por família, e `year`/`day` para a divisão no tempo |
| 2. Agrupamento e detecção de anomalias sem rótulos | **atendida**: as métricas numéricas permitem agrupar e detectar anomalias após `log1p` e escalonamento |
| 3. Mapeamento temporal das famílias | **atendida**, com ressalva: o período real vai de janeiro de 2011 a novembro de 2018, e não de 2009 |

## Qualidade dos dados

### Ausência e consistência

Não há valores ausentes. O notebook 02 confere as regras que a definição da base garante, e todas
passam: endereço começa com `1` ou `3`, `length` par de 0 a 144, `weight` > 0, `count` ≥ 1,
`looped` ≤ `count`, `neighbors` ≥ 1, `income` ≥ 0,3 BTC, `day` de 1 a 365, um único rótulo por
endereço.

### Problemas encontrados

| Problema | Registros | Tratamento ([preparação](preparacao.md)) |
|:---|---:|:---|
| `address = unknown`, com milhares de BTC num dia | 4 | removidos (todos `white`) |
| CryptoLocker antes de setembro de 2013, quando a família surgiu | 2.616 | marcados como `rotulo_suspeito` e fora do treino |
| mesma família com grafias diferentes (`JigSaw`, `Jigsaw`) | 2 | grafia unificada |

### Achados que mudam a análise

1. **Desbalanceamento extremo:** 1,42% de ransomware. A acurácia é descartada; as métricas são
   **PR-AUC** e **recall** da classe positiva.
2. **Amostragem artificial dos `white`:** 98,7% dos dias têm exatamente 1.000 `white`. A
   prevalência da base não é a da rede, e variáveis de calendário (`mes`, `dia_semana`) e de
   repetição (`dias_endereco`) refletem a amostragem, não o comportamento.
3. **Assimetria forte:** `income` e `weight` têm cauda longuíssima (assimetria de 228 e 243). Sem
   `log1p`, os métodos baseados em distância ficam dominados pelos extremos.
4. **Identificador `address`:** usá-lo como atributo faria o modelo decorar carteiras. Fica de
   fora da modelagem.
5. **Risco de vazamento temporal:** embaralhar põe dias da mesma campanha no treino e no teste. A
   divisão é cronológica.
6. **Vazamento pela fonte do rótulo:** `fonte_rotulo` (`princeton`, `montreal`, `padua`) só existe
   para ransomware. Fica de fora da modelagem.

## Dimensões derivadas

| Variável | Descrição | Regra |
|:---|:---|:---|
| `data` | data calendário do registro | 1º de janeiro do `year` + `day` − 1 dias |
| `ransomware` | indicador binário | 1 se `label` ≠ `white` |
| `familia`, `familia_grupo` | família sem o prefixo da fonte; famílias raras em `outras` | `src/data/bitcoinheist.py` |
| `income_btc` | valor recebido em BTC | `income` / 100.000.000 |
| `tipo_endereco` | formato do endereço | 1º caractere: `1` = P2PKH, `3` = P2SH |
| `faixa_income` | porte do valor recebido | até 1 < 1 a 10 < 10 a 100 < 100 a 1.000 < acima de 1.000 BTC |
| `faixa_length` | profundidade da mistura | sem mistura (0) < curta < média < longa < teto (144) |

## Limitações

1. **Amostragem artificial da classe `white`:** a rede tem centenas de milhares de endereços
   ativos por dia, mas a base limita os `white` a 1.000 por dia. Taxas absolutas (precisão,
   alarmes por dia) não valem para a rede real sem recalibração.
2. **Rótulo ruidoso:** `white` significa "não identificado como ransomware", não "benigno".
   Anomalias entre os `white` não podem ser confirmadas sem investigação externa na blockchain.
3. **Poucos atributos:** só seis medidas de comportamento por endereço e dia, que sozinhas
   separam pouco as classes (achado 6 da [análise exploratória](analise-exploratoria.md)).
