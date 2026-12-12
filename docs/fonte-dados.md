# Fonte de dados

Esta página descreve **de onde vêm os dados** do projeto: a origem, a organização, o grão de cada registro e o dicionário resumido das variáveis.

## Origem

Os dados vêm do **BitcoinHeist Ransomware Address Dataset**, publicado no **UCI Machine Learning Repository (ID 526)** sob licença **CC BY 4.0**. O download é feito diretamente em formato ZIP contendo o CSV consolidado.

```text
https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset
└── data/raw/BitcoinHeistData.csv (cópia local imutável)
```

### Extração vigente

A extração utilizada é o arquivo único `BitcoinHeistData.csv` (~225 MB / 235.882.597 bytes), detalhado integralmente em `references/dicionario-dados.md`.

| Coluna | Conteúdo |
|:---|:---|
| `address` | Endereço da carteira Bitcoin analisada (identificador — removido antes da modelagem) |
| `year` | Ano da janela observada (a fonte descreve 2009 a 2018; os registros vão de 2011 a 2018) |
| `day` | Dia do ano (1 a 365) |
| `length` | Nº de rodadas de mistura (*mixing rounds*) na maior cadeia acíclica até o endereço |
| `weight` | Soma da fração de moedas acumuladas por comportamento de fusão (*merge*) |
| `count` | Quantidade de transações envolvidas no padrão de fusão (*merge*) |
| `looped` | Quantidade de transações com comportamento cíclico (*split → paths → merge*) |
| `neighbors` | Nº de transações vizinhas de entrada na janela de 24 horas |
| `income` | Total de moedas recebidas pelo endereço na janela, em **satoshis** (`1 BTC = 10^8 satoshis`) |
| `label` | Nome da família de ransomware (ex.: `CryptXXX`, `CryptoLocker`) ou `white` |

## Organização da origem

O conjunto é disponibilizado como uma tabela única desnormalizada (CSV), sem particionamento em diretórios na origem.

| Característica | Valor |
|:---|---:|
| Partições na origem | 1 (arquivo único) |
| Arquivos | 1 (`BitcoinHeistData.csv`) |
| Registros esperados | 2.916.697 |
| Colunas | 10 |
| Volume em disco (CSV) | ~225 MB |
| Período | 2009 a 2018 segundo a fonte; registros de janeiro de 2011 a novembro de 2018 |

## Grão e conteúdo

Cada linha é um(a) **endereço Bitcoin observado em uma janela de 24 horas** (`address` + `year` + `day`).

A tabela é **achatada**, combinando a dimensão de identificação (`address`), a dimensão temporal (`year`, `day`), o rótulo de classificação (`label`) e as métricas estruturais do grafo de transações.

As métricas numéricas principais são:

| Métrica | Descrição |
|:---|:---|
| `income` | Volume recebido na janela de 24h, em **satoshis** |
| `weight` | Fração acumulada de moedas via padrões de fusão (*merge*) |
| `count` | Contagem de transações de fusão (*merge*) |
| `length` | Comprimento da maior cadeia de mistura (*mixing*) |
| `looped` | Contagem de transações em ciclo (*loop*) |
| `neighbors` | Contagem de transações vizinhas de entrada |
