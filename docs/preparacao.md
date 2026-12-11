# Preparação dos dados

Esta página descreve **o que foi feito com os dados** entre a origem (`data/raw`) e a base pronta para modelagem (`data/processed`), documentando limpeza, transformações e divisão temporal.

## Arquitetura em camadas

```mermaid
flowchart TD
    A["UCI ID 526<br/>BitcoinHeistData.csv (~225 MB)"] -->|"download manual"| B
    B["data/raw/BitcoinHeistData.csv<br/>cópia imutável"] -->|"03_limpeza + 04_transformacao"| C
    C["data/processed/bitcoinheist_train.parquet<br/>anos <= 2016"]
    B -->|"03_limpeza + 04_transformacao"| D
    D["data/processed/bitcoinheist_test.parquet<br/>anos > 2016 (2017–2018)"]
```

| Camada | Diretório / Arquivo | Papel |
|:---|:---|:---|
| Bruta | `data/raw/BitcoinHeistData.csv` | Cópia imutável da origem |
| Curada (Treino) | `data/processed/bitcoinheist_train.parquet` | Dados limpos e transformados até `2016` |
| Curada (Teste) | `data/processed/bitcoinheist_test.parquet` | Dados limpos e transformados de `2017–2018` |

## Regras de limpeza (`03_limpeza_dados.ipynb`)

| Regra aplicada | Motivo |
|:---|:---|
| Auditoria de nulos e infinitos (`isna`, `np.isinf`) | Garantir integridade numérica antes de padronizações e modelos |
| Remoção de duplicados exatos (`drop_duplicates()`) | Evitar peso artificial de registros idênticos e duplicidade entre partições |
| Validação de domínio (`year` em 2011–2018, `day` em 1–366) | Assegurar que a conversão para data calendário não falhe |
| Remoção da coluna `address` (`drop(columns=["address"])`) | Evitar **vazamento de identidade** (o modelo não deve decorar carteiras, e sim aprender o comportamento de transação) |

## Transformações e engenharia de atributos (`04_transformacao_dados.ipynb`)

1. **Construção da data real (`date`):** combinação de `year` e `day` em objeto `datetime64` para análises e cortes cronológicos.
2. **Alvo binário (`is_ransomware`):** `1` quando `label != "white"`, `0` quando `label == "white"`.
3. **Faixa ordinal (`income_faixa`):** conversão de `income` (satoshis) para BTC (`income / 1e8`) e discretização ordenada em `baixo < medio < alto < critico`.
4. **Transformação logarítmica (`log1p`):** criação de `log_length`, `log_weight`, `log_count`, `log_looped`, `log_neighbors` e `log_income` para reduzir a assimetria à direita (*right skewness*).
   - *Decisão sobre outliers:* valores extremos legítimos de resgate não são removidos, pois representam transações reais de alto valor; a atenuação é feita via `log1p`.

## Divisão treino e teste (Anti-vazamento)

Seguindo a **Regra de Ouro** do projeto, a divisão **não é aleatória**:
- **Treino:** registros com `year <= 2016` (`bitcoinheist_train.parquet`).
- **Teste:** registros com `year > 2016`, ou seja, `2017` e `2018` (`bitcoinheist_test.parquet`).

Essa separação garante que os modelos sejam avaliados simulando previsão em períodos futuros, sem vazamento de transações da mesma campanha entre treino e teste.
