# Implementação

Um resultado só é útil quando quem decide consegue acessá-lo. Esta página descreve **como a
entrega chega ao usuário**, como ela é mantida em funcionamento e como o projeto é encerrado.

!!! warning "Situação: protótipo"
    A [avaliação](avaliacao.md) decidiu **iterar**: o classificador ordena melhor que o acaso,
    mas ainda não atende às metas de desempenho. O serviço descrito aqui é um **protótipo**
    funcional, pronto para receber um modelo melhor, e não uma entrega em produção.

## Plano de implantação

A entrega é uma **fila de revisão**: para cada endereço Bitcoin num dia, a probabilidade de ser
ransomware e se ele entra em alarme, do mais para o menos suspeito. O consumidor é o analista de
Compliance, que investiga a fila de cima para baixo.

| Entrega | Consumidor | Meio | Frequência |
|:---|:---|:---|:---|
| fila de endereços com P(ransomware) e alarme | analista de Compliance | arquivo CSV, gerado pela linha de comando ou pelo serviço em Python | a cada lote de dados novos (no protótipo, mensal) |
| resumo de monitoramento de cada lote | equipe de dados | tabela do serviço (`monitoramento()`) | a cada lote |

O serviço está em `src/deployment/classificador.py`
(`ClassificadorEnderecos`) e é demonstrado no notebook
`notebooks/06-implantacao.ipynb`. Ele recebe registros **brutos**, no
formato do BitcoinHeist e sem rótulo, e refaz o caminho do treino:

```mermaid
flowchart LR
    A["registros brutos<br/>address, year, day,<br/>medidas, income"] --> B["tratamento<br/>income_btc, tipo_endereco, data<br/>(regras do notebook 02)"]
    B --> C["pré-processador<br/>log1p + MinMaxScaler + one-hot<br/>(ajustado no 03)"]
    C --> D["classificador<br/>KNN do 04-1"]
    D --> E["limiar da política<br/>P ≥ 0,49 (notebook 05)"]
    E --> F["fila de revisão<br/>CSV para o analista"]
```

A atualização é disparada pela chegada de um lote novo. Pela linha de comando, a partir da raiz
do repositório:

```bash
uv run python -m src.deployment.classificador entrada.csv saida.csv --modelos models
```

O serviço lê três artefatos de `models/`: o pré-processador (notebook 03), o modelo (04-1) e a
política de alarme (05). Sem a política, usa o limiar padrão de 0,5.

### Interface web (Streamlit)

Para quem não usa a linha de comando, o mesmo serviço tem uma interface em
`src/deployment/app.py`:

```bash
uv run invoke app
```

| Aba | O que faz |
|:---|:---|
| Um endereço | formulário com as medidas de um endereço num dia; mostra a P(ransomware), o alarme e os avisos (formato desconhecido, valores fora do treino) |
| Um lote | classifica um CSV enviado, uma amostra de 2018 da base ou um exemplo pequeno; mostra e permite baixar a fila de revisão |
| Monitoramento | avisos do lote, PSI de cada variável contra o treino e a distribuição de P(ransomware) |
| O modelo | modelo, limiar, notas no teste e o confronto com os critérios do notebook 05 |

O app é testado em `tests/test_app.py` (as quatro abas, o formulário e um lote de 2018).

### O protótipo em 2018

O notebook 06 simula o uso com o ano de **2018** (monitoramento), que nenhuma etapa usou, em
11 lotes mensais:

- **produção = treino:** a P(ransomware) do serviço, calculada a partir dos dados brutos, é
  idêntica à do modelo aplicado à base preparada nos 330.000 registros (diferença máxima de 0);
- **volume:** 330.000 registros, 29.711 em alarme (9,0%), de 1.796 a 3.967 por mês;
- **tempo:** mediana de 3 a 4 s por lote de cerca de 30 mil registros (varia entre execuções);
- **entradas inesperadas:** um endereço em formato novo (`bc1…`, Bech32) vira "tipo
  desconhecido" e gera aviso no monitoramento, em vez de quebrar o serviço.

![Alarmes por lote mensal em 2018](imagens/implantacao/alarmes_por_mes.png)

## Monitoramento e manutenção

| O que monitorar | Como | Periodicidade | Ação se desviar |
|:---|:---|:---|:---|
| execução | `monitoramento()`: registros, alarmes e tempo de cada lote | a cada lote | lote com erro ou tempo muito acima da mediana: verificar a origem dos dados |
| volumetria | registros por lote | a cada lote | queda brusca costuma ser falha na coleta, não mudança de comportamento |
| formatos novos | `tipos_endereco_desconhecidos` | a cada lote | endereços Bech32 frequentes: o modelo não os conhece, retreinar com eles |
| valores fora do treino | `registros_fora_da_faixa_do_treino` | a cada lote | aumento contínuo indica mudança no comportamento da rede |
| desvio de distribuição | PSI de cada medida e do tipo de endereço contra o treino | mensal | PSI acima de 0,25: investigar e considerar retreino |
| saída do modelo | PSI da P(ransomware) e alarmes por lote | mensal | fila acima da capacidade combinada: rever o limiar |
| acerto | recall e precisão quando as investigações confirmam os rótulos | trimestral | recall abaixo da meta: retreinar |

Em 2018, o PSI já mostra **mudança** no `count` (0,480) e no `tipo_endereco` (1,097), e
**atenção** no `weight` (0,185), no `income_btc` (0,194) e na própria P(ransomware) (0,232): a
rede de 2018 já não se parece com a do treino.

Quando algo falha, a equipe de dados é acionada. Enquanto o problema não é resolvido, o serviço
não publica fila nova: o analista continua com a última fila válida.

### Retreinamento

O modelo é retreinado:

- **por calendário:** uma vez por ano, porque as famílias de ransomware mudam de um ano para o
  outro;
- **por desvio:** quando duas medidas passam de PSI 0,25 ao mesmo tempo, ou quando a
  P(ransomware) muda de distribuição;
- **por desempenho:** quando o recall medido nas investigações confirmadas cai abaixo da meta.

Para reproduzir o treino:

1. colocar a base nova em `data/raw/`;
2. rodar `uv sync`;
3. executar os notebooks 02, 03, 04-1 (com `RAPIDO = False`) e 05 (com `RAPIDO = False`).

Eles regravam o pré-processador, o modelo e a política em `models/`, que o serviço lê.

## Relatório final

| Artefato | Local |
|:---|:---|
| Relatório final | este site (`uv run invoke docs`), com todas as fases do CRISP-DM; o plugin `print-site` gera a versão para impressão em uma página |
| Notebooks executados | `notebooks/00` a `notebooks/06`, salvos com as saídas da execução completa |
| Apresentação | `docs/apresentacoes/apresentacao-final.pptx` (13 slides, com notas do apresentador) |

## Revisão do projeto

- **O que deu certo:**
  - a divisão no tempo, decidida cedo e aplicada igual em todas as tarefas;
  - as regras de dados em `src/`, com testes;
  - o serviço que refaz o caminho do treino a partir dos dados brutos e confere que dá o mesmo
    resultado;
  - o modo rápido dos notebooks.
- **O que poderia ter sido melhor:**
  - partir de um template de outra base custou uma reescrita grande da modelagem;
  - as duas sequências de notebooks paralelas geraram divisões diferentes até a escolha da
    sequência oficial.
- **O que fazer diferente:**
  - testar cedo, com um modelo simples, se os atributos disponíveis separam as classes, antes de
    investir na comparação de muitos modelos;
  - versionar os resultados principais (métricas em JSON), e não só o código.

Após o encerramento, a manutenção do repositório e o ponto de contato ficam com a **Equipe Perai
Perai**. A base é pública (UCI, CC BY 4.0) e não há dados pessoais.
