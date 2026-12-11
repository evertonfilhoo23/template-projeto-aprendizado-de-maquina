# Implementação

Um resultado só é útil quando quem decide consegue acessá-lo. Esta página descreve **como a
entrega chega ao usuário**, como ela é mantida em funcionamento e como o projeto é encerrado.

A demonstração executável está em `notebooks/06-implantacao.ipynb`, e o código que iria para
produção em
[`src/deployment/`](https://github.com/equipe-perai-perai/ransomware-bitcoinheist/tree/main/src/deployment).

!!! warning "O que está sendo implantado, e o que não está"
    A fase 5 decidiu **iterar**, não implantar como triagem automática
    ([Avaliação dos resultados](avaliacao.md)). O que esta fase entrega é o **caminho de
    produção provado**: um serviço que parte de linhas brutas e reproduz o treino com diferença
    abaixo de 1e-6, com monitoramento e limiar configurável.

    A saída dele é uma **ordem de revisão humana**, e o arquivo
    `models/politica_alarme.json` carrega essa restrição no campo `uso_permitido`. Quem
    carregar o limiar carrega junto o aviso.

## Plano de implantação

A entrega é um **serviço em lote** (*batch*), não uma API em tempo real, por três motivos: o
grão do dado é uma janela de 24 horas (não há decisão a tomar em milissegundos), o consumidor
trabalha por fila e não por consulta, e um lote diário permite revisar o resultado antes de ele
chegar a alguém.

| Entrega | Consumidor | Meio | Frequência |
|:---|:---|:---|:---|
| Fila de endereços ordenada pelo risco | Analista de Compliance e Fraude / Investigação Forense | CSV gerado por `python -m src.deployment.classificador` | diária, por agendamento |
| Painel de monitoramento (avisos + PSI) | Equipe Perai Perai (manutenção) | tabela do `servico.monitoramento()`, um registro por lote | a cada lote |
| Política de alarme | Equipe + Compliance | `models/politica_alarme.json`, gerado pela fase 5 | a cada reavaliação |

```mermaid
flowchart LR
    A["linhas novas<br/>formato do BitcoinHeistData.csv<br/>sem `label`"] --> B["tratamento<br/>src/data/tratamento.py"]
    B --> C["pré-processador do treino<br/>models/preprocessador_*.joblib"]
    C --> D["classificador<br/>models/classificacao_*.joblib"]
    D --> E["limiar<br/>models/politica_alarme.json"]
    E --> F["fila ordenada<br/>CSV para o analista"]
    D --> G["monitoramento<br/>avisos + PSI"]
```

O que dispara a atualização: **chegada de dado novo**, por agendamento diário. O comando é o
mesmo que o notebook 06 executa na seção 6:

```bash
uv run python -m src.deployment.classificador entrada.csv saida.csv
```

Três decisões de implantação que o projeto registra:

1. **nenhuma lógica de dados mora no notebook.** O tratamento está em `src/data/tratamento.py`
   com testes (`tests/test_tratamento.py`), e o serviço em `src/deployment/classificador.py`
   com testes (`tests/test_classificador.py`). O notebook 06 só demonstra;
2. **o limiar não está no código.** Ele vem do arquivo que a fase 5 grava. Trocar a política não
   exige mexer no serviço nem publicar versão nova;
3. **o rótulo é descartado na entrada.** O serviço remove `label` e `is_ransomware` de qualquer
   lote que os traga, antes de qualquer conta — é a forma mais fácil de vazar a resposta para
   dentro da produção sem ninguém notar, e há um teste dedicado a isso.

### A conferência que não pode ser dispensada

A seção 3.1 do notebook 06 parte de **linhas brutas**, refaz o caminho inteiro pelo serviço, e
compara a P(ransomware) com a que o notebook obtém a partir da base preparada. A diferença tem
de ficar abaixo de 1e-6, e há um `assert` para isso.

É a verificação mais importante desta fase. Um erro de implantação — uma transformação aplicada
fora de ordem, uma coluna trocada, uma escala reajustada em produção — não gera exceção: gera
**outro número plausível**. Sem essa comparação, ninguém descobriria.

Foi assim que dois defeitos reais apareceram neste projeto: um pré-processador que exigia a
coluna do alvo para transformar, e um artefato que gravava a ordem das classes de um jeito que
levaria quem o carregasse a ler P(white) como P(ransomware). Os dois estão descritos na revisão
de processo da [avaliação](avaliacao.md).

### A tela da fila

O serviço entrega um CSV, e CSV ninguém lê de bom grado. `src/deployment/app.py`
(`uv run invoke app`) é a tela mínima em volta dele: recebe um CSV de endereços brutos, chama o
mesmo `ClassificadorEnderecos`, mostra a fila ordenada, o limiar em vigor e os avisos de
monitoramento do lote, e deixa baixar a fila inteira.

Duas decisões de projeto nessa tela merecem registro, porque é nela que uma pessoa decide o que
investigar:

- **o aviso vem antes da tabela.** A primeira coisa na página é quanto da fila é ruído, não a
  fila. Uma tela que esconde o próprio limite é pior que não ter tela;
- **nenhum número é escrito à mão.** A frase do aviso lê a precisão e o recall do
  `models/metricas_classificacao.json`; sem o arquivo, ela diz que a medida não existe, em vez
  de repetir um valor de uma execução antiga. `tests/test_app.py` cobra isso.

## Monitoramento e manutenção

Em produção ninguém tem o rótulo, então não há como medir precisão no dia a dia. O que se
monitora é se **a entrada continua parecida com o treino** — porque, quando ela deixa de
parecer, o modelo passa a extrapolar e nenhuma métrica avisa sozinha.

| O que monitorar | Como | Periodicidade | Ação se desviar |
|:---|:---|:---|:---|
| **Execução** | código de retorno do comando e a linha impressa com o total de endereços | a cada lote | reprocessar; se falhar duas vezes, acionar a equipe de manutenção |
| **Volumetria** | coluna `enderecos` do `servico.monitoramento()` | a cada lote | queda brusca é falha de origem, não mudança de comportamento: conferir a coleta antes do modelo |
| **Linhas atrasadas** | coluna `linhas_atrasadas` (datas anteriores ao último lote) | a cada lote | investigar a coleta; o modelo não é afetado, a ordem da fila é |
| **Extrapolação** | `enderecos_fora_da_faixa_do_treino` e `colunas_fora_da_faixa` (valores acima do máximo do treino, que o `MinMaxScaler` revela) | a cada lote | acima de ~1% dos endereços, revalidar; a coluna apontada diz o que mudou |
| **Desvio de distribuição** | **PSI** das seis métricas e de `income_faixa`, contra os anos de treino (`src/deployment/monitoramento.py`) | semanal | PSI de 0,10 a 0,25: atenção e acompanhamento; acima de 0,25: revalidar antes de confiar na fila |
| **Faixa de valor vazia** | `income_faixa_vazia` | a cada lote | indica `income` fora dos cortes fixos: conferir a unidade (satoshis, não BTC) |
| **Taxa de alarme** | `alarmes` ÷ `enderecos` | a cada lote | muito acima do esperado pelo limiar significa deriva ou limiar desatualizado |

!!! info "Quem é acionado, e o que acontece enquanto o problema não é resolvido"
    O responsável é a **Equipe Perai Perai** (manutenção), com a Área de Compliance e Fraude
    como consumidora. Enquanto um lote não é processado, **não há fila nova** — e isso é o
    comportamento desejado: entregar uma fila construída sobre dado suspeito é pior que não
    entregar fila. O analista continua com a fila do último lote válido, e a data dela está na
    coluna `data_mais_recente` do painel.

### Retreinamento

Três gatilhos, em ordem de prioridade:

1. **por desvio de distribuição**: PSI acima de 0,25 em qualquer das seis métricas, sustentado
   por mais de um lote. É o gatilho que chega primeiro, porque não depende de rótulo;
2. **por calendário**: anualmente, no mínimo. A distribuição da P(ransomware) muda entre anos
   nesta base — a fase 5 mostra que o limiar escolhido em 2016 não gera o mesmo número de
   alarmes em 2017 —, então o **limiar é recalibrado todo ano** mesmo sem retreino do modelo;
3. **por rotulagem nova**: quando chegarem endereços rotulados de famílias que não estavam no
   treino. É o gatilho mais valioso e o menos previsível.

Para reproduzir o treino são necessários: `data/raw/BitcoinHeistData.csv` (reprodutível por
`python -m src.data.download`), os notebooks 02 e 03 executados com `RAPIDO = False` (geram
`data/processed/` e o pré-processador), e o 04-1 com `RAPIDO = False` (gera o modelo e as
métricas). A ordem importa e está no [README](https://github.com/equipe-perai-perai/ransomware-bitcoinheist#utilização).

!!! warning "Calibração de probabilidade"
    As probabilidades do modelo estão calibradas para a prevalência **do arquivo**, e a base
    limita `white` a 1.000 endereços por dia contra centenas de milhares reais na rede. Usar a
    P(ransomware) como probabilidade real superestimaria o risco por ordens de grandeza. Ela
    serve para **ordenar**, e o limiar é um corte na ordem — não uma probabilidade de negócio.
    Está registrado como pendência nos [critérios de sucesso](criterios-sucesso.md).

## Relatório final

| Artefato | Local |
|:---|:---|
| Relatório final (todas as fases) | esta documentação, publicada com MkDocs; `uv run invoke docs` para servir localmente e o plugin *print-site* para a versão em PDF |
| Notebooks executáveis | `notebooks/00-*` a `notebooks/06-*` |
| Métricas medidas | `models/metricas_*.json` e `models/politica_alarme.json` |
| Apresentação de fechamento | `docs/apresentacoes/` |

## Revisão do projeto

### O que deu certo

- **o caminho de produção foi provado, não suposto.** O `assert` da seção 3.1 do notebook 06 é o
  que transforma "deve funcionar" em "funciona", e foi ele que encontrou dois defeitos reais;
- **o limiar fora do código.** A política é um arquivo, com a decisão e as ressalvas ao lado do
  número. Quem carrega o limiar carrega o aviso;
- **monitoramento que não depende de rótulo.** PSI e avisos de extrapolação funcionam no dia em
  que ninguém sabe a resposta — que é todo dia, em produção.

### O que poderia ter sido melhor

- **o grão foi aceito como a base o entregou.** A pergunta é sobre campanhas e a medição é sobre
  endereços; essa distância deveria ter sido discutida na fase 1, não descoberta na fase 5;
- **os critérios de aceite não tinham patamar de desempenho.** Nove critérios de método foram
  atendidos antes de alguém perguntar qual precisão tornaria a fila utilizável;
- **a capacidade de revisão nunca foi negociada com o consumidor.** Ela é parâmetro de um
  critério, e hoje é um número suposto no notebook.

### O que fazer diferente

- **medir antes de escolher o alvo.** A troca do alvo da série temporal custou um notebook
  inteiro e teria sido evitada por cinco minutos de correlação;
- **escrever o critério de desempenho junto com o critério de método**, na fase 1, com número;
- **comparar com o baseline bobo desde o primeiro dia.** Foi o que revelou os resultados
  negativos deste projeto, e eles chegaram tarde demais para mudar o escopo;
- **provar o caminho de produção na fase 3**, e não na fase 6: o pré-processador que exigia o
  alvo teria aparecido semanas antes.

### Responsabilidades após o encerramento

| O quê | De quem |
|:---|:---|
| Manutenção do código e dos notebooks | Equipe Perai Perai |
| Execução dos lotes e leitura do monitoramento | Equipe Perai Perai |
| Definição da capacidade de revisão e uso da fila | Área de Compliance e Fraude |
| Acesso aos dados | base pública do UCI (licença CC BY 4.0), reprodutível por `src/data/download.py` — não há dado pessoal nem sigiloso no projeto |
