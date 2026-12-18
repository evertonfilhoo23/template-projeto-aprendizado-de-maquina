# Avaliação dos resultados

Enquanto a avaliação feita em [Modelagem dos dados](modelagem.md) é **técnica**, esta página
olha para o **projeto como um todo**: os resultados atendem aos objetivos de negócio, o processo
foi conduzido corretamente, e o que fazer em seguida.

A avaliação do classificador está no notebook
`notebooks/05-avaliacao.ipynb`, executado no modo completo. Ele:

1. carrega o modelo do 04-1 e confere que reproduz a nota gravada (PR-AUC de 0,0254 nos dois);
2. mede as notas com intervalo de confiança (*bootstrap* de 500 sorteios de dias de 2017);
3. escolhe o limiar de alarme **sem olhar o teste**, com previsões fora da amostra no treino;
4. confronta os resultados com metas numéricas e grava a política em
   `models/politica_alarme.json`.

## Confronto com os critérios de aceite

### Critérios de aceite do projeto

| Objetivo | Critério de aceite | Situação | Evidência |
|:-:|:---|:---|:---|
| 1 | divisão estritamente temporal, sem embaralhar e sem `address` | atendido | [preparação](preparacao.md): treino 2011–2016, teste 2017 |
| 1 | pelo menos 3 algoritmos supervisionados, com tratamento de desbalanceamento | atendido | 04-1: 15 classificadores, com peso por classe e subamostragem dos `white` |
| 1 | avaliação por PR-AUC e recall da classe positiva, e F1-macro para famílias | atendido | 04-1 (seções 5 e 8) e 05: PR-AUC e recall no binário; F1-macro de 0,455 por família |
| 2 | remoção de `label` antes do agrupamento, PCA e detectores de anomalia | atendido | 04-3 e 04-4: só as medidas de comportamento entram |
| 2 | `log1p` e escalonamento em `income` e `weight` antes dos métodos de distância | atendido | 03: `log1p` + `MinMaxScaler`, aprendidos no treino |
| 2 | validação dos grupos e das anomalias com os rótulos conhecidos | atendido | 04-3: ARI e AMI com a família; 04-4: PR-AUC e ROC-AUC contra o ransomware |
| 3 | `year` + `day` convertidos em data e validados | atendido | 02: coluna `data`; regras de consistência |
| 3 | período de atividade das famílias e distribuições em escala log | atendido | 01: vida das famílias, histogramas em log |
| 3 | dicionário de dados documentado | atendido | `references/dicionario-dados.md` e notebook 00 |

**Os 9 critérios de aceite foram atendidos.** O projeto cumpriu o que prometeu como **processo**:
divisão sem vazamento, comparação ampla de modelos, métricas adequadas, validação dos métodos
não supervisionados e o mapa temporal das famílias.

### Metas de desempenho do classificador

O notebook 05 transforma o objetivo 1 em metas numéricas. Elas são uma proposta da equipe para
discutir com a área de Compliance.

| # | Critério | Meta | Resultado | Situação |
|:-:|:---|:---|:---|:---|
| 1 | divisão temporal, sem `address` | treino até 2016, teste em 2017 | treino 2011 a 2016, teste 2017 | atendido |
| 2 | algoritmos comparados | ≥ 3 | 15 | atendido |
| 3 | PR-AUC no teste | ≥ 5 × acaso (0,047) | 0,025 (IC 95%: 0,021 a 0,030) | não atendido |
| 4 | recall com o limiar da política | ≥ 0,50 | 0,341 | não atendido |
| 5 | `white` em alarme | ≤ 5% | 12,0% | não atendido |
| 6 | PR-AUC só com endereços novos | ≥ 2 × acaso (0,019) | 0,025 | atendido |
| 7 | F1-macro por família (divisão por endereço) | ≥ 2 × o trivial (0,108) | 0,455 | atendido |

**4 de 7 metas atendidas.** O modelo ordena os endereços melhor que o acaso (cerca de 2,7
vezes), inclusive os que nunca apareceram no treino. Mas ainda não ordena bem o bastante para
uma fila de investigação: para achar um terço dos ransomware, 12% dos `white` iriam para revisão.

Já a pergunta **por família** (dado que é ransomware, qual família?) tem sinal forte: F1-macro de
0,455 contra 0,054 do trivial, com recall acima de 0,8 no Cerber, no Locky e no CryptXXX. A
ressalva é que cada família viveu numa época, e parte desse sinal pode ser a época.

![Bootstrap das métricas](imagens/avaliacao/bootstrap_metricas.png)

!!! note "O limiar escolhido não se manteve no teste"
    O limiar de P(ransomware) ≥ 0,49 foi escolhido nas previsões fora da amostra de 2014 a
    2016, onde punha 4,5% dos `white` em alarme. Em 2017, o mesmo limiar pôs 12,0%. A proporção
    de alarmes muda de um ano para o outro: a política precisa ser recalibrada com dados
    recentes.

### Critérios não atendidos

| Critério | Causa | Natureza |
|:---|:---|:---|
| PR-AUC ≥ 5 × acaso | As seis medidas de transação separam pouco as classes: a que mais separa, o valor recebido, tem P(ransomware > `white`) = 0,433, perto de 0,5 (nenhuma separação), e os 15 modelos empatam perto de 0,05 na validação | restrição do dado |
| recall ≥ 0,50 com até 5% de alarmes | Consequência do anterior: com sinal fraco, achar mais ransomware custa muito mais alarme falso | restrição do dado |

O que destravaria cada um:

- **Desempenho:** atributos que a base não tem, como o grafo de transações ao redor do endereço
  (de quem recebe, para quem envia) ou o histórico do endereço antes do dia. Depende de dados
  externos da blockchain.

## Revisão do processo

- **O que funcionou:**
  - a divisão no tempo, decidida na análise exploratória (2018 quase sem ransomware) e usada
    igual em todas as tarefas;
  - a comparação lado a lado com a validação aleatória, que mostrou o otimismo dela (0,080
    contra 0,036 de PR-AUC);
  - os notebooks com modo rápido, que permitem conferir tudo em minutos;
  - as regras de dados em `src/`, com testes automatizados (68 testes).
- **O que atrasou:**
  - os notebooks de modelagem, avaliação e implantação vieram de um template feito para outra
    base (alertas de IDS) e precisaram ser reescritos;
  - existiam duas sequências de notebooks paralelas, com divisões diferentes. A sequência do
    professor foi adotada como oficial e a outra foi para `notebooks/arquivo/`;
  - a base de 2,9 milhões de linhas exigiu amostras de ajuste para caber na memória.
- **O que foi esquecido:**
  - a classificação por família ficou de fora da primeira rodada e foi feita na segunda (04-1,
    seção 8), com divisão por endereço;
  - as figuras com eixos de valores pequenos saíam com rótulos repetidos; a formatação foi
    corrigida em `src/formatacao.py` e as figuras foram regeneradas;
  - a pergunta sobre famílias parecidas só foi respondida no fim, no notebook 04-5, com a
    hierárquica sobre famílias;
  - as figuras usadas no site não eram versionadas e apareciam quebradas; agora são.

**Reprodutibilidade:** com a base bruta em `data/raw/`, `uv sync` e a execução dos notebooks
de 00 a 06 em ordem, alguém de fora da equipe reproduz todos os resultados. A base é pública
(CC BY 4.0) e não há dado pessoal.

## Próximas etapas

!!! info "Decisão"
    - [ ] **Implantar**: seguir para [Implementação](implementacao.md)
    - [x] **Iterar**: voltar à **preparação e modelagem** com novos atributos; o serviço do
      notebook 06 fica como protótipo, não como entrega em produção
    - [ ] **Encerrar**

| Ação | Responsável | Prazo |
|:---|:---|:---|
| Buscar atributos do grafo de transações (vizinhança do endereço, histórico) em fonte externa | Equipe Perai Perai | próxima iteração |
| Recalibrar o limiar com dados mais recentes e com a proporção real de `white` | Equipe + Compliance | antes de qualquer uso real |
| Testar o classificador sem `tipo_endereco`, para medir quanto ele depende do formato | Equipe Perai Perai | próxima iteração |
| Medir quanto a classificação por família depende da época (acrescentar a data aos atributos) | Equipe Perai Perai | próxima iteração |
