# Avaliação dos resultados

Enquanto a avaliação feita em [Modelagem dos dados](modelagem.md) é **técnica**, esta página
olha para o **projeto como um todo**: os resultados atendem aos objetivos de negócio, o
processo foi conduzido corretamente, e o que fazer em seguida.

A execução desta fase está em `notebooks/05-avaliacao.ipynb`, que declara critérios de
desempenho **antes** de medir, põe intervalo de confiança por *bootstrap* em cada número,
escolhe o limiar de alarme pela capacidade de revisão e grava a decisão em
`models/politica_alarme.json`.

## Confronto com os critérios de aceite

### Os nove critérios declarados na fase 1

| Objetivo | Critério de aceite | Situação | Evidência |
|:---|:---|:---|:---|
| 1 | Divisão treino/teste estritamente temporal, sem embaralhamento e sem `address` | **atendido** | `data/processed/split_anos.json`; `src/model/base.py` confere a coluna `conjunto` contra o arquivo em cada leitura |
| 1 | Comparação de pelo menos 3 algoritmos supervisionados com tratamento de desbalanceamento | **atendido** | `notebooks/04-1`, seção 5: lineares, distância, árvores e *ensembles*, todos com `class_weight` ou peso de amostra |
| 1 | Avaliação com **PR-AUC** e **recall** da classe positiva, não só acurácia | **atendido** | `notebooks/04-1`, seções 6 e 7; acurácia não é usada em nenhum ponto do projeto |
| 2 | Remoção de `label` antes de K-Means, GMM, Hierárquica, PCA e Isolation Forest / LOF | **atendido** | `notebooks/04-3` e `04-4`: o rótulo entra no `GridSearchCV` como `y`, e **só as métricas o leem** |
| 2 | `log1p` e padronização antes dos algoritmos de distância | **atendido** | `notebooks/03`; a seção 2 do `04-3` mede o efeito em quatro endereços reais |
| 2 | Validação *a posteriori* dos grupos e anomalias contra os rótulos | **atendido** | `04-3` seção 6.1 (grupos × famílias) e `04-4` seção 7.3 (recall por família) |
| 3 | Conversão de `year` + `day` em `date` validada | **atendido** | `src/data/tratamento.py` e `tests/test_tratamento.py`, que compara com a base em disco |
| 3 | Gráficos do período de atividade das famílias e distribuições em escala log | **atendido** | `notebooks/01` e as figuras em `docs/imagens/eda/` |
| 3 | Dicionário de dados completo | **atendido** | `references/dicionario-dados.md` |

**Leitura consolidada: 9 de 9 atendidos — e isso não basta.** Os nove critérios cobram
**método**, não **desempenho**: nenhum deles diz qual PR-AUC, qual recall ou qual precisão
tornaria o sistema utilizável. Um projeto pode atender aos nove e entregar um modelo que
ninguém usaria. Foi exatamente o que aconteceu, e é o achado mais importante desta fase.

### Os critérios de desempenho que faltavam

Declarados na seção 2 do `notebooks/05-avaliacao.ipynb`, antes de qualquer medição:

| # | Critério | Limite | Tipo | Por quê |
|:--|:---|:---|:---|:---|
| 1 | PR-AUC no teste | ≥ 5 × o acaso | modelo | abaixo disso a ordem da fila é quase sorteio |
| 2 | Recall da classe ransomware | ≥ 0,50 | modelo | deixar passar mais da metade inviabiliza o uso como triagem |
| 3 | Precisão nos 100 primeiros da fila | ≥ 0,10 | modelo | é o topo que o analista revisa |
| 4 | Alarmes falsos por dia no limiar | ≤ capacidade da equipe | operação | o que não se consegue triar é ruído, não alarme |
| 5 | Famílias detectadas (recall > 0, entre as com 20+ endereços) | ≥ 70% | cobertura | achar uma campanha grande só não resolve o problema |
| 6 | PR-AUC do teste dentro do IC da PR-AUC da validação | sim | generalização | se cair fora, o resultado não se repete no ano seguinte. É a PR-AUC e não o recall porque é a única métrica medida nas duas pontas: a validação escolhe o modelo sem limiar, e recall sem limiar não existe |

O resultado do confronto é calculado e exibido pelo próprio notebook, e gravado em
`models/politica_alarme.json` junto com a decisão. **Esta página não copia os números**: eles
mudam a cada execução completa, e uma segunda cópia envelheceria em silêncio.

O que se pode afirmar sem olhar a execução, porque vem do desenho e não da sorte:

- os critérios **1 e 3 medem coisas diferentes e podem discordar**. A PR-AUC premia acertos em
  qualquer posição de uma fila com centenas de milhares de linhas; a precisão no topo olha as
  100 primeiras. Quando a primeira passa e a segunda falha, a conclusão é que **existe sinal,
  mas ele é difuso** — e a entrega possível é um ordenamento, não um alarme;
- o critério **4 depende da equipe, não do modelo**: ele é a tradução de "quantos endereços
  vocês conseguem olhar por dia" em "quanto do ransomware vocês vão ver". A curva que faz essa
  tradução está na seção 4 do notebook 05, e é o gráfico para levar à reunião;
- o critério **5 é o que separa "achou ransomware" de "achou uma campanha"**. Famílias com menos
  de 20 endereços no teste ficam fora da conta de propósito: com 5 endereços, o recall só pode
  ser 0%, 20%, 40%… e qualquer conclusão seria arredondamento.

### Critérios não atendidos

| Critério | Causa | Natureza |
|:---|:---|:---|
| Precisão no topo da fila (nº 3) | o sinal das seis métricas é difuso: o modelo empurra ransomware para a metade de cima da fila sem acertar as primeiras posições | **limitação de dado** — a base não traz o grafo de transações, só resumos dele |
| Alarmes falsos por dia (nº 4) | com 1,4% de positivos e precisão baixa, qualquer limiar com recall útil gera mais alarmes do que uma equipe pequena tria | **limitação de dado**, com componente de **decisão de condução**: a capacidade não foi negociada antes |
| Cobertura de famílias (nº 5) | as famílias discordam entre si no padrão de transação; um modelo único não cobre todas | **limitação de dado** |

**O que destravaria cada um:**

- o **grafo de transações** (quais endereços se ligam a quais) permitiria agregar por campanha, que
  é o grão da pergunta de negócio. Depende de fonte externa (um indexador de blockchain) e é a
  mudança com maior retorno esperado;
- **atributos de razão** derivados das seis colunas (`income` por transação, `looped` por `count`)
  são baratos e não dependem de ninguém: é o próximo passo imediato, na fase 3;
- **tratar `white` como não rotulado** em vez de negativo (*PU learning*) atacaria a causa do
  piso de precisão. Depende de decisão metodológica, não de dado novo;
- a **capacidade real de revisão** precisa vir da área de Compliance e Fraude. Hoje ela é um
  parâmetro suposto (`CAPACIDADE` no notebook 05), e o critério 4 depende inteiramente dela.

## Revisão do processo

Retrospectiva da condução, independente do resultado.

### O que funcionou

- **declarar os critérios de desempenho antes de medir.** Sem isso, a tentação de afrouxar um
  limite até ele passar é quase irresistível nesta altura do projeto;
- **comparar todo modelo com um baseline bobo**: a persistência na série diária, uma regra de
  uma coluna na detecção de anomalias, o `DummyClassifier` na classificação. Foi o que revelou
  que nenhum regressor bate a persistência e que os detectores de anomalia não separam nada —
  duas conclusões que uma tabela só de modelos sofisticados teria escondido;
- **validação progressiva no lugar de validação cruzada comum.** Ela mostrou que o desvio entre
  anos é da ordem da própria média, o que muda a leitura de qualquer número único;
- **lógica de dados em `src/` com testes.** O teste que compara `src/data/tratamento.py` com a
  base que o notebook 02 gravou é o que impede a produção de divergir do treino em silêncio;
- **o `assert` de "produção = treino"** na seção 3.1 do notebook 06: o serviço refaz o caminho
  inteiro a partir de linhas brutas e tem de chegar ao mesmo número do notebook, com diferença
  abaixo de 1e-6.

### O que atrasou

- **decidir o alvo da série temporal por suposição.** A primeira escolha foi prever `income`, e
  a medição mostrou R² de 0,06 a 0,17 — o alvo era imprevisível. Trocar para a série diária de
  endereços de ransomware (autocorrelação de lag-1 de 0,93) exigiu refazer o notebook inteiro.
  Medir antes de decidir teria custado minutos;
- **um pré-processador que exigia o alvo para transformar.** O `ColumnTransformer` do notebook 03
  foi ajustado na tabela inteira, então ele guardou `label` e `is_ransomware` em
  `feature_names_in_` e passou a **exigi-las no `transform`** — justamente as colunas que não
  existem em produção. O erro só apareceu quando o notebook 06 tentou classificar linhas
  brutas. Hoje há um `assert` no notebook 03 que impede a volta do problema;
- **a ordem das classes no artefato salvo.** O artefato gravava `classes` na ordem em que o
  notebook as declarou (`white`, `ransomware`), enquanto `modelo.classes_` é alfabética
  (`ransomware`, `white`). Quem carregasse o artefato e usasse a lista errada para achar a
  coluna do `predict_proba` leria **P(white) como se fosse P(ransomware)** — um erro que não
  quebra nada e inverte o resultado. Hoje o artefato grava `list(modelo.classes_)`.

### O que foi esquecido

- **nenhum critério de aceite tinha patamar de desempenho.** Os nove critérios da fase 1 cobram
  método, e os seis que cobram resultado só apareceram na fase 5. Em um projeto com prazo, essa
  omissão é o caminho mais curto para entregar algo tecnicamente correto e inútil;
- **a capacidade de revisão da equipe nunca foi negociada.** O critério 4 depende dela, e hoje
  ela é um número suposto no notebook;
- **a prevalência real não foi considerada na calibração.** A base limita `white` a 1.000
  endereços por dia, contra centenas de milhares reais na rede. As probabilidades do modelo
  estão calibradas para a prevalência **do arquivo**, não a da blockchain, e usá-las como
  probabilidade real em produção superestimaria o risco por ordens de grandeza. Está registrado
  como pendência de dados nos [critérios de sucesso](criterios-sucesso.md).

## Próximas etapas

!!! info "Decisão"
    - [ ] **Implantar** — seguir para [Implementação](implementacao.md) como triagem automática
    - [x] **Iterar** — voltar à fase 3 (preparação) e 4 (modelagem) com alvo definido
    - [ ] **Encerrar**

A decisão é **iterar**, e o artefato segue para a fase 6 **apenas como demonstração do caminho
de produção**: o notebook 06 existe para provar que o serviço reproduz o treino, não para
colocar o modelo a decidir sozinho. A política gravada em `models/politica_alarme.json` carrega
o campo `uso_permitido`, e ele diz *ordenar a fila de revisão humana*.

| Ação | Fase do CRISP-DM | Responsável | Por quê |
|:---|:---|:---|:---|
| Derivar atributos de razão (`income`/`count`, `looped`/`count`) | 3 — preparação | Equipe Perai Perai | barato, não depende de ninguém, e é o caminho mais curto para mais sinal com seis colunas |
| Obter o grafo de transações e agregar por campanha | 2 — dados | Equipe + fonte externa | alinha o grão medido ao grão da pergunta; maior retorno esperado |
| Tratar `white` como não rotulado (*PU learning*) | 4 — modelagem | Equipe Perai Perai | ataca a causa do piso de precisão, em vez de contorná-la |
| Comitê do classificador com o detector de anomalias | 4 — modelagem | Equipe Perai Perai | as duas filas erram em lugares diferentes (seção 7.3 do `04-4`) |
| Definir a capacidade real de revisão | 1 — negócio | Área de Compliance e Fraude | o critério 4 depende inteiramente dela |
| Recalibrar o limiar a cada ano | 6 — implantação | Equipe Perai Perai | a distribuição da P(ransomware) muda entre anos |
