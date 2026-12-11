# Critérios de sucesso

O sucesso do projeto é dado pela completude dos objetivos de negócio definidos a seguir. Cada objetivo está descrito no formato de história de usuário (**Como** / **Quero** / **Para** / **Objetivo**), acompanhado dos respectivos critérios de aceite verificáveis.

## Visão geral

| # | Objetivo de negócio | Solicitante (papel) | Entrega principal |
|:-:|:---|:---|:---|
| 1 | Reconhecer endereços e famílias de ransomware pelo padrão de transações | Área de Compliance e Fraude | Notebook e relatório de modelagem supervisionada (`docs/modelagem.md`) |
| 2 | Identificar perfis comportamentais e endereços atípicos sem depender de rótulos | Investigação Forense | Notebook de agrupamento e detecção de anomalias (`docs/modelagem.md`) |
| 3 | Mapear a atividade temporal das famílias de ransomware (2011–2018) | Área de Compliance e Fraude | Análise exploratória temporal (`docs/analise-exploratoria.md`) |

---

## 1. Reconhecer endereços e famílias de ransomware pelo padrão de transações

???+ success "Detecção supervisionada de ransomware"
    **Como** analista de Compliance e Fraude<br>
    **Quero** classificar endereços Bitcoin a partir das métricas de transação (`length`, `weight`, `count`, `looped`, `neighbors`, `income`)<br>
    **Para** priorizar investigações de carteiras suspeitas de receber pagamentos de resgate<br>
    **Objetivo** obter modelos supervisionados (binário e por família) avaliados sem vazamento temporal e com métricas adequadas ao desbalanceamento.

    **Critérios de aceite:**

    - [ ] Divisão treino/teste realizada estritamente por ordem temporal (`year`/`date`), sem embaralhamento aleatório e sem a coluna `address`.
    - [ ] Comparação de pelo menos 3 algoritmos supervisionados (ex.: Regressão Logística, Random Forest, XGBoost) com tratamento de desbalanceamento.
    - [ ] Avaliação reportada obrigatoriamente com **PR-AUC** e **Recall** da classe positiva (e **F1-macro** para famílias), não apenas acurácia.

    **Entrega:** Notebook de modelagem em `notebooks/` e síntese comparativa em [`docs/modelagem.md`](modelagem.md) e [`docs/avaliacao.md`](avaliacao.md).

## 2. Identificar perfis comportamentais e endereços atípicos sem depender de rótulos

???+ success "Agrupamento de famílias e detecção de anomalias em `white`"
    **Como** investigador forense<br>
    **Quero** agrupar padrões de transação e detectar endereços atípicos entre os registros `white` sem informar o rótulo ao algoritmo<br>
    **Para** descobrir quais famílias se comportam de forma parecida e sinalizar possíveis ransomwares não catalogados<br>
    **Objetivo** validar se a estrutura intrínseca dos dados separa comportamentos suspeitos mesmo na ausência de assinatura prévia.

    **Critérios de aceite:**

    - [ ] Remoção total de `label` antes do treinamento de K-Means, GMM, Hierárquica, PCA e Isolation Forest / LOF.
    - [ ] Aplicação de `log1p` e padronização em `income` e `weight` antes de algoritmos baseados em distância.
    - [ ] Validação *a posteriori* dos clusters/anomalias comparando com os rótulos conhecidos.

    **Entrega:** Notebook de modelagem não supervisionada em `notebooks/` e análise registrada em [`docs/modelagem.md`](modelagem.md).

    !!! warning "Ressalva conhecida"
        Como a classe `white` significa "não identificado como ransomware" (e não "garantidamente legítimo"), anomalias apontadas entre endereços `white` não podem ser confirmadas como verdadeiros ou falsos positivos sem investigação externa na blockchain.

## 3. Mapear a atividade temporal das famílias de ransomware (2011–2018)

???+ success "Linha do tempo e perfil das famílias"
    **Como** analista de Compliance e Fraude<br>
    **Quero** visualizar a distribuição temporal e as características financeiras (`income` em satoshis/BTC) de cada família de ransomware<br>
    **Para** entender em que época cada família esteve ativa e como o padrão de resgate evoluiu ao longo dos anos<br>
    **Objetivo** gerar um diagnóstico exploratório claro que oriente tanto a divisão temporal quanto a interpretação forense dos modelos.

    **Critérios de aceite:**

    - [ ] Conversão de `year` + `day` em data calendário (`date`) validada na análise exploratória.
    - [ ] Gráficos e estatísticas descritivas mostrando o período de atividade das principais famílias e a distribuição em escala logarítmica das variáveis numéricas.
    - [ ] Dicionário de dados completo e documentado em `references/dicionario-dados.md`.

    **Entrega:** Notebook de exploração em `notebooks/01-analise-exploratoria.ipynb` e relatório em [`docs/analise-exploratoria.md`](analise-exploratoria.md).

---

## Consolidado dos critérios de aceite

| Objetivo | Critérios de aceite | Concluídos | Observação |
|:---|:-:|:-:|---|
| 1. Detecção supervisionada de ransomware | 3 | 3 | `notebooks/04-1`; divisão temporal, vários algoritmos com peso de classe, PR-AUC e recall |
| 2. Agrupamento e detecção de anomalias | 3 | 3 | `notebooks/04-3` e `04-4`; rótulo fora do `fit`, `log1p` + escala, validação *a posteriori* |
| 3. Mapeamento temporal e perfil das famílias | 3 | 3 | `notebooks/01`; `date` validada, gráficos em escala log, dicionário completo |
| **Total** | **9** | **9** | |

!!! warning "Os nove critérios são de método, não de desempenho"
    Todos os critérios acima cobram **como** o trabalho é feito (divisão temporal, rótulo fora
    do treino, métricas adequadas ao desbalanceamento) — e nenhum deles cobra um **patamar de
    resultado**. Isso significa que os nove podem ser atendidos com um modelo que não serve para
    usar.

    Foi o que aconteceu. Os critérios de desempenho que faltavam foram declarados na fase 5, em
    `notebooks/05-avaliacao.ipynb`, e o confronto está em [Avaliação dos resultados](avaliacao.md).
    A lição fica registrada aqui, onde ela nasceu: critério de aceite sem número de desempenho
    não protege o projeto de entregar algo inútil.

## Pendências de dados

| # | Pendência | Destrava |
|:-:|:---|:---|
| 1 | Confirmação externa (ground truth) sobre endereços `white` sinalizados como anômalos | Validação precisa da taxa real de falsos positivos na detecção de novos ransomwares |
| 2 | Proporção real não amostrada da rede Bitcoin (base limita `white` a 1K/dia vs. ~800K reais) | Calibração de probabilidades para eventual uso em produção |

!!! info "Fonte"
    Critérios definidos pela **Equipe Perai Perai** com base no documento de temas da disciplina (`01-Temas-DevSecOps.pdf`, Tema 08, no material de apoio da disciplina — fora deste repositório) e no checklist CRISP-DM (`03-Checlist-CRISP-DM.pdf`).
