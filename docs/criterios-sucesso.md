# Critérios de sucesso

O sucesso do projeto é dado pela completude dos objetivos de negócio definidos a seguir. Cada objetivo está descrito no formato de história de usuário (**Como** / **Quero** / **Para** / **Objetivo**), acompanhado dos respectivos critérios de aceite verificáveis.

## Visão geral

| # | Objetivo de negócio | Solicitante (papel) | Entrega principal |
|:-:|:---|:---|:---|
| 1 | Reconhecer endereços e famílias de ransomware pelo padrão de transações | Área de Compliance e Fraude | Notebook e relatório de modelagem supervisionada (`docs/modelagem.md`) |
| 2 | Identificar perfis comportamentais e endereços atípicos sem depender de rótulos | Investigação Forense | Notebook de agrupamento e detecção de anomalias (`docs/modelagem.md`) |
| 3 | Mapear a atividade temporal das famílias de ransomware (2009–2018) | Área de Compliance e Fraude | Análise exploratória temporal (`docs/analise-exploratoria.md`) |

---

## 1. Reconhecer endereços e famílias de ransomware pelo padrão de transações

???+ success "Detecção supervisionada de ransomware"
    **Como** analista de Compliance e Fraude<br>
    **Quero** classificar endereços Bitcoin a partir das métricas de transação (`length`, `weight`, `count`, `looped`, `neighbors`, `income`)<br>
    **Para** priorizar investigações de carteiras suspeitas de receber pagamentos de resgate<br>
    **Objetivo** obter modelos supervisionados (binário e por família) avaliados sem vazamento temporal e com métricas adequadas ao desbalanceamento.

    **Critérios de aceite:**

    - [x] Divisão treino/teste realizada estritamente por ordem temporal (`year`/`date`), sem embaralhamento aleatório e sem a coluna `address`.
    - [x] Comparação de pelo menos 3 algoritmos supervisionados (ex.: Regressão Logística, Random Forest, XGBoost) com tratamento de desbalanceamento.
    - [ ] Avaliação reportada obrigatoriamente com **PR-AUC** e **Recall** da classe positiva (e **F1-macro** para famílias), não apenas acurácia. *(Parcial: PR-AUC e recall reportados; a classificação por família não foi feita, veja a [avaliação](avaliacao.md).)*

    **Entrega:** notebooks `04-1-modelagem-classificacao.ipynb` e `05-avaliacao.ipynb`, e síntese comparativa em [`docs/modelagem.md`](modelagem.md) e [`docs/avaliacao.md`](avaliacao.md).

## 2. Identificar perfis comportamentais e endereços atípicos sem depender de rótulos

???+ success "Agrupamento de famílias e detecção de anomalias em `white`"
    **Como** investigador forense<br>
    **Quero** agrupar padrões de transação e detectar endereços atípicos entre os registros `white` sem informar o rótulo ao algoritmo<br>
    **Para** descobrir quais famílias se comportam de forma parecida e sinalizar possíveis ransomwares não catalogados<br>
    **Objetivo** validar se a estrutura intrínseca dos dados separa comportamentos suspeitos mesmo na ausência de assinatura prévia.

    **Critérios de aceite:**

    - [x] Remoção total de `label` antes do treinamento de K-Means, GMM, Hierárquica, PCA e Isolation Forest / LOF.
    - [x] Aplicação de `log1p` e padronização em `income` e `weight` antes de algoritmos baseados em distância.
    - [x] Validação *a posteriori* dos clusters/anomalias comparando com os rótulos conhecidos.

    **Entrega:** notebooks `04-3-modelagem-clusterizacao.ipynb` e `04-4-modelagem-deteccao-anomalia.ipynb` e análise registrada em [`docs/modelagem.md`](modelagem.md).

    !!! warning "Ressalva conhecida"
        Como a classe `white` significa "não identificado como ransomware" (e não "garantidamente legítimo"), anomalias apontadas entre endereços `white` não podem ser confirmadas como verdadeiros ou falsos positivos sem investigação externa na blockchain.

## 3. Mapear a atividade temporal das famílias de ransomware (2009–2018)

???+ success "Linha do tempo e perfil das famílias"
    **Como** analista de Compliance e Fraude<br>
    **Quero** visualizar a distribuição temporal e as características financeiras (`income` em satoshis/BTC) de cada família de ransomware<br>
    **Para** entender em que época cada família esteve ativa e como o padrão de resgate evoluiu ao longo dos anos<br>
    **Objetivo** gerar um diagnóstico exploratório claro que oriente tanto a divisão temporal quanto a interpretação forense dos modelos.

    **Critérios de aceite:**

    - [x] Conversão de `year` + `day` em data calendário (`date`) validada na análise exploratória.
    - [x] Gráficos e estatísticas descritivas mostrando o período de atividade das principais famílias e a distribuição em escala logarítmica das variáveis numéricas.
    - [x] Dicionário de dados completo e documentado em `references/dicionario-dados.md`.

    **Entrega:** notebooks `00-dicionario-dados.ipynb` e `01-analise-exploratoria.ipynb` e relatório em [`docs/analise-exploratoria.md`](analise-exploratoria.md).

---

## Consolidado dos critérios de aceite

| Objetivo | Critérios de aceite | Concluídos | Observação |
|:---|:-:|:-:|---|
| 1. Detecção supervisionada de ransomware | 3 | 2 + 1 parcial | Falta a classificação por família (F1-macro); desempenho abaixo das metas do notebook 05 |
| 2. Agrupamento e detecção de anomalias | 3 | 3 | Os grupos não reproduzem as famílias e os detectores não encontram ransomware: resultado negativo, mas validado |
| 3. Mapeamento temporal e perfil das famílias | 3 | 3 | Período real da base: janeiro de 2011 a novembro de 2018 |
| **Total** | **9** | **8 + 1 parcial** | Detalhes em [Avaliação dos resultados](avaliacao.md) |

## Pendências de dados

| # | Pendência | Destrava |
|:-:|:---|:---|
| 1 | Confirmação externa (ground truth) sobre endereços `white` sinalizados como anômalos | Validação precisa da taxa real de falsos positivos na detecção de novos ransomwares |
| 2 | Proporção real não amostrada da rede Bitcoin (base limita `white` a 1K/dia vs. ~800K reais) | Calibração de probabilidades para eventual uso em produção |

!!! info "Fonte"
    Critérios definidos pela **Equipe Perai Perai** com base no documento de temas da disciplina ([`01-Temas-DevSecOps.pdf`](../../unifor-aprendizado-maquina-especializacao-seguranca-cibernetica-devops/Material%20de%20apoio/01-Temas-DevSecOps.pdf), Tema 08) e no checklist CRISP-DM (`03-Checlist-CRISP-DM.pdf`).
