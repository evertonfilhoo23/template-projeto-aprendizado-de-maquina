# Rastreamento de Ransomware em Criptoativos (BitcoinHeist)

## Introdução

A organização foi vítima de um ataque de ransomware cujo resgate foi exigido e pago em Bitcoin. Diante desse incidente, a área de Compliance e Investigação Forense precisa identificar padrões comportamentais na blockchain que permitam reconhecer endereços ligados a ransomware, entender quais famílias operam de forma semelhante e mapear os períodos históricos de atividade de cada família.

Este projeto aplica a metodologia **CRISP-DM** (etapas de Entendimento de Negócio até Modelagem e Avaliação) combinando aprendizado **supervisionado** e **não supervisionado** sobre dados públicos reais de transações Bitcoin.

## Dados do projeto

O conjunto de dados principal é o **BitcoinHeist Ransomware Address Dataset** (UCI Machine Learning Repository, ID 526), armazenado em `data/raw/BitcoinHeistData.csv` (~225 MB), contendo **2.916.697 registros** (grão: endereço Bitcoin × janela de 24 horas) e **10 colunas**, (a fonte descreve o período de 2009 a 2018, mas os registros vão de **janeiro de 2011 a novembro de 2018**) (licença CC BY 4.0). O dicionário completo das variáveis está documentado em `references/dicionario-dados.md`.

### Levantamento inicial

!!! info "Tipo do projeto"
    - [x] Análise exploratória
    - [x] Modelo preditivo (regressão complementar do valor recebido)
    - [x] Modelo de classificação
    - [x] Modelo de agrupamento
    - [x] Detecção de anomalias

### Nível de acesso

!!! warning "Confidencialidade"
    - [x] Público
    - [ ] Interno (toda a organização)
    - [ ] Restrito (apenas a área requisitante)

### Objetivos de negócio

!!! quote ""
    1. Reconhecer endereços Bitcoin associados a ransomware pelo padrão de transações (`length`, `weight`, `count`, `looped`, `neighbors`, `income`), superando o desbalanceamento extremo da classe `white`.
    2. Agrupar e comparar famílias de ransomware sem depender exclusivamente de rótulos prévios, além de detectar endereços atípicos entre os registros não rotulados (`white`).
    3. Mapear a janela temporal de atividade de cada família de ransomware entre 2009 e 2018 para apoiar investigações forenses e auditorias de compliance.

## Sobre o projeto

### Histórico do documento

| Data       | Versão | Descrição                               | Autor              |
| :--------- | :----- | :-------------------------------------- | :----------------- |
| 10/12/2026 | 1.0    | Versão inicial — Entendimento de Negócio | Equipe Perai Perai |
| 12/12/2026 | 2.0    | Preparação, modelagem, avaliação e implementação documentadas com a sequência de notebooks da disciplina | Equipe Perai Perai |

### Dados do solicitante

``` mermaid
flowchart TD
    id1[Área de Compliance e Fraude] --o id2[Investigação Forense / Segurança Cibernética]
```

| Nome                      | Cargo / Função                 | E-mail            |
| :------------------------ | :----------------------------- | :---------------- |
| Área de Compliance        | Solicitante / Regras de Risco  | compliance@exemplo.com |
| Investigação Forense      | Especialista de Domínio        | forense@exemplo.com    |

### Dados da equipe técnica

**Equipe:** Perai Perai

| Nome               | Cargo / Função        | E-mail            |
| :----------------- | :-------------------- | :---------------- |
| Equipe Perai Perai | Cientistas / Engenheiros de Dados (Especialização DevSecOps) | equipe@peraiperai.local |
