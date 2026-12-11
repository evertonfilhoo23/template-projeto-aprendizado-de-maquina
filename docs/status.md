# Status do projeto

???+ abstract "Fase 1: Preparação do ambiente"
    - [x] Criar repositório
    - [x] Instalar ferramentas do projeto (`uv`, `invoke`, `ruff`, `pre-commit`, MkDocs)

???+ abstract "Fase 2: Entendimento de negócio"
    - [x] Elaborar projeto inicial — [Entendimento de negócio](entendimento-negocio.md) e [Critérios de sucesso](criterios-sucesso.md)
    - [x] Produzir relatório mineração dos dados — [Fonte dos dados](fonte-dados.md)

???+ abstract "Fase 3: Entendimento dos dados"
    - [x] Gerar conjunto de dados — `src/data/download.py` (validado de ponta a ponta contra o UCI)
    - [x] Produzir relatório qualidade dos dados — [Entendimento dos dados](entendimento-dados.md)
    - [x] Realizar descrição dos dados — `notebooks/00-dicionario-dados.ipynb` e `references/dicionario-dados.md`
    - [x] Realizar análise exploratória — `notebooks/01-analise-exploratoria.ipynb`
    - [x] Produzir relatório do entendimento dos dados — [Análise exploratória](analise-exploratoria.md)

???+ abstract "Fase 4: Preparação dos dados"
    - [x] Gerar script de limpeza dos dados — `notebooks/02-ajustes-dados.ipynb` e `src/data/tratamento.py`
    - [x] Gerar conjunto de dados processado — `notebooks/03-preparacao.ipynb` (`data/processed/`)
    - [x] Produzir relatório preparação dos dados — [Preparação dos dados](preparacao.md)

???+ abstract "Fase 5: Modelagem"
    - [x] Gerar desenho do experimento da modelagem — [Modelagem dos dados](modelagem.md)
    - [x] Gerar script da modelagem — `notebooks/04-1` (classificação), `04-2` (série diária), `04-3` (agrupamento), `04-4` (anomalias), com as peças em `src/model/`
    - [x] Produzir relatório com os resultados — os notebooks e `models/metricas_*.json`

???+ abstract "Fase 6: Avaliação"
    - [x] Produzir relatório da avaliação dos resultados — `notebooks/05-avaliacao.ipynb` e [Avaliação dos resultados](avaliacao.md)
    - [x] Produzir relatório das próximas etapas — [seção final da avaliação](avaliacao.md#proximas-etapas)

???+ abstract "Fase 7: Implementação"
    - [x] Gerar desenho da implementação — [Implementação](implementacao.md)
    - [x] Desenvolver script da implementação — `src/deployment/classificador.py`, demonstrado em `notebooks/06-implantacao.ipynb`
    - [x] Produzir relatório de monitoramento e manutenção dos modelos — [seção de monitoramento](implementacao.md#monitoramento-e-manutencao)
    - [x] Produzir relatório final contendo todas as fases anteriores — esta documentação (versão em PDF pelo plugin *print-site*)

!!! info "Decisão da avaliação: iterar"
    Os nove critérios de aceite da fase 1 foram atendidos, mas eles cobram **método** e não
    **desempenho**. Os critérios de desempenho declarados na fase de avaliação não foram todos
    atendidos, e a decisão registrada é **iterar** — voltar às fases de preparação e modelagem
    com alvo definido. O artefato segue para a implementação apenas como **demonstração do
    caminho de produção**, e a saída permitida é uma ordem de revisão humana.

    Os detalhes, as causas e as ações estão em [Avaliação dos resultados](avaliacao.md).
