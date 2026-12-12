# Status do projeto

Situação em dezembro de 2026. A sequência oficial de notebooks é a da disciplina (`00` a `06`,
em `notebooks/`); a sequência anterior, com `_` no nome, está em `notebooks/arquivo/` só para
consulta.

???+ abstract "Fase 1: Preparação do ambiente"
    - [x] Estruturar o repositório a partir do template da disciplina
    - [x] Instalar as ferramentas do projeto (`uv sync`, JupyterLab, MkDocs)

???+ abstract "Fase 2: Entendimento de negócio"
    - [x] Elaborar o projeto inicial ([Descrição do projeto](index.md))
    - [x] Definir os [critérios de sucesso](criterios-sucesso.md), riscos e custo-benefício

???+ abstract "Fase 3: Entendimento dos dados"
    - [x] Gerar o conjunto de dados bruto (`data/raw/BitcoinHeistData.csv`)
    - [x] Produzir o relatório de qualidade dos dados ([Entendimento dos dados](entendimento-dados.md))
    - [x] Realizar a descrição dos dados (notebook `00-dicionario-dados`)
    - [x] Realizar a análise exploratória (notebook `01-analise-exploratoria`)
    - [x] Produzir o relatório do entendimento dos dados ([Análise exploratória](analise-exploratoria.md))

???+ abstract "Fase 4: Preparação dos dados"
    - [x] Gerar os notebooks de limpeza e preparação (`02-ajustes-dados`, `03-preparacao`)
    - [x] Gerar o conjunto de dados processado (`bitcoinheist_preparado.parquet`)
    - [x] Produzir o relatório de preparação dos dados ([Preparação dos dados](preparacao.md))

???+ abstract "Fase 5: Modelagem"
    - [x] Gerar o desenho do experimento da modelagem
    - [x] Gerar os notebooks da modelagem (`04-1` a `04-4`, executados no modo completo)
    - [x] Produzir o relatório com os resultados ([Modelagem dos dados](modelagem.md))
    - [ ] Classificação por família (F1-macro), com divisão por endereço

???+ abstract "Fase 6: Avaliação"
    - [x] Produzir o relatório da avaliação dos resultados ([Avaliação dos resultados](avaliacao.md))
    - [x] Produzir o relatório das próximas etapas (decisão: **iterar**)

???+ abstract "Fase 7: Implementação"
    - [x] Gerar o desenho da implementação ([Implementação](implementacao.md))
    - [x] Desenvolver o serviço de implantação (`src/deployment/classificador.py`, notebook `06-implantacao`)
    - [x] Produzir o plano de monitoramento e manutenção dos modelos
    - [x] Produzir o relatório final contendo todas as fases anteriores (este site)
    - [ ] Preparar a apresentação de fechamento

## Pendências

| Pendência | Onde |
|:---|:---|
| Classificação por família (critério de aceite 1, parcial) | [Avaliação](avaliacao.md#criterios-nao-atendidos) |
| Novos atributos do grafo de transações, para melhorar a detecção | [Avaliação](avaliacao.md#proximas-etapas) |
| Formatação dos eixos de figuras com valores pequenos | [Avaliação](avaliacao.md#revisao-do-processo) |
| Apresentação de fechamento | `docs/apresentacoes/` |
