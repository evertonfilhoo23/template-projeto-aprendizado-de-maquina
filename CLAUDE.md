# CLAUDE.md

Projeto de ciência de dados (CRISP-DM) sobre o **BitcoinHeist Ransomware Address Dataset**
(UCI ML Repository, ID 526): 2.916.697 registros no grão `endereço Bitcoin × janela de 24 h`,
com seis métricas de grafo e valor, de 2011 a 2018. O dicionário completo está em
`references/dicionario-dados.md`, e as limitações declaradas ali valem para todo o projeto.

## Onde cada arquivo deve ficar

Antes de criar qualquer arquivo, coloque-o na pasta certa segundo a tabela abaixo. Não crie
pastas novas na raiz sem necessidade.

| Pasta | O que vai nela | Exemplos |
|---|---|---|
| `.github/` | Templates de issues/PRs e CODEOWNERS | `PULL_REQUEST_TEMPLATE.md` |
| `data/raw/` | Base baixada por `src/data/download.py`, **imutável**: só o script grava aqui | `BitcoinHeistData.csv` |
| `data/external/` | Dados de terceiros que não são a base principal | tabelas de câmbio, listas de endereços conhecidos |
| `data/processed/` | Saídas de tratamento e preparação: tabelas, escalas e splits | `bitcoinheist_tratado.parquet`, `split_anos.json`, `escala.csv` |
| `docs/` | Documentação publicada com o MkDocs, uma página por etapa do CRISP-DM | `fonte-dados.md`, `modelagem.md` |
| `docs/imagens/` | Imagens referenciadas pelas páginas do MkDocs | `docs/imagens/eda/serie-mensal.png` |
| `docs/tabelas/` | Os números por trás de cada figura, gravados pelo mesmo código que a desenha: nenhuma figura existe sem a tabela que a produziu | `docs/tabelas/eda/bivariada-income-x-year.csv` |
| `models/` | Modelos serializados e resumos de métricas | `classificacao_bitcoinheist.joblib`, `politica_alarme.json` |
| `notebooks/` | Notebooks Jupyter, um por etapa | `02-ajustes-dados.ipynb` |
| `references/` | Dicionário de dados, artigos e material de apoio | `dicionario-dados.md` |
| `src/data/` | Código de download e processamento de dados | `download.py`, `tratamento.py`, `serie_diaria.py` |
| `src/model/` | Código de modelagem: estimadores próprios, métricas, validação | `classificacao.py`, `anomalia.py` |
| `src/deployment/` | Código de implantação: o serviço em lotes e o monitoramento | `classificador.py`, `monitoramento.py`, `app.py` |
| `tests/` | Testes do pytest, espelhando a estrutura de `src/` | `test_tratamento.py` |

Arquivos da raiz (não crie outros sem motivo): `pyproject.toml` e `uv.lock` (dependências,
gerenciadas com `uv add`), `tasks.py` (tarefas do invoke), `mkdocs.yml`,
`.pre-commit-config.yaml`, `.python-version`, `.gitattributes`, `README.md`.

### Regras práticas

- **Lógica reutilizável vai para `src/`**, não fica só no notebook. A exceção é deliberada e
  está documentada: o notebook `02-ajustes-dados.ipynb` faz o tratamento *inline* porque é
  material didático, e `src/data/tratamento.py` repete as mesmas regras para a produção —
  `tests/test_tratamento.py` compara as duas pontas contra a base em disco.
- **Notebooks** são numerados pela ordem do CRISP-DM, de `00-dicionario-dados.ipynb` a
  `06-implantacao.ipynb`. Eles **esperam ser executados de dentro de `notebooks/`** (os caminhos
  são `../data/...`). Saídas são removidas pelo `nbstripout` no pre-commit.
- **Todo notebook tem um `RAPIDO` no topo.** Com `RAPIDO = True` ele roda em minutos numa
  amostra, testa só a primeira combinação de cada grade e **não grava** nada em `docs/imagens/`
  nem em `models/` (vai para uma pasta temporária). Os números do relatório exigem
  `RAPIDO = False`. Ao mexer num notebook, confira as duas rodadas.
- **A ordem importa**: 02 e 03 geram `data/processed/`; 04-1 grava em `models/`; 05 lê o
  artefato do 04-1 e grava `politica_alarme.json`; 06 lê os três. Um notebook que depende de
  artefato ausente deve **falhar com mensagem clara**, não com `FileNotFoundError` cru.
- **Figuras** vão em `docs/imagens/<etapa>/`, geradas por código, nunca salvas à mão, e sempre
  pela função `salvar()` do próprio notebook, que respeita o `RAPIDO`.
- **Dados não são versionados**: `data/` e `models/` estão no `.gitignore` (só os `.gitkeep`
  entram). Todo dado precisa ser reproduzível por um script em `src/data/` ou por um notebook.
- **Nada em `data/raw/` é alterado à mão.** Só o `src/data/download.py` grava lá.
- **Testes** novos para funções de `src/` vão em `tests/test_<modulo>.py`.
- Código em Python 3.12, formatado pelo ruff (linha de 100 colunas): `uv run invoke lint`, que
  olha `src/`, `tests/`, `tasks.py` **e os notebooks**. O `ruff format` não inclui os notebooks
  de propósito: o código das células é didático, com quebras escolhidas para a leitura.
- **Para rodar tudo**: `uv run invoke executar --rapido` (minutos, confere que as células
  funcionam) ou `uv run invoke executar` (`RAPIDO = False`, horas, é o que vale para o
  relatório). A tarefa roda os notebooks **em sequência** e para no primeiro que falhar; as
  cópias executadas ficam em `notebooks/executados/`.
- Texto, comentários, docstrings e nomes de variáveis em **português**, como o resto do projeto.

## Dados: BitcoinHeist em `data/raw/`

```bash
uv run python -m src.data.download
```

Baixa `bitcoinheistransomwareaddressdataset.zip` do UCI (116 MB, em blocos com retomada),
extrai `BitcoinHeistData.csv` (225 MB) e confere o resultado: 2.916.697 linhas × 10 colunas,
sem nulos, `day` em 1..366, métricas não negativas e `white` presente. Pula se o CSV já existir
(use `--force` para refazer). Licença dos dados: CC BY 4.0.

| Coluna | Conteúdo |
|---|---|
| `address` | Endereço Bitcoin. **Identificador: nunca entra como atributo** |
| `year`, `day` | Ano e dia do ano (1–366) da janela de 24 h |
| `length` | Rodadas de mistura no caminho até o endereço |
| `weight` | Fusão de fluxos: quanto do fluxo inicial chega ao endereço |
| `count` | Transações no caminho de fusão |
| `looped` | Quantas vezes o fluxo entrou em ciclo |
| `neighbors` | Endereços vizinhos no grafo |
| `income` | Valor recebido, em **satoshis** (1 BTC = 100.000.000) |
| `label` | `white` ou o nome da família de ransomware (28 famílias) |

## As regras de ouro deste projeto

Elas estão no dicionário de dados e não se negociam:

1. **Divisão temporal, nunca aleatória.** Treino 2011–2016, teste 2017–2018, gravado em
   `data/processed/split_anos.json`. A validação dentro do treino é **progressiva**: treina nos
   anos anteriores, valida no ano seguinte. Nada de `shuffle=True`, nada de `KFold` comum.
2. **`address` fora dos atributos.** É identificador.
3. **No não supervisionado, `label` e `is_ransomware` saem antes da modelagem** e voltam só
   *a posteriori*, para medir. Isso inclui o `y` que vai ao `GridSearchCV`: só as métricas o leem.
4. **Nunca acurácia.** Com 1,4% de positivos, use **PR-AUC** e **recall** da classe positiva,
   sempre contra o acaso (a fração de positivos daquele recorte).
5. **`log1p` antes de qualquer escala.** O `income` varia seis ordens de grandeza.
6. **Todo modelo é comparado a um baseline bobo**: a persistência na série diária, uma regra de
   uma coluna na detecção de anomalias, o acaso na classificação. Modelo que não ganha do
   baseline bobo é um resultado, não um problema a esconder.

## Ao escrever sobre resultados

Este projeto tem resultados fracos, e isso é informação, não fracasso. Três regras de escrita:

- **nunca cite um número que não saiu de uma execução.** Se o notebook ainda não rodou com
  `RAPIDO = False`, escreva o que observar, não o valor esperado;
- **PR-AUC acima do acaso e precisão zero no topo da fila podem conviver.** Citar só a primeira
  é incompleto no único ponto que decide se alguém usaria o sistema;
- **as três limitações acompanham todo número**: rótulo `white` ruidoso (a precisão medida é um
  piso), rotulagem que para em 2018 (só 2017 é avaliável no teste), e seis métricas agregadas
  que não descrevem o grafo de transações.
