# Análise exploratória

Esta página resume **o desenho** da análise exploratória (EDA): quais notebooks existem, o que cada um responde e as decisões metodológicas adotadas pela **Equipe Perai Perai**.

## Mapa dos notebooks

| Notebook | Objetivo | Recorte | Saída principal |
|:---|:-:|:---|:---|
| `01_estatistica_descritiva.ipynb` | 3 | Base bruta completa | Resumo numérico (`describe`, mediana, skew) e frequências de `label` e `year` |
| `02_visualizacao_dados.ipynb` | 3 | Todos os ransomwares + amostra de 100k `white` | Histogramas em `log1p`, heatmap mensal das famílias e boxplots comparativos |
| `03_limpeza_dados.ipynb` | 1, 2 | Base bruta completa | Auditoria de nulos, infinitos, duplicados, domínio (`year`, `day`) e remoção de `address` |
| `04_transformacao_dados.ipynb` | 1, 2 | Base limpa dividida por ano (`<= 2016` / `> 2016`) | `bitcoinheist_train.parquet` e `bitcoinheist_test.parquet` em `data/processed/` |
| `05_analise_exploratoria.ipynb` | 1, 2, 3 | Apenas conjunto de treino (`<= 2016`) | Correlação de Spearman, perfil por família e tabela cruzada de `income_faixa` |

A coluna **Objetivo** referencia a numeração dos [critérios de sucesso](criterios-sucesso.md).

## Desenho da EDA

O roteiro da EDA foi estruturado para diagnosticar escalas, identificar períodos ativos de cada família e evitar qualquer vazamento do conjunto de teste antes da modelagem:

| Seção | Técnica | O que responde |
|:---|:---|:---|
| Distribuições univariadas | Estatística descritiva (`median`, `std`, `skew`) + histogramas `log1p` | Qual é a assimetria das variáveis e quais exigem escala logarítmica? |
| Frequências e desbalanceamento | Contagem de `label` e tabela cruzada por `year` | Qual a proporção `white` vs. ransomware e quantas amostras há por família? |
| Série temporal de famílias | Heatmap de `label` × `ano_mes` (`year` + `day`) | Em que época cada família esteve ativa e qual ano usar para corte treino/teste? |
| Comparação de classes | Boxplots em `log1p` (`white` vs. `ransomware`) | Quais métricas de grafo mais distinguem transações de ransomware? |
| Relações multivariadas | Matriz de correlação de **Spearman** no treino | Quais variáveis são redundantes ou fortemente associadas entre si? |

## Escolhas metodológicas

1. **Uso de `np.log1p` em vez de escala linear:** adotado em gráficos e transformações porque `income` e `weight` têm cauda longuíssima à direita.
2. **Mediana e quartis além da média:** a média é puxada por endereços de altíssimo volume ("baleias"); a mediana representa melhor o comportamento típico de cada família.
3. **Amostragem de `white` apenas para visualização:** nos gráficos (`02_visualizacao_dados.ipynb`) e na matriz de Spearman (`05_analise_exploratoria.ipynb`), mantemos **100% dos registros de ransomware** e amostramos 100.000 `white` para manter os plots legíveis e rápidos sem distorcer a classe minoritária.
4. **EDA multivariada restrita ao treino (`<= 2016`):** no notebook `05_analise_exploratoria.ipynb`, as correlações e perfis são calculados apenas sobre `bitcoinheist_train.parquet` para não vazar padrões do futuro (`2017–2018`).
