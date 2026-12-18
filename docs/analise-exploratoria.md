# Análise exploratória

Esta página resume a análise exploratória (EDA) da base **como ela chega**
(`data/raw/BitcoinHeistData.csv`): o que foi analisado, o que foi encontrado e que decisões isso
levou para a preparação e a modelagem.

## Notebooks

| Notebook | Objetivo | O que faz | Saídas |
|:---|:-:|:---|:---|
| `notebooks/00-dicionario-dados.ipynb` | 3 | descreve cada coluna: significado, faixa, cardinalidade, ausentes e tipo; define as escalas ordinais | `data/processed/dicionario.csv`, `escala.csv` |
| `notebooks/01-analise-exploratoria.ipynb` | 1, 2, 3 | o roteiro de oito etapas abaixo, sobre a base inteira | figuras em `docs/imagens/eda/`, tabelas em `docs/tabelas/eda/` |

A coluna **Objetivo** segue a numeração dos [critérios de sucesso](criterios-sucesso.md). Cada
figura tem ao lado a tabela que a produziu. Só as três figuras desta página são versionadas:
executar o notebook 01 recria as demais (leva alguns minutos, são 2,9 milhões de linhas).

## Roteiro

| Etapa | O que responde |
|:---|:---|
| 1. Distribuição dos atributos | como se comporta cada característica |
| 2. Análise univariada | frequências, localização, dispersão, assimetria e curtose de cada variável |
| 3. Análise bivariada | se a variação de uma variável acompanha a de outra; `white` × ransomware variável a variável |
| 4. Análise multivariada | análise de correspondência entre os pares de nominais e ordinais |
| 5. Valores ausentes | onde falta dado e quanto pesa |
| 6. Valores discrepantes | registros fora do esperado (IQR) |
| 7. Correlação | Spearman entre as numéricas e com o indicador `ransomware` |
| 8. Seleção de características | o papel de cada coluna nas etapas seguintes |

Cada etapa percorre as variáveis de cada tipo (nominal, contínua, discreta, temporal, ordinal).
Para cobrir todos os tipos, o notebook deriva `classe`, `familia`, `fonte_rotulo`,
`tipo_endereco`, `log10_income_btc`, `log1p_weight`, `dias_endereco`, `data`, `mes`,
`dia_semana` e as faixas ordinais `faixa_income` e `faixa_length`.

## Principais achados

1. **Desbalanceamento:** só 1,42% dos registros são de ransomware (41.413 de 2.916.697).
   Acurácia não serve; a avaliação usa PR-AUC e recall da classe ransomware.
2. **A proporção é artefato da amostragem:** 98,7% dos dias têm exatamente 1.000 registros
   `white`, enquanto o ransomware entra inteiro. A prevalência da base não é a da rede.
3. **27 famílias, muito concentradas:** CryptoWall, CryptoLocker, Cerber e Locky somam 90,7%
   do ransomware; 11 famílias têm 10 registros ou menos. Na classificação por família, as raras
   são agrupadas em `outras`.
4. **O ransomware some no fim do período:** 3.486 registros em 2017 e só 3 em 2018. Uma divisão
   que teste em 2018 fica praticamente sem positivos.
5. **Endereços repetidos:** 12,2% dos endereços de ransomware aparecem em mais de um dia, contra
   3,6% dos `white`.
6. **Nenhuma variável separa as classes sozinha:** a de maior efeito é o valor recebido
   (`log10_income_btc`), com P(ransomware > `white`) = 0,433, perto de 0,5 (nenhuma
   separação). O sinal, se existir, está na combinação das variáveis.
7. **Armadilha:** `dias_endereco` parece o melhor separador (P = 0,736), mas é artefato da
   amostragem: o `white` é sorteado a cada dia e raramente se repete. Fica fora do modelo.
8. **Resgates têm valor típico:** 60,0% dos registros de ransomware recebem de 1 a 10 BTC no
   dia, contra 42,3% dos `white`. Valores altos são raros no ransomware.
9. **Caudas longuíssimas:** assimetria de 228 no `income` e 243 no `weight`. É preciso `log`
   antes de K-means, KNN e PCA.
10. **Correlação:** o par mais correlacionado (fora versões da mesma variável) é `faixa_length`
    × `count` (Spearman 0,75).
11. **Formato do endereço:** 1,56% de ransomware entre os P2PKH e 0,004% entre os P2SH (11 de
    262.023). Sinal forte, mas que pode refletir as fontes do rótulo.
12. **Qualidade:** 4 registros com `address = unknown` e 2.616 registros de CryptoLocker
    anteriores a setembro de 2013, quando a família surgiu. O período real da base é de janeiro
    de 2011 a novembro de 2018.
13. **Multivariada:** fora os pares triviais, a associação mais forte é `familia` ×
    `faixa_income` (97,99% da inércia em duas dimensões): cada família tem sua faixa de resgate.

## Período de atividade das famílias

Responde ao objetivo 3. Cada família tem uma janela própria: CryptoLocker de 2013 a 2015 (com
os registros suspeitos desde 2011), CryptoWall de 2014 a 2015, Locky e Cerber de 2016 a 2017,
CryptXXX só entre maio e outubro de 2016.

![Período de atividade de cada família](imagens/eda/univariada-temporal-vida-das-familias.png)

![White × ransomware: tamanho do efeito de cada variável](imagens/eda/bivariada-classe-tamanho-do-efeito.png)

![Correlação de Spearman](imagens/eda/correlacao.png)

## Decisões que a análise levou adiante

| Achado | Decisão | Onde |
|:---|:---|:---|
| desbalanceamento (1, 2) | PR-AUC e recall; peso por classe; nada de acurácia | 03, 04-1, 05 |
| famílias raras (3) | `familia_grupo`: famílias com menos de 200 registros em `outras` | 02 |
| 2018 sem ransomware (4) | teste em 2017; 2018 vira monitoramento | 03 |
| endereços repetidos (5) | coluna `endereco_no_treino` para medir o efeito na avaliação | 03, 05 |
| `dias_endereco` e calendário (7, 2) | excluídos dos atributos | 02, 03 |
| caudas longas (9) | `log1p` antes do `MinMaxScaler` | 03 |
| `fonte_rotulo` | excluída: só existe para ransomware (vazamento) | 03 |
| qualidade (12) | `unknown` removidos; CryptoLocker anterior a set/2013 marcado e fora do treino | 02, 03 |
