# Expected Loss / ECL com LightGBM

Projeto de modelagem de risco de crédito para estimar a **perda esperada** de uma carteira a partir de três componentes:

$$
EL = PD \times LGD \times EAD
$$

- **PD — Probability of Default:** probabilidade de a operação entrar em default em 12 meses.
- **LGD — Loss Given Default:** fração da exposição que se espera perder caso o default aconteça.
- **EAD — Exposure at Default:** exposição estimada no momento do default, modelada por meio do **CCF — Credit Conversion Factor**.

Os três componentes são modelados separadamente com LightGBM e combinados operação a operação para estimar a perda esperada da carteira no período de teste.

## Base de dados

A base é **sintética** e contém operações de crédito de 2022 a 2025, enriquecidas com variáveis macroeconômicas mensais.

- Operações: **70.000**
- Colunas na base analítica: **37**
- Treino: **52.504 operações** de 2022 a 2024
- Teste out-of-time: **17.496 operações** de 2025
- Taxa de default no teste: **9,69%**

As informações incluem produto, canal de origem, região, garantia, score, renda, tempo de relacionamento, consultas de crédito, atrasos, utilização do limite, loan-to-value, prazo, valores contratados e limites.

As variáveis macroeconômicas são:

- Selic;
- CDI;
- IPCA acumulado em 12 meses;
- juro real;
- taxa média de desemprego;
- crescimento do PIB em 12 meses;
- índice de confiança.

## Estrutura do repositório

```text
.
├── Dados.csv
├── Dados.db
├── Modelo EL.ipynb
└── Spark_e_sql_databricks.ipynb
```

- `Dados.csv`: base analítica já unindo operações de crédito e variáveis macroeconômicas.
- `Dados.db`: banco SQLite com as tabelas `operacoes_credito` e `dados_macroeconomicos`.
- `Modelo EL.ipynb`: seleção de variáveis, treinamento dos modelos de PD, LGD e CCF/EAD, avaliação e cálculo da perda esperada.
- `Spark_e_sql_databricks.ipynb`: importação das tabelas do SQLite para o Databricks e junção das operações com os dados macroeconômicos usando Spark SQL.

## ETL com Spark SQL e Databricks

O notebook `Spark_e_sql_databricks.ipynb` mostra o fluxo de preparação da base:

1. lê as tabelas existentes no arquivo `Dados.db`;
2. cria um schema no catálogo do Databricks;
3. grava as tabelas de operações e dados macroeconômicos nesse schema;
4. une as duas tabelas por `safra_ano_mes = ano_mes` usando Spark SQL;
5. ordena a base por ano, safra e operação;
6. converte o resultado para Pandas para a etapa de modelagem.

O caminho do banco está representado como `Path_to.../Dados.db` e precisa ser substituído pelo caminho real no ambiente do Databricks.

## Divisão temporal

A avaliação é **out-of-time**:

- **Treino:** operações com `ano < 2025`;
- **Teste:** operações de `2025`.

Assim, os modelos são avaliados em um período posterior ao usado no treinamento, em vez de uma divisão aleatória que misturaria as safras.

## Modelo de PD

A PD estima a probabilidade de `flag_default_12m = 1` para todas as operações.

Antes do treinamento, as variáveis candidatas foram avaliadas por **Information Value (IV)** somente no período de treino. Foram selecionadas as variáveis com IV entre **0,02 e 0,50**:

- `atrasos_12m`;
- `valor_parcela_mensal`;
- `saldo_utilizado_origem`;
- `consultas_credito_6m`;
- `renda_mensal`;
- `valor_contratado`;
- `limite_concedido`.

O modelo utilizado foi um `LGBMClassifier` com 400 árvores, `learning_rate = 0,03`, `num_leaves = 15`, `min_child_samples = 40`, subsampling, colsampling e regularização L2.

### Resultados da PD no teste de 2025

| Métrica | Resultado |
|---|---:|
| AUC-ROC | 0,8932 |
| Gini | 0,7863 |
| KS | 0,6217 |
| Brier Score | 0,06180 |
| PD média prevista | 9,79% |
| PD observada | 9,69% |
| PSI do score | 0,000631 |

A PD média prevista ficou próxima da taxa observada, e o PSI baixo indica pouca mudança na distribuição do score entre o treino e o teste nesta base sintética.

O notebook também traz, como alternativa não executada, uma regressão logística com imputação pela mediana e padronização das variáveis.

## Modelo de LGD

A LGD foi treinada somente nas operações que entraram em default, pois a perda percentual realizada só é observada nesses casos.

Variáveis utilizadas:

- `tem_garantia`;
- `loan_to_value`;
- `taxa_desemprego_media_pct`;
- `ipca_acumulado_12m_pct`;
- `juro_real_aa`;
- `pib_crescimento_12m_pct`;
- `selic_meta_aa`;
- `cdi_aa`.

O modelo foi um `LGBMRegressor` com 500 árvores, `learning_rate = 0,01`, profundidade máxima 4 e `num_leaves = 25`. As previsões foram limitadas ao intervalo de 0 a 1.

### Resultados da LGD nos defaults do teste

| Métrica | Resultado |
|---|---:|
| MAE | 0,06024 |
| MSE | 0,005712 |
| RMSE | 0,07557 |
| R² | 0,6639 |

## Modelo de EAD via CCF

A exposição no default foi estimada indiretamente pelo CCF, que representa a fração do limite ainda não utilizado que tende a ser consumida até o default.

Variáveis utilizadas:

- `score_credito`;
- `atrasos_12m`;
- `consultas_credito_6m`;
- `utilizacao_limite_pct`;
- `selic_meta_aa`;
- `taxa_desemprego_media_pct`;
- `pib_crescimento_12m_pct`.

O CCF foi modelado com `LGBMRegressor`, treinado somente nos defaults, e limitado ao intervalo de 0 a 1. A EAD prevista foi calculada por:

$$
EAD = saldo\ utilizado\ na\ origem + CCF \times limite\ não\ utilizado
$$

### Resultados da EAD nos defaults do teste

| Métrica | Resultado |
|---|---:|
| MAE | R$ 382,46 |
| MSE | 397.185,89 |
| RMSE | R$ 630,23 |
| R² | 0,9985 |

## Perda esperada da carteira

Depois de prever PD, LGD e EAD para todas as operações de 2025, a perda esperada de cada operação foi calculada por:

$$
EL_i = PD_i \times LGD_i \times EAD_i
$$

O resultado agregado foi:

| Resultado | Valor |
|---|---:|
| EL estimada | R$ 27.114.516,71 |
| Perda realizada | R$ 26.889.726,87 |
| Diferença | R$ 224.789,84 |
| Erro relativo | **+0,84%** |

Também foi feita uma decomposição da diferença entre a perda estimada e a realizada:

| Componente | Impacto |
|---|---:|
| PD | R$ 327.728,82 |
| LGD | R$ -137.361,74 |
| EAD via CCF | R$ 34.422,63 |
| Soma dos impactos | R$ 224.789,71 |

A maior contribuição para a superestimativa veio da PD. Esse efeito foi parcialmente compensado pela LGD, enquanto o impacto da EAD foi menor.

## Como executar

Instale as bibliotecas utilizadas:

```bash
pip install pandas numpy scipy scikit-learn lightgbm jupyter
```

Para reproduzir a modelagem localmente, execute `Modelo EL.ipynb` na mesma pasta de `Dados.csv`.

O notebook `Spark_e_sql_databricks.ipynb` deve ser executado em um ambiente Databricks com Spark disponível. Antes de rodá-lo, substitua `Path_to.../Dados.db` pelo caminho real do arquivo e ajuste o nome do schema, se necessário.

## Limitações e próximos passos

- A base é sintética, portanto as métricas não representam desempenho esperado em uma carteira real.
- O projeto estima uma perda esperada simplificada em 12 meses. Ele não implementa toda a estrutura contábil de ECL/IFRS 9, como estágios de risco, perda esperada ao longo da vida, desconto a valor presente e cenários macroeconômicos ponderados.
- LGD e CCF são treinados somente nos defaults observados, o que exige cuidado com seleção da amostra e mudanças no perfil dos clientes que entram em default.
- As variáveis macroeconômicas estão associadas ao mês da safra. Em uma aplicação real, é necessário garantir que somente informações disponíveis na data de observação sejam usadas.
- Próximas evoluções possíveis incluem calibração da PD por faixas, comparação com regressão logística com WoE, análise de importância das variáveis, validação por safra e segmentação dos resultados por produto, garantia e região.
