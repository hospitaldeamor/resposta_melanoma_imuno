# Versão simples

Predição de resposta à imunoterapia em melanoma (1ª linha, n = 95) a partir do hemograma.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `dados/originais/` | As duas planilhas originais (não editar) |
| `dados/processados/` | Bases geradas pelo notebook 01 |
| `01_ETL.ipynb` | Junta as planilhas, calcula os índices (NLR, PLR, SII...) e salva as bases em `dados/processados/` |
| `01b_Analise_Exploratoria.ipynb` | Análise exploratória da coorte: Tabela 1 por grupo, distribuições, AUC de cada variável sozinha, valores extremos, correlação e categóricas. Salva em `resultados/exploratoria/` |
| `ajuste_hiperparametros.py` | (Opcional, antes do 02) Escolhe hiperparâmetros por grade com validação cruzada aninhada e salva em `resultados/hiperparametros/` |
| `02_Modelagem.ipynb` | Treina e avalia os 12 modelos com validação cruzada, compara com o LDH sozinho e explica o melhor modelo com SHAP |
| `funcoes.py` | Funções auxiliares usadas no notebook 02 (correlação, Boruta, pré-processamento, avaliação) |
| `resultados/` | Tabelas, figuras e o modelo final salvos pelo notebook 02 |
| `cache/` | Temporário. É recriado a cada execução e pode ser apagado. |

## Como rodar

1. Abra o notebook e selecione o kernel **"Python (melanoma-imuno)"** no canto superior direito.
2. Rode `01_ETL.ipynb` (segundos) e depois `02_Modelagem.ipynb` (~30 min).

> O kernel "Python (melanoma-imuno)" usa o ambiente `C:\Users\u14238\.venvs\melanoma-imuno`.
> Com o Python padrão do computador, o TabPFN não funciona, porque não é compatível com o
> scikit-learn 1.10.

## Manutenção

| Quero... | Onde mudar |
|---|---|
| Adicionar ou remover um modelo | dicionário `modelos` (notebook 02, seção 3) |
| Mudar hiperparâmetros | dicionário `modelos` (fixos) ou grades em `MODELOS` no `ajuste_hiperparametros.py`; `USAR_AJUSTADOS = False` no notebook ignora o ajuste |
| Mudar o limiar de correlação | `remover_correlacionadas(..., limiar=0.8)` (seção 2) |
| Mudar o número de folds ou de repetições | `RepeatedStratifiedKFold(n_splits=5, n_repeats=3)` (seção 4) |
| Rodar mais rápido para testar | `n_repeats=1` e/ou `SeletorBoruta(max_iter=30)` |
| Adicionar uma métrica | dicionário `metricas` (seção 4) |
| Incluir ou excluir variáveis | listas `revelam_desfecho`, `outras` e `colunas_categoricas` (seção 1) |

## Metodologia (resumo para o artigo)

Variáveis numéricas com correlação de Spearman > 0,8 com outra variável foram removidas. Para
cada classificador, montou-se um pipeline com imputação (mediana ou moda), padronização,
codificação one-hot, seleção de variáveis por Boruta (perc = 90) e o modelo. O desempenho foi
estimado por validação cruzada estratificada repetida (5 folds × 3 repetições), com todo o
pipeline, inclusive o Boruta, reajustado no treino de cada fold. Foram avaliados 12
classificadores com hiperparâmetros fixos, entre eles o TabPFN v2, e uma regressão logística só
com o log-LDH como referência. A métrica principal foi a AUC-ROC, reportada como média ± DP nos
15 folds. O melhor modelo foi reajustado em toda a coorte e interpretado por valores SHAP.
