# JurisPrev — Pipeline de Modelagem, Treinamento e Avaliação

**[EN-US](README.md) | PT-BR**

> Este documento descreve a arquitetura, as decisões metodológicas e o fluxo de execução dos scripts responsáveis pela otimização de hiperparâmetros, treinamento com validação cruzada e avaliação final dos modelos preditivos do projeto **JurisPrev** (predição de risco de reprovação no exame da Ordem dos Advogados / *Bar Exam*). Todo o pipeline foi projetado seguindo a metodologia **CRISP-DM**, com semente aleatória fixa (`seed = 42`) para reprodutibilidade integral entre os conjuntos de desenvolvimento (`90%`, $N = 20.166$) e de teste cego (`10%`, $N = 2.241$).

---

# Sumário

* [1. Estrutura de Arquivos e Fluxo de Execução](#1-estrutura-de-arquivos-e-fluxo-de-execução)
* [2. Prevenção de *Data Leakage* e Tratamento de Atributos Sensíveis](#2-prevenção-de-data-leakage-e-tratamento-de-atributos-sensíveis)
  * [2.1. Isolamento do Pré-processamento por *Fold*](#21-isolamento-do-pré-processamento-por-fold)
  * [2.2. Exclusão de Variáveis Protegidas na Entrada ($X$)](#22-exclusão-de-variáveis-protegidas-na-entrada-x)
* [3. Otimização de Hiperparâmetros (`tune_hyperparameters.py`)](#3-otimização-de-hiperparâmetros-tune_hyperparameterspy)
  * [3.1. Modelos Avaliados e Espaços de Busca](#31-modelos-avaliados-e-espaços-de-busca)
  * [3.2. Critério de Seleção Anti-*Overfitting*](#32-critério-de-seleção-anti-overfitting)
* [4. Treinamento com Validação Cruzada (`train_models.py`)](#4-treinamento-com-validação-cruzada-train_modelspy)
  * [4.1. Monitoramento Progressivo por Etapas ("Épocas")](#41-monitoramento-progressivo-por-etapas-épocas)
  * [4.2. Função de Custo vs. Critério Interno](#42-função-de-custo-vs-critério-interno)
  * [4.3. Calibração de Limiar ($\tau^*$) e Persistência dos Artefatos](#43-calibração-de-limiar-tau-e-persistência-dos-artefatos)
* [5. Etapa 3: Avaliação Cega, Fairness e Interpretabilidade (`evaluate_test.py`)](#5-etapa-3-avaliação-cega-fairness-e-interpretabilidade-evaluate_testpy)
  * [5.1. Desempenho no Conjunto de Teste Cego](#51-desempenho-no-conjunto-de-teste-cego)
  * [5.2. Auditoria Externa de *Fairness*](#52-auditoria-externa-de-fairness)
  * [5.3. Testes de Hipótese Pareados entre Modelos](#53-testes-de-hipótese-pareados-entre-modelos)
  * [5.4. Interpretabilidade, Ablação e Análise de Sensibilidade](#54-interpretabilidade-ablação-e-análise-de-sensibilidade)
* [6. Dicionário de Arquivos Gerados em `models/results/`](#6-dicionário-de-arquivos-gerados-em-modelsresults)

---

## 1. Estrutura de Arquivos e Fluxo de Execução

Os scripts de modelagem residem em `models/cmd/` e operam de forma encadeada a partir das configurações centralizadas em `models/train_config.yaml`:

```text
juris-prev/
└── models/
    ├── train_config.yaml              # Configurações globais, caminhos e hiperparâmetros otimizados
    ├── dummy_baseline.joblib          # Pipeline serializado do modelo de referência (Dummy)
    ├── logistic_regression.joblib     # Pipeline serializado da Regressão Logística regularizada
    ├── random_forest.joblib           # Pipeline serializado do Random Forest
    ├── cmd/
    │   ├── tune_hyperparameters.py    # Etapa 1: Busca de hiperparâmetros com trava de overfitting
    │   ├── train_models.py            # Etapa 2: Treinamento 5-Fold CV, histórico por etapa e calibração
    │   └── evaluate_test.py           # Etapa 3: Teste cego único, fairness, testes t/Wilcoxon e abalação
    └── results/                       # Relatórios CSV exportados com timestamp
```

## 2. Prevenção de *Data Leakage* e Tratamento de Atributos Sensíveis

### 2.1. Isolamento do Pré-processamento por *Fold*
Embora a camada de dados gere versões materializadas em `data/refined/`, tanto a busca de hiperparâmetros quanto o treinamento com validação cruzada consomem `data/processed/pre_train_val.csv` encapsulando o transformador `JurisPrevPreprocessor` dentro de um `Pipeline` do `scikit-learn`. Dessa forma, a imputação de valores ausentes (medianas/modas), a criação de atributos derivados (`academic_momentum` e `lsat_ugpa_ratio`), a codificação *one-hot* e a padronização (`StandardScaler`) são ajustadas exclusivamente nos $80\%$ de treino de cada *fold*, impedindo qualquer vazamento estatístico para o *fold* de validação ou para o conjunto de teste.

### 2.2. Exclusão de Variáveis Protegidas na Entrada ($X$)
Para evitar que os modelos reproduzam padrões discriminatórios diretos a partir de características demográficas, as colunas sensíveis `race1` e `gender` são explicitamente descartadas da matriz de entrada antes do treinamento e da inferência (`EXCLUDED_SENSITIVE_COLS = ["race1", "gender"]`). Os modelos operam exclusivamente sobre $9$ atributos acadêmicos e socioeconômicos (`lsat`, `ugpa`, `zfygpa`, `zgpa`, `fulltime`, `fam_inc`, `age`, `tier`, `decile1b`), mantendo `sensitive_test.csv` separado para auditoria externa pós-predição.

## 3. Otimização de Hiperparâmetros (`tune_hyperparameters.py`)

O script `tune_hyperparameters.py` avalia o *baseline* e executa uma busca aleatória estratificada (`RandomizedSearchCV` com $5$ *folds* e `n_iter = 40`) otimizando a métrica `roc_auc`, além de monitorar `pr_auc` (*average precision*), `f1` e `neg_brier_score`.

### 3.1. Modelos Avaliados e Espaços de Busca
1. **`dummy_baseline` (`DummyClassifier`):** Estratégia que prevê a probabilidade empírica da classe positiva observada no *fold* de treino ($\text{ROC-AUC} = 0.5000$).
2. **`logistic_regression` (`LogisticRegression`):** Modelo linear obrigatório regularizado, explorando penalização $L_2$ (`solver="lbfgs"`) e penalizações $L_1$/$L_2$ (`solver="liblinear"`), força de regularização $C \in [0.001, 10.0]$ e balanceamento de classes (`class_weight` $\in \{\text{None}, \text{"balanced"}\}$). A penalização $L_1$ atua simultaneamente como seleção embutida de variáveis dentro da validação cruzada.
3. **`random_forest` (`RandomForestClassifier`):** Comitê de árvores de decisão com regularização estrutural via controle de profundidade máxima (`max_depth` $\in \{6, 8, 10, 12, 15\}$), tamanho mínimo de folha (`min_samples_leaf` $\in \{5, 10, 15, 25, 35\}$), mínimo para divisão (`min_samples_split` $\in \{10, 20, 30, 40\}$), subamostragem de atributos (`max_features`) e instâncias (`max_samples`), além de `class_weight`.

### 3.2. Critério de Seleção Anti-*Overfitting*
Para evitar a escolha de configurações superajustadas aos *folds* de treino, o script calcula a lacuna de generalização de cada candidato:

$$\Delta \text{AUC}_{\text{overfit}} = \overline{\text{AUC}}_{\text{treino}} - \overline{\text{AUC}}_{\text{validação}}$$

Entre os candidatos que respeitam o limite $\Delta \text{AUC}_{\text{overfit}} \le 0.04$, seleciona-se aquele com maior $\overline{\text{AUC}}_{\text{validação}}$. Os melhores hiperparâmetros e métricas são gravados automaticamente em `models/train_config.yaml`, acompanhados dos relatórios `tuning_summary_<timestamp>.csv` e `tuning_all_trials_<timestamp>.csv`.

---

## 4. Treinamento com Validação Cruzada (`train_models.py`)

O script `train_models.py` carrega os hiperparâmetros otimizados de `models/train_config.yaml`, remove `race1` e `gender` e treina os três modelos sob `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.

### 4.1. Monitoramento Progressivo por Etapas ("Épocas")
Para acompanhar a convergência e diagnosticar sinais de *overfitting* ou *underfitting* ao longo do ajuste, a função `fit_fold_with_history` registra métricas de treino e validação em checkpoints progressivos (`n_stages = 10`) dentro de cada *fold*:
* **`random_forest`:** Utiliza `warm_start=True` para expandir o comitê incrementalmente de $10\%$ até $100\%$ de `n_estimators` (ex.: `trees=30/300` até `trees=300/300`).
* **`logistic_regression`:** Avança o limite de iterações do otimizador (`max_iter` em checkpoints crescentes até a convergência em `solver_iter`).
* **`dummy_baseline`:** Registra o ajuste analítico único (`prior_fit=1/1`).

Em cada etapa são calculados `train_loss`, `val_loss`, `train_roc_auc`, `val_roc_auc`, `train_pr_auc`, `val_pr_auc`, `val_f1`, `val_recall`, `val_precision` e `val_brier`, exportados para `models/results/<modelo>_train_metrics_<timestamp>.csv`.

### 4.2. Função de Custo vs. Critério Interno
Todas as curvas de perda (`train_loss` e `val_loss`) são avaliadas sob uma régua probabilística comum, a **Binary Cross-Entropy (Log-Loss)**:

$$\mathcal{L}_{\text{Log-Loss}}(y, \hat{p}) = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \Big]$$

Internamente, a `LogisticRegression` minimiza diretamente a $\mathcal{L}_{\text{Log-Loss}}$ somada ao termo de regularização ($L_1$ ou $L_2$), enquanto o `RandomForestClassifier` particiona os nós maximizando a redução da **Impureza de Gini** ($G(m) = 2 p_{m1}(1 - p_{m1})$) e estima $\hat{p}_i$ pela média das proporções nas folhas.

### 4.3. Calibração de Limiar ($\tau^*$) e Persistência dos Artefatos
Dado o forte desbalanceamento da variável alvo ($\approx 5,2\%$ de casos positivos), o corte padrão $\tau = 0.50$ tende a subestimar a classe minoritária. Assim, após coletar as probabilidades *Out-of-Fold* (OOF) nos $20.166$ registros de desenvolvimento, o script busca o limiar $\tau^* \in [0.10, 0.90]$ (passo $0.01$) que maximiza o $F_1$-Score OOF.

Por fim, cada modelo é ajustado em $100\%$ de `pre_train_val.csv` (sem atributos sensíveis) e salvo em `models/<modelo>.joblib` contendo o `Pipeline` completo, `optimal_threshold`, `input_features`, `params` e `trained_at`.

---

## 5. Etapa 3: Avaliação Cega, Fairness e Interpretabilidade (`evaluate_test.py`)

O script `evaluate_test.py` executa a avaliação final **uma única vez** sobre `data/processed/pre_test.csv` ($N = 2.241$), garantindo que nenhum atributo sensível entre nos modelos (`X_test = test_df[input_features]`).

### 5.1. Desempenho no Conjunto de Teste Cego
Cada modelo é avaliado tanto no limiar calibrado via OOF (`optimal_oof`) quanto no limiar padrão (`default_0.50`), gerando matriz de confusão (`TN`, `FP`, `FN`, `TP`), `ROC-AUC`, `PR-AUC`, `Log-Loss`, `Brier Score`, `Accuracy`, `Balanced Accuracy`, `Precision`, `Recall`, `Specificity` e `F1-Score`:

| Modelo | Limiar ($\tau^*$) | ROC-AUC | PR-AUC | $F_1$-Score | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dummy_baseline`** | $0.50$ | $0.5000$ | $0.0522$ | $0.0000$ | $0.0000$ | $0.0000$ |
| **`logistic_regression` ($L_1$)** | $0.80$ | $0.8558$ | $0.2935$ | $0.3264$ | $0.4017$ | $0.2748$ |
| **`random_forest`** | $0.16$ | $0.8615$ | $0.3062$ | $0.3444$ | $0.4872$ | $0.2664$ |

*(Nota: o limiar elevado $\tau^* = 0.80$ na Regressão Logística decorre do uso de `class_weight="balanced"`, que desloca as probabilidades brutas para cima, enquanto o Random Forest sem balanceamento concentra probabilidades próximas à prevalência base e opera melhor em $\tau^* = 0.16$).*

### 5.2. Auditoria Externa de *Fairness*
Cruzando as predições cegas do teste com `data/refined/sensitive_test.csv` por índice alinhado, o script calcula cinco métricas de equidade para `race1` (`black` vs. `white`) e `gender` (`female` vs. `male`):
* **Statistical Parity Difference ($\text{SPD\_Gap}$):** $\mathbb{P}(\hat{Y}=1 \mid A=\text{desprivilegiado}) - \mathbb{P}(\hat{Y}=1 \mid A=\text{privilegiado})$.
* **Disparate Impact ($\text{DI}$):** $\frac{\mathbb{P}(\hat{Y}=1 \mid A=\text{desprivilegiado})}{\mathbb{P}(\hat{Y}=1 \mid A=\text{privilegiado})}$.
* **True Positive Rate Gap ($\text{TPR\_Gap}$ — Igualdade de Oportunidade):** diferença de sensibilidade entre os grupos quando $Y=1$.
* **False Positive Rate Gap ($\text{FPR\_Gap}$):** diferença na taxa de falsos alarmes entre os grupos quando $Y=0$.
* **Equalized Odds Difference:** $\max(|\text{TPR\_Gap}|, |\text{FPR\_Gap}|)$.

Mesmo sem receber `race1` na entrada, ambos os modelos apresentam disparidades raciais expressivas no teste ($\text{SPD\_Gap} = 0.4514$ na Regressão Logística e $0.6094$ no Random Forest), evidenciando o fenômeno de **discriminação por *proxies***: variáveis como `lsat`, `ugpa`, `zfygpa`, `tier` e `fam_inc` carregam correlações estruturais históricas com raça.

### 5.3. Testes de Hipótese Pareados entre Modelos
A função `run_cv_statistical_tests` reavalia os três modelos nas mesmas $5$ partições de validação cruzada e aplica o **teste $t$ pareado de Student** e o **teste não paramétrico de Wilcoxon** sobre os escores de `ROC-AUC` e `PR-AUC` para os pares `LR vs. Dummy`, `RF vs. Dummy` e `RF vs. LR`. Como os *folds* de treinamento compartilham $75\%$ das observações entre si, a premissa de independência entre amostras é parcialmente violada, razão pela qual os resultados paramétricos e não paramétricos são reportados em conjunto e interpretados com cautela metodológica.

### 5.4. Interpretabilidade, Ablação e Análise de Sensibilidade
* **Coeficientes, *Odds Ratios* e $p$-valores (`extract_interpretability`):** Para a Regressão Logística ajustada sobre atributos padronizados, extraem-se os coeficientes $\beta_j$, os erros padrão assintóticos via matriz de informação de Fisher regularizada ($\mathbf{X}^\top \mathbf{W} \mathbf{X} + \frac{1}{C}\mathbf{I}$), estatísticas $z$, $p$-valores de Wald e as razões de chances $\text{OR}_j = e^{\beta_j}$ com intervalos de confiança de $95\%$. Para o Random Forest, extrai-se a importância média por redução de impureza de Gini.
* **Ablação e Sensibilidade (`run_ablation_and_sensitivity`):** Neutraliza-se individualmente cada atributo principal (`zfygpa`, `lsat`, `ugpa`, `tier`, `fam_inc`) pela mediana/moda do *fold* de treino dentro do CV de $5$ *folds* (preservando o esquema do `JurisPrevPreprocessor` sem tocar nos rótulos de teste) para medir a queda $\Delta \text{ROC-AUC}$ e $\Delta \text{PR-AUC}$. Complementarmente, aplica-se uma perturbação de $-1\text{ DP}$ e $+1\text{ DP}$ em `X_test` para quantificar o deslocamento direcional da probabilidade média de risco prevista.

---

## 6. Dicionário de Arquivos Gerados em `models/results/`

| Arquivo CSV | Script Origem | Conteúdo Principal |
| :--- | :--- | :--- |
| `tuning_summary_<ts>.csv` | `tune_hyperparameters.py` | Métricas médias de CV, desvio padrão e $\Delta \text{AUC}_{\text{overfit}}$ dos modelos selecionados |
| `tuning_all_trials_<ts>.csv` | `tune_hyperparameters.py` | Histórico completo de todas as combinações testadas no `RandomizedSearchCV` |
| `<modelo>_train_metrics_<ts>.csv` | `train_models.py` | Evolução por *fold* e etapa ("época") de `train_loss`, `val_loss`, `ROC-AUC`, `PR-AUC`, `F1` e `Brier` |
| `cv_training_summary_<ts>.csv` | `train_models.py` | Resumo consolidado do CV, limiares calibrados $\tau^*$, métricas OOF e caminhos dos `.joblib` |
| `<modelo>_test_metrics_<ts>.csv` | `evaluate_test.py` | Métricas no teste cego para `optimal_oof` ($\tau^*$) e `default_0.50`, matriz de confusão e *gaps* |
| `test_evaluation_summary_<ts>.csv` | `evaluate_test.py` | Tabela comparativa unificada dos três modelos no conjunto de teste cego |
| `fairness_audit_test_<ts>.csv` | `evaluate_test.py` | Auditoria detalhada de $\text{SPD\_Gap}$, $\text{DI}$, $\text{TPR\_Gap}$, $\text{FPR\_Gap}$ e *Equalized Odds* por grupo |
| `statistical_tests_<ts>.csv` | `evaluate_test.py` | Resultados dos testes $t$ pareado e Wilcoxon nos $5$ *folds* para `ROC-AUC` e `PR-AUC` |
| `feature_interpretability_<ts>.csv` | `evaluate_test.py` | Coeficientes $\beta$, *Odds Ratios* ($e^{\beta}$), IC $95\%$, $p$-valores de Wald e importâncias Gini |
| `ablation_sensitivity_<ts>.csv` | `evaluate_test.py` | Queda de desempenho na abalação por CV e variação da probabilidade média sob perturbação $\pm 1\text{ DP}$ |