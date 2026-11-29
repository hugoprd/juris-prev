# JurisPrev — Modeling, Training, and Evaluation Pipeline

**EN-US | [PT-BR](README-PTBR.md)**

> This document describes the architecture, methodological decisions, and execution workflow of the scripts responsible for hyperparameter optimization, cross-validated training, and final evaluation of the predictive models in the **JurisPrev** project (predicting the risk of failing the Bar Exam). The entire pipeline was designed following the **CRISP-DM** methodology, with a fixed random seed (`seed = 42`) to ensure full reproducibility across the development set (`90%`, $N = 20,166$) and the blind test set (`10%`, $N = 2,241$).

---

## Table of Contents

* [1. File Structure and Execution Workflow](#1-file-structure-and-execution-workflow)
* [2. *Data Leakage* Prevention and Sensitive Attribute Handling](#2-data-leakage-prevention-and-sensitive-attribute-handling)
  * [2.1. Fold-Isolated Preprocessing](#21-fold-isolated-preprocessing)
  * [2.2. Exclusion of Protected Variables from Model Inputs ($X$)](#22-exclusion-of-protected-variables-from-model-inputs-x)
* [3. Hyperparameter Optimization (`tune_hyperparameters.py`)](#3-hyperparameter-optimization-tune_hyperparameterspy)
  * [3.1. Evaluated Models and Search Spaces](#31-evaluated-models-and-search-spaces)
  * [3.2. Anti-*Overfitting* Selection Criterion](#32-anti-overfitting-selection-criterion)
* [4. Cross-Validated Training (`train_models.py`)](#4-cross-validated-training-train_modelspy)
  * [4.1. Progressive Stage Monitoring ("Epochs")](#41-progressive-stage-monitoring-epochs)
  * [4.2. Cost Function vs. Internal Objective Criterion](#42-cost-function-vs-internal-objective-criterion)
  * [4.3. Threshold Calibration ($\tau^*$) and Artifact Persistence](#43-threshold-calibration-tau-and-artifact-persistence)
* [5. Stage 3: Blind Evaluation, Fairness, and Interpretability (`evaluate_test.py`)](#5-stage-3-blind-evaluation-fairness-and-interpretability-evaluate_testpy)
  * [5.1. Performance on the Blind Test Set](#51-performance-on-the-blind-test-set)
  * [5.2. External *Fairness* Audit](#52-external-fairness-audit)
  * [5.3. Paired Hypothesis Tests Between Models](#53-paired-hypothesis-tests-between-models)
  * [5.4. Interpretability, Ablation, and Sensitivity Analysis](#54-interpretability-ablation-and-sensitivity-analysis)
* [6. Dictionary of Generated Files in `models/results/`](#6-dictionary-of-generated-files-in-modelsresults)

---

## 1. File Structure and Execution Workflow

The modeling scripts reside in `models/cmd/` and operate sequentially from the centralized configurations stored in `models/train_config.yaml`:

```text
juris-prev/
└── models/
    ├── train_config.yaml              # Global configurations, paths, and optimized hyperparameters
    ├── dummy_baseline.joblib          # Serialized pipeline of the reference baseline model (Dummy)
    ├── logistic_regression.joblib     # Serialized pipeline of the regularized Logistic Regression
    ├── random_forest.joblib           # Serialized pipeline of the Random Forest classifier
    ├── cmd/
    │   ├── tune_hyperparameters.py    # Stage 1: Hyperparameter search with overfitting guard
    │   ├── train_models.py            # Stage 2: 5-Fold CV training, stage history, and calibration
    │   └── evaluate_test.py           # Stage 3: Single blind test, fairness, t/Wilcoxon tests, and ablation
    └── results/                       # Timestamped CSV evaluation reports
```

## 2. *Data Leakage* Prevention and Sensitive Attribute Handling

### 2.1. Fold-Isolated Preprocessing
Although the data layer generates materialized datasets in `data/refined/`, both hyperparameter tuning and cross-validated training consume `data/processed/pre_train_val.csv` by encapsulating the `JurisPrevPreprocessor` transformer inside a `scikit-learn` `Pipeline`. Consequently, missing-value imputation (medians/modes), engineered feature creation (`academic_momentum` and `lsat_ugpa_ratio`), one-hot encoding, and standardization (`StandardScaler`) are fitted exclusively on the $80\%$ training split of each fold, preventing any statistical leakage into the validation fold or the blind test set.

### 2.2. Exclusion of Protected Variables from Model Inputs ($X$)
To prevent the models from learning direct discriminatory patterns from demographic attributes, the sensitive columns `race1` and `gender` are explicitly dropped from the input feature matrix prior to training and inference (`EXCLUDED_SENSITIVE_COLS = ["race1", "gender"]`). The models rely strictly on $9$ academic and socioeconomic features (`lsat`, `ugpa`, `zfygpa`, `zgpa`, `fulltime`, `fam_inc`, `age`, `tier`, `decile1b`), while keeping `sensitive_test.csv` isolated for post-prediction external fairness auditing.

## 3. Hyperparameter Optimization (`tune_hyperparameters.py`)

The `tune_hyperparameters.py` script evaluates the baseline and runs a stratified randomized search (`RandomizedSearchCV` with $5$ folds and `n_iter = 40`) optimizing `roc_auc`, while also tracking `pr_auc` (average precision), `f1`, and `neg_brier_score`.

### 3.1. Evaluated Models and Search Spaces
1. **`dummy_baseline` (`DummyClassifier`):** Reference strategy predicting the empirical positive class prior observed in the training fold ($\text{ROC-AUC} = 0.5000$).
2. **`logistic_regression` (`LogisticRegression`):** Mandatory regularized linear model exploring $L_2$ penalty (`solver="lbfgs"`) and $L_1$/$L_2$ penalties (`solver="liblinear"`), regularization strength $C \in [0.001, 10.0]$, and class balancing (`class_weight` $\in \{\text{None}, \text{"balanced"}\}$). The $L_1$ penalty simultaneously acts as embedded feature selection inside cross-validation.
3. **`random_forest` (`RandomForestClassifier`):** Decision tree ensemble with structural regularization via maximum depth control (`max_depth` $\in \{6, 8, 10, 12, 15\}$), minimum leaf size (`min_samples_leaf` $\in \{5, 10, 15, 25, 35\}$), minimum split size (`min_samples_split` $\in \{10, 20, 30, 40\}$), feature subsampling (`max_features`), instance subsampling (`max_samples`), and `class_weight`.

### 3.2. Anti-*Overfitting* Selection Criterion
To avoid selecting hyperparameter configurations that overfit the training folds, the script computes the generalization gap of every candidate:

$$\Delta \text{AUC}_{\text{overfit}} = \overline{\text{AUC}}_{\text{train}} - \overline{\text{AUC}}_{\text{validation}}$$

Among candidates satisfying $\Delta \text{AUC}_{\text{overfit}} \le 0.04$, the configuration with the highest $\overline{\text{AUC}}_{\text{validation}}$ is selected. The winning hyperparameters and validation metrics are automatically written to `models/train_config.yaml`, alongside `tuning_summary_<timestamp>.csv` and `tuning_all_trials_<timestamp>.csv`.

---

## 4. Cross-Validated Training (`train_models.py`)

The `train_models.py` script loads the tuned hyperparameters from `models/train_config.yaml`, removes `race1` and `gender`, and trains all three models under `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.

### 4.1. Progressive Stage Monitoring ("Epochs")
To track convergence and diagnose signs of overfitting or underfitting throughout model fitting, `fit_fold_with_history` records training and validation metrics across progressive checkpoints (`n_stages = 10`) within each fold:
* **`random_forest`:** Uses `warm_start=True` to grow the ensemble incrementally from $10\%$ to $100\%$ of `n_estimators` (e.g., `trees=30/300` up to `trees=300/300`).
* **`logistic_regression`:** Advances the optimizer iteration cap (`max_iter` across increasing checkpoints until convergence at `solver_iter`).
* **`dummy_baseline`:** Logs the single analytical prior fit (`prior_fit=1/1`).

At each stage, `train_loss`, `val_loss`, `train_roc_auc`, `val_roc_auc`, `train_pr_auc`, `val_pr_auc`, `val_f1`, `val_recall`, `val_precision`, and `val_brier` are recorded and exported to `models/results/<model>_train_metrics_<timestamp>.csv`.

### 4.2. Cost Function vs. Internal Objective Criterion
All loss trajectories (`train_loss` and `val_loss`) are evaluated under a unified probabilistic metric, **Binary Cross-Entropy (Log-Loss)**:

$$\mathcal{L}_{\text{Log-Loss}}(y, \hat{p}) = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \Big]$$

Internally, `LogisticRegression` directly minimizes $\mathcal{L}_{\text{Log-Loss}}$ plus the regularization penalty ($L_1$ or $L_2$), whereas `RandomForestClassifier` partitions tree nodes by maximizing **Gini Impurity** reduction ($G(m) = 2 p_{m1}(1 - p_{m1})$) and estimates $\hat{p}_i$ by averaging leaf class proportions across trees.

### 4.3. Threshold Calibration ($\tau^*$) and Artifact Persistence
Due to the pronounced class imbalance in the target variable ($\approx 5.2\%$ positive cases), the default $\tau = 0.50$ cutoff under-predicts the minority class. After collecting Out-of-Fold (OOF) predicted probabilities across all $20,166$ development records, the script searches for the decision threshold $\tau^* \in [0.10, 0.90]$ (step $0.01$) that maximizes the OOF $F_1$-Score.

Finally, each model is fitted on $100\%$ of `pre_train_val.csv` (excluding sensitive attributes) and serialized to `models/<model>.joblib` containing the full `Pipeline`, `optimal_threshold`, `input_features`, `params`, and `trained_at`.

---

## 5. Stage 3: Blind Evaluation, Fairness, and Interpretability (`evaluate_test.py`)

The `evaluate_test.py` script performs the final evaluation **once** on `data/processed/pre_test.csv` ($N = 2,241$), ensuring strictly non-sensitive features enter the models (`X_test = test_df[input_features]`).

### 5.1. Performance on the Blind Test Set
Each model is evaluated at both the OOF-calibrated threshold (`optimal_oof`) and the default threshold (`default_0.50`), reporting confusion matrix counts (`TN`, `FP`, `FN`, `TP`), `ROC-AUC`, `PR-AUC`, `Log-Loss`, `Brier Score`, `Accuracy`, `Balanced Accuracy`, `Precision`, `Recall`, `Specificity`, and `F1-Score`:

| Model | Threshold ($\tau^*$) | ROC-AUC | PR-AUC | $F_1$-Score | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dummy_baseline`** | $0.50$ | $0.5000$ | $0.0522$ | $0.0000$ | $0.0000$ | $0.0000$ |
| **`logistic_regression` ($L_1$)** | $0.80$ | $0.8558$ | $0.2935$ | $0.3264$ | $0.4017$ | $0.2748$ |
| **`random_forest`** | $0.16$ | $0.8615$ | $0.3062$ | $0.3444$ | $0.4872$ | $0.2664$ |

*(Note: the high optimal threshold $\tau^* = 0.80$ for Logistic Regression stems from `class_weight="balanced"`, which shifts predicted probabilities upward, whereas the unweighted Random Forest concentrates probabilities near the base prevalence and performs best at $\tau^* = 0.16$).*

### 5.2. External *Fairness* Audit
Aligning the blind test predictions with `data/refined/sensitive_test.csv` by row index, the script computes five group fairness metrics for `race1` (`black` vs. `white`) and `gender` (`female` vs. `male`):
* **Statistical Parity Difference ($\text{SPD\_Gap}$):** $\mathbb{P}(\hat{Y}=1 \mid A=\text{unprivileged}) - \mathbb{P}(\hat{Y}=1 \mid A=\text{privileged})$.
* **Disparate Impact ($\text{DI}$):** $\frac{\mathbb{P}(\hat{Y}=1 \mid A=\text{unprivileged})}{\mathbb{P}(\hat{Y}=1 \mid A=\text{privileged})}$.
* **True Positive Rate Gap ($\text{TPR\_Gap}$ — Equal Opportunity):** sensitivity difference between subgroups when $Y=1$.
* **False Positive Rate Gap ($\text{FPR\_Gap}$):** false alarm rate difference between subgroups when $Y=0$.
* **Equalized Odds Difference:** $\max(|\text{TPR\_Gap}|, |\text{FPR\_Gap}|)$.

Even without receiving `race1` as an input feature, both models exhibit substantial racial disparities on the test set ($\text{SPD\_Gap} = 0.4514$ for Logistic Regression and $0.6094$ for Random Forest), illustrating **proxy discrimination**: academic and socioeconomic predictors such as `lsat`, `ugpa`, `zfygpa`, `tier`, and `fam_inc` carry historical structural correlations with race.

### 5.3. Paired Hypothesis Tests Between Models
The `run_cv_statistical_tests` function re-evaluates all three models across the exact same $5$ cross-validation splits and applies both the **paired Student's $t$-test** and the **non-parametric Wilcoxon signed-rank test** on fold `ROC-AUC` and `PR-AUC` scores for the pairs `LR vs. Dummy`, `RF vs. Dummy`, and `RF vs. LR`. Because training folds share $75\%$ of observations across splits, the sample independence assumption is partially violated; therefore, both parametric and non-parametric $p$-values are reported together and interpreted with appropriate methodological caution.

### 5.4. Interpretability, Ablation, and Sensitivity Analysis
* **Coefficients, Odds Ratios, and $p$-values (`extract_interpretability`):** For Logistic Regression fitted on standardized features, the script extracts coefficients $\beta_j$, asymptotic standard errors via the regularized Fisher Information Matrix ($\mathbf{X}^\top \mathbf{W} \mathbf{X} + \frac{1}{C}\mathbf{I}$), $z$-statistics, Wald $p$-values, and Odds Ratios $\text{OR}_j = e^{\beta_j}$ with $95\%$ confidence intervals. For Random Forest, mean decrease in Gini impurity is reported.
* **Ablation and Sensitivity (`run_ablation_and_sensitivity`):** Each key predictor (`zfygpa`, `lsat`, `ugpa`, `tier`, `fam_inc`) is individually neutralized using its training-fold median/mode inside 5-fold CV (preserving the `JurisPrevPreprocessor` schema without touching test labels) to measure $\Delta \text{ROC-AUC}$ and $\Delta \text{PR-AUC}$ drops. Additionally, $-1\text{ SD}$ and $+1\text{ SD}$ perturbations are applied on `X_test` to quantify directional shifts in mean predicted risk probability.

---

## 6. Dictionary of Generated Files in `models/results/`

| CSV File | Source Script | Main Contents |
| :--- | :--- | :--- |
| `tuning_summary_<ts>.csv` | `tune_hyperparameters.py` | Mean CV metrics, standard deviations, and $\Delta \text{AUC}_{\text{overfit}}$ for selected models |
| `tuning_all_trials_<ts>.csv` | `tune_hyperparameters.py` | Complete log of all hyperparameter combinations evaluated in `RandomizedSearchCV` |
| `<model>_train_metrics_<ts>.csv` | `train_models.py` | Per-fold and per-stage ("epoch") evolution of `train_loss`, `val_loss`, `ROC-AUC`, `PR-AUC`, `F1`, and `Brier` |
| `cv_training_summary_<ts>.csv` | `train_models.py` | Consolidated CV summary, calibrated thresholds $\tau^*$, OOF metrics, and `.joblib` paths |
| `<model>_test_metrics_<ts>.csv` | `evaluate_test.py` | Blind test metrics for `optimal_oof` ($\tau^*$) and `default_0.50`, confusion matrix, and fairness gaps |
| `test_evaluation_summary_<ts>.csv` | `evaluate_test.py` | Unified comparison table of all three models on the blind test set |
| `fairness_audit_test_<ts>.csv` | `evaluate_test.py` | Detailed breakdown of $\text{SPD\_Gap}$, $\text{DI}$, $\text{TPR\_Gap}$, $\text{FPR\_Gap}$, and Equalized Odds by group |
| `statistical_tests_<ts>.csv` | `evaluate_test.py` | Paired Student's $t$-test and Wilcoxon test results across the $5$ folds for `ROC-AUC` and `PR-AUC` |
| `feature_interpretability_<ts>.csv` | `evaluate_test.py` | Standardized $\beta$ coefficients, Odds Ratios ($e^{\beta}$), $95\%$ CIs, Wald $p$-values, and Gini importances |
| `ablation_sensitivity_<ts>.csv` | `evaluate_test.py` | CV performance drop under feature ablation and mean probability shift under $\pm 1\text{ SD}$ perturbations |