# juris-prev — Exploratory Data Analysis and Model Benchmark

**EN-US | [PT-BR](README-PTBR.md)**

> **Abstract.** This document brings together the diagnostics from the Exploratory Data Analysis (EDA) and the comparative experiments from the Model Benchmark of the JurisPrev project, conducted according to the **CRISP-DM** methodology with a fixed random seed (`seed = 42`). The first front investigates the distribution of academic and socioeconomic attributes ($N = 22,407$), the class imbalance of the target variable (`target_risk`, with $\approx 5.2\%$ risk of failing the *Bar Exam*), missing values, *outliers*, correlations, hypothesis tests, and historical biases associated with race (`race1`) and gender (`gender`). The second front evaluates, under stratified $5$-fold cross-validation, the predictive performance and fairness of three algorithm families—*Dummy Baseline*, regularized Logistic Regression, and *Random Forest*—comparing scenarios with and without sensitive variables in the input to support the final system architecture.

# Table of Contents
- [1. Introduction](#1-introduction)
- [2. Exploratory Data Analysis (EDA)](#2-exploratory-data-analysis-eda)
- [3. Model Benchmark](#3-model-benchmark)

## 1. Introduction

Before consolidating the final training and blind evaluation pipeline, JurisPrev establishes an integrated stage of data diagnostics and comparative experimentation. Deeply understanding the statistical properties of longitudinal Law School student records is necessary to guide preprocessing, prevent data leakage, and define metrics suited to a strongly imbalanced class scenario.

The findings from the exploratory analysis directly inform the experimental design of the model *benchmark*. By empirically identifying that academic and socioeconomic variables carry structural correlations with protected demographic attributes, the study subjects different classifiers to controlled tests under stratified cross-validation (`seed = 42`), verifying the balance between discriminatory power, generalization, and algorithmic fairness.

## 2. Exploratory Data Analysis (EDA)

The Data Understanding stage maps the structure, scale, and quality of numerical and categorical attributes in the original dataset (`lsat`, `ugpa`, `zfygpa`, `zgpa`, `tier`, `fam_inc`, `age`, `fulltime`, and `decile1b`) in relation to the binary target variable (`target_risk`).

* **Imbalance and Distributions:** Shows that only about $5.2\%$ of students belong to the positive class of Bar Exam failure risk, justifying the use of minority-class-sensitive metrics (such as $\text{PR-AUC}$ and $F_1$-Score) and future decision threshold calibration.
* **Quality and Correlations:** Diagnoses missing data patterns, distinguishes legitimate *outliers* from recording inconsistencies, and analyzes correlation matrices among predictors to avoid severe multicollinearity in linear models.
* **Hypothesis Tests and Bias Audit:** Runs formal statistical tests and demonstrates that indicators such as standardized admission scores (`LSAT`), grade point averages (`UGPA` and `ZFYGPA`), institutional tier (`tier`), and family income show significant association with `race1` and `gender` (acting as *proxy* variables), motivating their segregation for external fairness audits.

## 3. Model Benchmark

The comparative experimentation stage evaluates three classification approaches under the exact same $5$ stratified cross-validation partitions (`seed = 42`) and with fold-isolated preprocessing:

1. **`DummyClassifier` (*Baseline*):** Reference model based on the empirical prevalence of the positive class ($\text{ROC-AUC} = 0.5000$).
2. **`LogisticRegression`:** Regularized linear model ($L_1$/$L_2$), offering high interpretability via standardized coefficients and *odds ratios*.
3. **`RandomForestClassifier`:** Non-linear ensemble of decision trees with structural constraints on depth and minimum leaf size to curb *overfitting*.

In addition to comparing algorithms via $\text{ROC-AUC}$, $\text{PR-AUC}$, and the train-validation gap, the *benchmark* contrasts model behavior with and without the inclusion of `race1` and `gender` in the input matrix. The results confirm that directly including sensitive attributes yields negligible marginal predictive gains while worsening demographic parity ($\text{SPD\_Gap}$) and equal opportunity ($\text{TPR\_Gap}$) disparities, consolidating the decision to train the final models exclusively on academic and socioeconomic variables.