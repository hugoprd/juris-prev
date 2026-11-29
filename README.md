# juris-prev

**EN-US | [PT-BR](README-PTBR.md)**

> **Abstract.** JurisPrev is a machine learning project designed to predict, based on first-year academic performance and socioeconomic indicators, whether Law School students are at risk of failing the Bar Exam, supporting the preventive allocation of academic assistance. The entire experiment was structured with a fixed random seed (`seed = 42`) and isolated stages to ensure full reproducibility across different researchers and users. Throughout the investigation, the necessity of excluding sensitive variables (`race1` and `gender`) from model inputs was demonstrated, since academic attributes such as grades (`LSAT` and `GPA`) already inherently carry structural correlations with these factors. Finally, to make exploring the results more accessible and engaging, the project includes an interactive character creator module, in which a student's simulated profile is evaluated by the model to estimate their probability of risk.

# Table of Contents
- [1. Introduction](#1-introduction)

## 1. Introduction

Identifying students with higher academic vulnerability early on allows educational institutions to direct tutoring, remedial programs, and psychopedagogical support before difficulties solidify.

To ensure that the obtained results are reliable, auditable, and replicable by any researcher or evaluator, the entire workflow was built following the **CRISP-DM** methodology. From stratified partitioning between development ($90\%$) and blind test ($10\%$) to fold-isolated preprocessing, hyperparameter tuning, and decision threshold calibration, every step operates under deterministic control (`seed = 42`), eliminating data leakage and guaranteeing that running the scripts produces the exact same artifacts and metrics.

Beyond predictive performance, the project incorporates a critical investigation into algorithmic fairness. Experiments showed that even when protected demographic attributes such as race and gender are removed from the input variables, models still reflect disparities across subgroups due to the presence of proxy variables, such as standardized admission scores (`LSAT`), grade point averages (`UGPA` and `ZFYGPA`), institutional tier (`tier`), and family income bracket. For this reason, JurisPrev adopts an architecture that trains classifiers strictly on academic and socioeconomic attributes, keeping sensitive variables segregated for external post-prediction fairness audits.

Finally, seeking to bring statistical modeling closer to the end user in a didactic and interactive way, the repository provides a character creator. Through this interface, it is possible to configure the academic and contextual characteristics of a fictional student, submit them to the trained model, and immediately view the estimated probability of failure risk along with a preventive support recommendation.