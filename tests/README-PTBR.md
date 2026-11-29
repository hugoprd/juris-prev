# juris-prev — Análise Exploratória e Benchmark de Modelos

**[EN-US](README.md) | PT-BR**

> **Resumo.** Este documento reúne os diagnósticos da Análise Exploratória de Dados (EDA) e os experimentos comparativos do Benchmark de Modelos do projeto JurisPrev, conduzidos segundo a metodologia **CRISP-DM** com semente aleatória fixa (`seed = 42`). A primeira frente investiga a distribuição dos atributos acadêmicos e socioeconômicos ($N = 22.407$), o desbalanceamento da variável alvo (`target_risk`, com $\approx 5,2\%$ de risco de reprovação no *Bar Exam*), valores ausentes, *outliers*, correlações, testes de hipótese e vieses históricos associados a raça (`race1`) e gênero (`gender`). A segunda frente avalia, sob validação cruzada estratificada de $5$ *folds*, o desempenho preditivo e a equidade (*fairness*) de três famílias de algoritmos, *Dummy Baseline*, Regressão Logística regularizada e *Random Forest*, comparando cenários com e sem variáveis sensíveis na entrada para fundamentar a arquitetura final do sistema.

# Sumário
- [1. Introdução](#1-introdução)
- [2. Análise Exploratória de Dados (EDA)](#2-análise-exploratória-de-dados-eda)
- [3. Benchmark de Modelos](#3-benchmark-de-modelos)

## 1. Introdução

Antes de consolidar o pipeline final de treinamento e avaliação cega, o JurisPrev estabelece uma etapa integrada de diagnóstico dos dados e experimentação comparativa. Compreender profundamente as propriedades estatísticas dos registros longitudinais de estudantes de Direito é necessário para orientar o pré-processamento, prevenir que haja vazamentos de dados e definir métricas adequadas a um cenário de classes fortemente desbalanceadas.

Os achados da análise exploratória alimentam diretamente o desenho experimental do *benchmark* de modelos. Ao identificar empiricamente que variáveis acadêmicas e socioeconômicas carregam correlações estruturais com atributos demográficos protegidos, o estudo submete diferentes classificadores a testes controlados sob validação cruzada estratificada (`seed = 42`), verificando o equilíbrio entre poder discriminatório, generalização e justiça algorítmica.

## 2. Análise Exploratória de Dados (EDA)

A etapa de Entendimento dos Dados (*Data Understanding*) mapeia a estrutura, a escala e a qualidade dos atributos numéricos e categóricos do conjunto original (`lsat`, `ugpa`, `zfygpa`, `zgpa`, `tier`, `fam_inc`, `age`, `fulltime` e `decile1b`) em relação à variável alvo binária (`target_risk`).

* **Desbalanceamento e Distribuições:** Evidencia que apenas cerca de $5,2\%$ dos estudantes pertencem à classe positiva de risco de reprovação no exame da Ordem (*Bar Exam*), justificando o uso de métricas sensíveis à classe minoritária (como $\text{PR-AUC}$ e $F_1$-Score) e a futura calibração de limiares de decisão.
* **Qualidade e Correlações:** Diagnostica padrões de dados ausentes, distingue *outliers* legítimos de inconsistências de registro e analisa matrizes de correlação entre preditores para evitar multicolinearidade severa em modelos lineares.
* **Testes de Hipótese e Auditoria de Vieses:** Executa testes estatísticos formais e demonstra que indicadores como notas padronizadas de admissão (`LSAT`), médias curriculares (`UGPA` e `ZFYGPA`), nível institucional (`tier`) e renda familiar apresentam associação significativa com `race1` e `gender` (atuando como variáveis *proxy*), motivando sua segregação para auditorias externas de equidade.

## 3. Benchmark de Modelos

A etapa de experimentação comparativa avalia três abordagens de classificação sob as mesmas $5$ partições estratificadas de validação cruzada (`seed = 42`) e com pré-processamento isolado por *fold*:

1. **`DummyClassifier` (*Baseline*):** Modelo de referência baseado na prevalência empírica da classe positiva ($\text{ROC-AUC} = 0,5000$).
2. **`LogisticRegression`:** Modelo linear regularizado ($L_1$/$L_2$), oferecendo alta interpretabilidade via coeficientes padronizados e razões de chances (*odds ratios*).
3. **`RandomForestClassifier`:** Comitê não linear de árvores de decisão com restrições estruturais de profundidade e tamanho mínimo de folha para conter o sobreajuste (*overfitting*).

Além da comparação entre algoritmos via $\text{ROC-AUC}$, $\text{PR-AUC}$ e lacuna treino-validação, o *benchmark* contrasta o comportamento dos modelos com e sem a inclusão de `race1` e `gender` na matriz de entrada. Os resultados comprovam que a inclusão direta de atributos sensíveis traz ganhos preditivos marginais desprezíveis enquanto agrava as disparidades de paridade demográfica ($\text{SPD\_Gap}$) e igualdade de oportunidades ($\text{TPR\_Gap}$), consolidando a decisão de treinar os modelos finais exclusivamente com variáveis acadêmicas e socioeconômicas.