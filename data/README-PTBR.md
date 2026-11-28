# Camada de Dados — JurisPrev

**[EN-US](README.md) | PT-BR**

> **Resumo.** Este documento descreve a arquitetura, a origem e o fluxo de preparação inicial dos dados do projeto **JurisPrev**, abrangendo desde a extração da base bruta (`data/raw/`) até a geração das partições processadas sem estado (`data/processed/`) pelo script `process_data.py`. Para evitar qualquer vazamento de dados (*data leakage*) durante a validação cruzada e o ajuste de hiperparâmetros, esta camada aplica exclusivamente transformações determinísticas (*stateless*) e realiza a separação estratificada entre o conjunto de desenvolvimento/validação cruzada (`pre_train_val.csv`, `90%`) e o conjunto cego de teste (`pre_test.csv`, `10%`), deixando etapas dependentes de estatísticas (imputação, padronização, codificação *one-hot* e engenharia de atributos) para a fase subsequente de refinamento/modelagem.

# Sumário

* [1. Visão Geral e Estrutura de Diretórios](#1-visão-geral-e-estrutura-de-diretórios)
  * [1.1. Escopo desta Documentação](#11-escopo-desta-documentação)
  * [1.2. Organização das Pastas](#12-organização-das-pastas)
* [2. Dados Brutos (`data/raw/`)](#2-dados-brutos-dataraw)
  * [2.1. Fonte e Descrição da Coorte](#21-fonte-e-descrição-da-coorte)
  * [2.2. Extração Automatizada](#22-extração-automatizada)
* [3. Pré-processamento Sem Estado (`process_data.py`)](#3-pré-processamento-sem-estado-process_datapy)
  * [3.1. Definição do Alvo e Prevenção de Vazamento de Dados](#31-definição-do-alvo-e-prevenção-de-vazamento-de-dados)
  * [3.2. Dicionário de Atributos Selecionados](#32-dicionário-de-atributos-selecionados)
  * [3.3. Padronizações Determinísticas](#33-padronizações-determinísticas)
  * [3.4. Divisão Estratificada (`90%` Treino/CV vs. `10%` Teste)](#34-divisão-estratificada-90-treinocv-vs-10-teste)
* [4. Execução e Próximos Passos](#4-execução-e-próximos-passos)

----------

# 1. Visão Geral e Estrutura de Diretórios

## 1.1. Escopo desta Documentação

O pipeline de dados do **JurisPrev** foi projetado de forma para garantir reprodutibilidade e rigor metodológico. Esta documentação cobre especificamente as duas primeiras camadas do ciclo de vida dos dados:

1. **Camada Bruta (`data/raw/`):** Armazena o arquivo original exatamente como disponibilizado na fonte externa, sem alterações.
2. **Camada Processada (`data/processed/`):** Gerada pelo script `process_data.py`, contém apenas variáveis disponíveis até o final do 1º ano do curso de Direito, com unidades corrigidas e partições estratificadas prontas para análise exploratória e validação cruzada.

## 1.2. Organização das Pastas

```text
data/
├── README.md
├── raw/
│   └── bar_pass_prediction.csv    # Base bruta original (22.407 registros x 39 colunas)
└── processed/
    ├── pre_train_val.csv          # Partição de treino/validação cruzada (90% = 20.166 registros x 11 colunas)
    └── pre_test.csv               # Partição de teste cego final (10% = 2.241 registros x 11 colunas)
```

# 2. Dados Brutos (`data/raw/`)

## 2.1. Fonte e Descrição da Coorte

* **Origem:** *Law School Admission Council* (LSAC) — *National Longitudinal Bar Passage Study* (Wightman, 1998), disponibilizada publicamente no Kaggle sob o identificador `danofer/law-school-admissions-bar-passage`.
* **Composição:** Retrata uma coorte longitudinal de estudantes ingressantes em 163 faculdades de Direito dos Estados Unidos em 1991, acompanhados desde a admissão até a realização do exame da ordem (*Bar Exam*).
* **Dimensões Brutas:** **22.407 registros** e **39 colunas**, contendo informações pré-ingresso (notas de admissão e graduação anterior), desempenho acadêmico ao longo dos três anos do curso, variáveis demográficas/socioeconômicas e desfechos do exame da ordem.

| Variável | Categoria | Descrição |
| :--- | :--- | :--- |
| `decile1b` | 1º Ano (Derivada) | Decil de desempenho acadêmico no 1º ano do curso de Direito (versão ajustada por instituição, de `1` a `10`). |
| `decile3` | Pós-1º Ano | Decil de desempenho acadêmico acumulado ao final do 3º ano do curso de Direito (de `1` a `10`). |
| `ID` | Identificador | Identificador numérico único e anonimizado de cada estudante na coorte. |
| `decile1` | 1º Ano (Derivada) | Decil de desempenho acadêmico no 1º ano do curso de Direito (de `1` a `10`). |
| `sex` | Demográfica (Redundante) | Sexo biológico codificado numericamente (`1` = feminino, `2` = masculino). |
| `race` | Demográfica (Redundante) | Código numérico detalhado de raça/etnia (valores de `1` a `8`). |
| `cluster` | Institucional | Código nominal de agrupamento das faculdades de Direito por perfil institucional (`1` a `6`). |
| `lsat` | Pré-ingresso | Pontuação obtida no *Law School Admission Test* (exame padronizado de admissão, escala de `10` a `48`). |
| `ugpa` | Pré-ingresso | Média de notas da graduação anterior ao ingresso no Direito (*Undergraduate GPA*, escala de `0.0` a `4.0`). |
| `zfygpa` | 1º Ano | Média padronizada ($z$-score institucional) das notas ao final do 1º ano de Direito (*First-Year GPA*). |
| `DOB_yr` | Demográfica (Redundante) | Dois últimos dígitos do ano de nascimento no século XX (ex.: `65` = `1965`). |
| `grad` | Pós-1º Ano | Indicador categórico de conclusão da graduação em Direito (`Y` = graduado, `N` = não graduado). |
| `zgpa` | Pós-1º Ano | Média acumulada padronizada ($z$-score institucional) das notas ao final do 3º ano do curso de Direito. |
| `bar1` | Pós-1º Ano (Desfecho) | Resultado da primeira tentativa no exame da ordem (`P` = aprovado, `F` = reprovado). |
| `bar1_yr` | Pós-1º Ano (Desfecho) | Dois últimos dígitos do ano em que o estudante realizou a primeira tentativa no exame da ordem. |
| `bar2` | Pós-1º Ano (Desfecho) | Resultado consolidado após a segunda tentativa no exame da ordem (`P` = aprovado, `F` = reprovado). |
| `bar2_yr` | Pós-1º Ano (Desfecho) | Dois últimos dígitos do ano em que o estudante realizou a segunda tentativa no exame da ordem. |
| `fulltime` | Acadêmica | Regime de matrícula no curso de Direito (`1` = tempo integral, `2` = meio período). |
| `fam_inc` | Socioeconômica | Faixa de renda familiar em quintis (`1` = menor faixa de renda até `5` = maior faixa). |
| `age` | Demográfica | Idade codificada como deslocamento relativo ao ano de 1900 para a coorte de 1991 (valores negativos em que $91 + \text{age}$ equivale à idade em anos). |
| `gender` | Demográfica | Gênero do estudante em formato textual (`male` = masculino, `female` = feminino). |
| `parttime` | Acadêmica (Redundante) | Indicador binário de matrícula em meio período (`0` = tempo integral, `1` = meio período). |
| `male` | Demográfica (Redundante) | Indicador binário (*dummy*) para sexo masculino (`0` = feminino, `1` = masculino). |
| `race1` | Demográfica | Raça/etnia agrupada em cinco categorias textuais (`white`, `black`, `hisp`, `asian`, `other`). |
| `race2` | Demográfica (Redundante) | Raça/etnia agrupada em três categorias (`a` = asiático, `b` = negro, `w` = branco). |
| `Dropout` | Pós-1º Ano | Indicador categórico de evasão do curso de Direito antes da conclusão (`YES` = evadiu, `NO` = não evadiu). |
| `other` | Demográfica (Redundante) | Indicador binário (*dummy*) para raça/etnia classificada como `other` (`1` = sim, `0` = não). |
| `asian` | Demográfica (Redundante) | Indicador binário (*dummy*) para raça/etnia asiática (`1` = sim, `0` = não). |
| `black` | Demográfica (Redundante) | Indicador binário (*dummy*) para raça/etnia negra (`1` = sim, `0` = não). |
| `hisp` | Demográfica (Redundante) | Indicador binário (*dummy*) para raça/etnia hispânica (`1` = sim, `0` = não). |
| `pass_bar` | Pós-1º Ano (Alvo Bruto) | Indicador binário original de aprovação final no exame da ordem (`1` = aprovado, `0` = reprovado). |
| `bar` | Pós-1º Ano (Desfecho) | Descrição textual detalhada do histórico de aprovação no exame da ordem (aprovado na 1ª tentativa, na 2ª, reprovado ou não realizou o exame). |
| `bar_passed` | Pós-1º Ano (Desfecho) | Indicador booleano (`True` / `False`) de aprovação final no exame da ordem. |
| `tier` | Institucional | Nível ordinal de prestígio/seletividade da faculdade de Direito (`1` a `6`). |
| `index6040` | Pré-ingresso (Derivada) | Índice composto de admissão calculado pela ponderação de $60\%$ da nota `lsat` e $40\%$ da nota `ugpa`. |
| `indxgrp` | Pré-ingresso (Derivada) | Faixa categórica agrupada do índice de admissão `index6040` (de `a under 400` até `g 700+`). |
| `indxgrp2` | Pré-ingresso (Derivada) | Subdivisão categórica alternativa das faixas do índice de admissão `index6040`. |
| `dnn_bar_pass_prediction` | Externa (*Benchmark*) | Probabilidade de aprovação prevista por um modelo de rede neural profunda (*Deep Neural Network*) incluído como referência na base do Kaggle. |
| `gpa` | Pré-ingresso (Redundante) | Média de notas na graduação anterior ao Direito (cópia numérica de `ugpa`). |

# 3. Pré-processamento Sem Estado (`process_data.py`)

Todas as operações executadas em `process_data.py` são **sem estado (*stateless*)**, ou seja, transformam cada registro individualmente sem calcular médias, medianas ou desvios padrão sobre o conjunto de dados. Isso garante que nenhuma informação estatística vaze entre partições.

## 3.1. Definição do Alvo e Prevenção de Vazamento de Dados

1. **Remoção de registros sem rótulo e inversão do alvo:** Registros sem informação em `pass_bar` são descartados (`dropna(subset=["pass_bar"])`, mantendo os **22.407 registros** válidos). Em seguida, a variável-alvo é invertida para alinhar o problema ao objetivo de alerta precoce:
   $$\text{target\_risk} = 1 - \text{pass\_bar}$$
   onde **`1`** representa **risco de reprovação** (estudante reprovado no exame da ordem) e **`0`** representa **aprovação**.
2. **Filtro temporal (prevenção de *data leakage*):** Como o sistema deve operar ao **final do 1º ano de Direito**, foram descartadas **28 colunas** da base bruta:
   * *Variáveis posteriores ao 1º ano (vazamento direto):* `bar`, `bar1`, `bar2`, `bar_passed`, nota acumulada do 3º ano (`zgpa`), `decile3`, `grad`, `Dropout` e `dnn_bar_pass_prediction`.
   * *Identificadores e colunas redundantes/derivadas:* `ID`, `gpa`, `sex`, `male`, `parttime`, `race`, `race2`, `DOB_yr`, indicadores binários raciais, `index6040` e `decile1`.

## 3.2. Dicionário de Atributos Selecionados

Após a filtragem, restam **11 colunas** (`8` atributos preditivos, `2` atributos sensíveis reservados para auditoria de *fairness* e `1` variável-alvo):

| Atributo | Papel | Tipo | Descrição |
| :--- | :--- | :--- | :--- |
| `lsat` | Entrada | Numérico contínuo | Pontuação no *Law School Admission Test* (exame de admissão). |
| `ugpa` | Entrada | Numérico contínuo | Média de notas da graduação anterior ao Direito (escala de `0.0` a `4.0`). |
| `zfygpa` | Entrada | Numérico contínuo | Média padronizada (*z-score* institucional) ao final do 1º ano de Direito. |
| `tier` | Entrada | Categórico ordinal | Nível de prestígio da instituição de ensino (`1` a `6`). |
| `fulltime` | Entrada | Categórico binário | Regime de estudo (`1` = tempo integral; `0` = meio período). |
| `fam_inc` | Entrada / Auditoria | Categórico ordinal | Faixa de renda familiar (`1` = menor quintil até `5` = maior quintil). |
| `age` | Entrada / Auditoria | Numérico discreto | Idade do estudante, em anos, no ingresso na faculdade de Direito. |
| `race1` | Sensível (Auditoria) | Categórico nominal | Raça/etnia (`white`, `black`, `hisp`, `asian`, `other`). Excluída da entrada $X$ dos modelos. |
| `gender` | Sensível (Auditoria) | Categórico binário | Gênero (`male`, `female`). Excluído da entrada $X$ dos modelos. |
| `target_risk` | **Alvo** | Categórico binário | Risco de reprovação no exame da ordem (`1` = reprovado / em risco; `0` = aprovado). |

## 3.3. Padronizações Determinísticas

Antes de dividir os dados, `process_data.py` aplica três correções de codificação:

* **Correção da idade (`age`):** Na base bruta, valores negativos representavam o deslocamento do ano de nascimento em relação a 1900 para a coorte de 1991 (por exemplo, `-61` correspondia a nascidos em 1961, com `30` anos em 1991). Valores negativos são convertidos pela regra determinística:
  $$\text{age}_{\text{corrigida}} = \begin{cases} 91 + \text{age}, & \text{se } \text{age} < 0 \\ \text{age}, & \text{caso contrário} \end{cases}$$
* **Mapeamento binário de regime (`fulltime`):** A codificação original `{1, 2}` é mapeada para `{1, 0}`, em que `1` indica tempo integral e `0` indica meio período.
* **Normalização textual (`gender` e `race1`):** Remoção de espaços excedentes e conversão para letras minúsculas (`strip().lower()`).

*(Observação: Valores ausentes (`NaN`), assim como as escalas originais e categorias nominais, são preservados propositalmente em `data/processed/` para que a imputação e o escalonamento sejam ajustados exclusivamente dentro de cada fold de treino durante a validação cruzada.)*

## 3.4. Divisão Estratificada (`90%` Treino/CV vs. `10%` Teste)

Os **22.407 registros** limpos são particionados com amostragem estratificada pela variável-alvo (`stratify=df_clean["target_risk"]`) e semente fixa (`SEED = 42`), preservando exatamente a proporção original das classes em ambos os conjuntos:

| Arquivo | Proporção | Registros | Finalidade |
| :--- | :---: | :---: | :--- |
| `data/processed/pre_train_val.csv` | `90.0%` | 20.166 | Análise exploratória, validação cruzada estratificada (*k-fold*), seleção de variáveis, ajuste de hiperparâmetros e calibração de limiar. |
| `data/processed/pre_test.csv` | `10.0%` | 2.241 | Avaliação final única e cega do modelo vencedor, mantendo-se intocado durante todo o desenvolvimento. |