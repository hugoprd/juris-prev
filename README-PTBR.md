# juris-prev

**[EN-US](README.md) | PT-BR**

> **Resumo.** O JurisPrev é um projeto de aprendizado de máquina cujo objetivo é prever, a partir do desempenho acadêmico no primeiro ano e de indicadores socioeconômicos, se estudantes de Direito apresentam risco de reprovação no exame da Ordem (*Bar Exam*), apoiando a alocação preventiva de assistência pedagógica. Todo o experimento foi estruturado com semente aleatória fixa (`seed = 42`) e isolamento de etapas para garantir reprodutibilidade integral entre diferentes pesquisadores e usuários. Ao longo da investigação, demonstrou-se a necessidade de excluir variáveis sensíveis (`race1` e `gender`) da entrada dos modelos, uma vez que atributos acadêmicos como notas (`LSAT` e `GPA`) já carregam intrinsecamente correlações estruturais com esses fatores. Por fim, para tornar a exploração dos resultados mais acessível e lúdica, o projeto inclui um módulo interativo de criação de personagem, no qual o perfil simulado de um estudante é avaliado pelo modelo para estimar sua probabilidade de risco.

# Sumário
- [1. Introdução](#1-introdução)

## 1. Introdução

Identificar precocemente alunos com maior vulnerabilidade acadêmica permite que instituições de ensino direcionem tutorias, programas de nivelamento e acompanhamento psicopedagógico antes que as dificuldades se consolidem.

Para que os resultados obtidos sejam confiáveis, auditáveis e replicáveis por qualquer pesquisador ou avaliador, todo o fluxo de trabalho foi construído seguindo a metodologia **CRISP-DM**. Desde o particionamento estratificado entre desenvolvimento ($90\%$) e teste cego ($10\%$) até o pré-processamento isolado por *fold*, o ajuste de hiperparâmetros e a calibração de limiares de decisão, cada etapa opera sob controle determinístico (`seed = 42`), eliminando vazamentos de dados e garantindo que a execução dos scripts produza exatamente os mesmos artefatos e métricas.

Além do desempenho preditivo, o projeto incorpora uma investigação crítica sobre justiça algorítmica (*fairness*). Os experimentos evidenciaram que, mesmo quando atributos demográficos protegidos como raça e gênero são removidos das variáveis de entrada, os modelos ainda refletem disparidades entre subgrupos devido à presença de variáveis *proxy*, como notas padronizadas de admissão (`LSAT`), médias curriculares (`UGPA` e `ZFYGPA`), nível institucional (`tier`) e faixa de renda familiar. Por essa razão, o JurisPrev adota uma arquitetura que treina os classificadores estritamente com atributos acadêmicos e socioeconômicos, mantendo as variáveis sensíveis segregadas para auditorias externas de equidade pós-predição.

Por fim, buscando aproximar a modelagem estatística do usuário final de maneira didática e interativa, o repositório disponibiliza um criador de personagem. Por meio dessa interface, é possível configurar as características acadêmicas e contextuais de um estudante fictício, submetê-las ao modelo treinado e visualizar imediatamente a probabilidade estimada de risco de reprovação e a recomendação de suporte preventivo.