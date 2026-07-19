---
title: "Predição de Acidentes Fatais em Rodovias Federais — Execução do Estudo com Aprendizado de Máquina (PRF 2024)"
subtitle: "ACH2177 — Introdução à Ciência de Dados · Terceiro Exercício Prático (EP3)"
author:
  - Guilherme Vieira Fortes — 13874924
  - Thales Souza Nogueira da Silva — 13720262
  - Danilo Araujo de Oliveira Romeira — 13725823
date: "Julho de 2026"
lang: pt-BR
---

# 1. Introdução

**Questão de pesquisa inicial.** Quais características de um acidente de trânsito em rodovia federal — condições da via, período do dia, causa registrada e localização geográfica — estão associadas a maior gravidade, e é possível predizer automaticamente essa gravidade? A pergunta é relevante porque acidentes em rodovias federais brasileiras matam milhares de pessoas por ano, e identificar os fatores que separam um acidente fatal de um não fatal permite priorizar fiscalização, sinalização e intervenções de engenharia nos trechos e nas condições de maior risco.

**Questão refinada (EP2).** A exploração do EP2 mostrou que a variável alvo original de três níveis (*sem vítimas*, *com vítimas feridas*, *com vítimas fatais*) é fortemente desbalanceada e que o interesse aplicado se concentra no desfecho mais grave. A questão foi então refinada para o problema **binário fatal × não fatal**: *é possível prever, a partir das condições do acidente, se ele resultará em vítima fatal, e quais fatores mais contribuem para essa previsão?*

**Base de dados e "spoiler" dos resultados.** Utilizamos o Boletim de Acidente de Trânsito de 2024 agrupado por ocorrência, da Polícia Rodoviária Federal (PRF): 73.156 ocorrências e 30 variáveis, das quais apenas 7,14% são fatais. Executamos o planejamento do EP2: três modelos supervisionados (Regressão Logística, Árvore de Decisão e Random Forest) treinados sobre 72.654 registros com divisão 70/15/15 estratificada e busca de hiperparâmetros na validação. O Random Forest foi o campeão, atingindo no conjunto de teste F1 de 0,391 para a classe fatal, acurácia balanceada de 0,684 e AUC-ROC de 0,830 — bem acima do acaso, mas com precisão limitada para a classe rara. Tipo de acidente (colisão frontal, atropelamento de pedestre), localização geográfica e horário emergem como os fatores mais informativos.

# 2. Materiais e Métodos

## 2.1 Materiais: base de dados e modelos

**Base.** O arquivo `datatran2024.csv` (dados abertos da PRF) contém 73.156 ocorrências e 30 variáveis: nominais (`uf`, `causa_acidente`, `tipo_acidente`, `condicao_metereologica`, ...), ordinais (`fase_dia`) e de razão (`km`, `pessoas`, `veiculos`, `latitude`, `longitude`). Conforme o planejamento, a subamostra exploratória do EP2 (500 registros, `sample(n=500, random_state=42)`) foi **removida** antes da modelagem, para que dados já inspecionados não contaminassem o experimento. Após a curadoria (mesmas rotinas do EP2), restaram **72.654 registros**, sendo 5.186 fatais (7,14%).

**Preditores.** Seguindo a Seção 5.2 do EP2, os fatores e variáveis são: condição da via (`tipo_pista`, `uso_solo`, `condicao_metereologica`, binárias de `tracado_via`); temporais (`fase_dia`, `dia_semana`, `minutos_dia`, `mes`); causais/tipológicos (`causa_acidente`, `tipo_acidente`); geográficos (`uf`, `br`, `km`, `latitude`, `longitude`); e magnitude (`pessoas`, `veiculos`) — 28 colunas brutas. As colunas derivadas do desfecho (`mortos`, `feridos`, `feridos_leves`, `feridos_graves`, `ilesos`, `ignorados`) foram **excluídas por vazamento de informação**: elas só são conhecidas após o acidente e determinam o alvo.

**Modelos eleitos.** Três modelos, em linha com os tipos e níveis das variáveis (preditores majoritariamente nominais com poucos contínuos) e com a questão de pesquisa (classificação binária com necessidade de interpretar fatores):

| Modelo | Justificativa |
|---|---|
| Regressão Logística | *baseline* linear interpretável; coeficientes indicam direção e magnitude da associação de cada fator com a fatalidade. |
| Árvore de Decisão | captura interações e não linearidades; regras legíveis; lida naturalmente com variáveis mistas. |
| Random Forest | agregação de árvores que reduz variância; costuma dominar em dados tabulares heterogêneos; fornece importância de variáveis. |

O Gradient Boosting, listado no EP2 como opcional ("se tempo permitir"), não foi incluído nesta execução.

## 2.2 Métodos: fluxo de dados e experimento

**Passo a passo.** (1) Carga da base completa; (2) remoção da subamostra exploratória (500 registros); (3) curadoria: remoção do único registro com alvo nulo, conversão de `km` de texto com vírgula para numérico, conversão de `horario` para minutos contínuos (`minutos_dia`), decomposição de `tracado_via` em indicadoras binárias e validação de coordenadas (1 registro inválido removido); (4) construção do alvo binário `fatal` = (`classificacao_acidente` == "Com Vítimas Fatais"); (5) divisão **70/15/15 estratificada** pelo alvo; (6) busca de hiperparâmetros com treino no conjunto de treino e seleção pela validação; (7) avaliação do campeão **uma única vez** no teste.

| Conjunto | Registros | Fatais | % fatal |
|---|---:|---:|---:|
| Treino (70%) | 50.857 | 3.630 | 7,14 |
| Validação (15%) | 10.898 | 778 | 7,14 |
| Teste (15%) | 10.899 | 778 | 7,14 |

**Transformações.** Aplicadas via `Pipeline`/`ColumnTransformer` do scikit-learn, ajustadas **somente no treino**: numéricas — imputação pela mediana e padronização z-score; categóricas de baixa cardinalidade (`fase_dia`, `tipo_pista`, `uso_solo`, `condicao_metereologica`, `dia_semana`, `uf`) — One-Hot Encoding; alta cardinalidade (`causa_acidente`, `tipo_acidente`, `br`) — agrupamento das 15 categorias mais frequentes (aprendidas no treino) com o restante em "OUTRAS", seguido de One-Hot; binárias de traçado — repassadas. O desbalanceamento foi tratado com `class_weight="balanced"` em todos os modelos, que repondera a classe fatal na função de custo sem gerar dados sintéticos.

**Hiperparâmetros.** Busca em grade avaliada na validação, com seleção pelo **F1 da classe fatal** (métrica alinhada à questão: acertar a classe rara sem inflar falsos positivos):

| Modelo | Grade | Configs |
|---|---|---:|
| Regressão Logística | C ∈ {0,01; 0,1; 1; 10}, `max_iter`=2000 | 4 |
| Árvore de Decisão | `max_depth` ∈ {4, 6, 8, 12, ∅} × `min_samples_leaf` ∈ {5, 20} | 10 |
| Random Forest | 300 árvores; `max_depth` ∈ {12, 20, ∅} × `min_samples_leaf` ∈ {1, 5} | 6 |

**Reprodutibilidade.** Semente fixa **42** em todas as etapas aleatórias (subamostra, divisão estratificada e modelos). Bibliotecas: `pandas` 2.3.3 (manipulação), `numpy` 2.2.6 (numérico), `scikit-learn` 1.7.2 (pré-processamento, modelos e métricas), `matplotlib` 3.10.9 (figuras), Python 3.10.12. O código completo (pacote `cdep3` e *scripts* de execução) está disponível em <https://github.com/danromeira4/cd-ep3>; `python scripts/rodar_experimentos.py` reproduz todos os números e figuras deste relatório.

**Avaliação.** Métricas na validação (desenvolvimento) e no teste (uma única vez, apenas o campeão): **acurácia balanceada** (insensível ao desbalanceamento), **F1 macro e por classe** com foco na fatal, **matriz de confusão**, **AUC-ROC** (discriminação independente de limiar) e **log-loss** (qualidade das probabilidades). Limiar de decisão fixo em 0,5.

# 3. Resultados

**Ambiente de execução.** Contêiner Linux (kernel 6.8, Ubuntu 22.04) com 2 núcleos de vCPU e Python 3.10.12; versões de bibliotecas conforme a Seção 2.2. O treino de cada configuração levou de <1 s (Regressão Logística e Árvore) a ~25–60 s (Random Forest com 300 árvores).

## 3.1 Seleção na validação

A tabela abaixo resume a melhor configuração de cada modelo na validação (seleção por F1 da classe fatal):

| Modelo | Melhor config. | Acur. bal. | F1 fatal | F1 não fatal | AUC-ROC | Log-loss |
|---|---|---:|---:|---:|---:|---:|
| **Random Forest** | profundidade livre, folha ≥ 5 | 0,709 | **0,428** | 0,951 | 0,835 | 0,292 |
| Regressão Logística | C = 10 | 0,755 | 0,324 | 0,873 | 0,833 | 0,509 |
| Árvore de Decisão | prof. 6, folha ≥ 5 | 0,723 | 0,294 | 0,864 | 0,782 | 0,550 |

Os três modelos superam largamente o acaso, e Random Forest e Regressão Logística praticamente empatam em AUC-ROC (0,835 × 0,833). A diferença aparece no ponto de operação: com o limiar 0,5, a floresta equilibra melhor precisão e revocação da classe fatal (F1 0,428 contra 0,324), enquanto a logística reponderada troca muitos falsos positivos por revocação alta — o que eleva sua acurácia balanceada mas derruba o F1 fatal. As curvas ROC e precisão×revocação na validação (Figuras 1 e 2) mostram a floresta dominante em quase toda a faixa de precisão.

![Figura 1 — Curvas ROC na validação.](../outputs/figures/01_roc_validacao.png){ style="width: 78%" }

![Figura 2 — Curvas precisão × revocação na validação.](../outputs/figures/02_precisao_revocacao_validacao.png){ style="width: 78%" }

Na grade do Random Forest, mais profundidade ajudou apenas com regularização por folha mínima: a melhor configuração foi profundidade livre com `min_samples_leaf`=5 (F1 fatal 0,428), enquanto profundidade livre com folhas de 1 exemplo despencou para 0,135 — superajuste clássico. Na Árvore de Decisão, o F1 fatal cai monotonicamente a partir de profundidade 6; na Regressão Logística, C teve efeito marginal (F1 fatal entre 0,323 e 0,324).

## 3.2 Avaliação final no teste

O campeão (Random Forest, profundidade livre, folha ≥ 5) foi então avaliado uma única vez no conjunto de teste:

| Métrica | Validação | Teste |
|---|---:|---:|
| Acurácia balanceada | 0,709 | 0,684 |
| F1 macro | 0,690 | 0,670 |
| F1 — fatal | 0,428 | 0,391 |
| F1 — não fatal | 0,951 | 0,949 |
| AUC-ROC | 0,835 | 0,830 |
| Log-loss | 0,292 | 0,294 |

| | Previsto: não fatal | Previsto: fatal |
|---|---:|---:|
| **Real: não fatal** | 9.532 | 589 |
| **Real: fatal** | 446 | 332 |

Dos 778 acidentes fatais do teste, o modelo recuperou 332 (revocação 42,7%) com precisão de 36,0% (332/921 alertas). A queda moderada da validação para o teste (F1 fatal 0,428 → 0,391) é esperada, pois a validação foi usada para selecionar hiperparâmetros; a AUC-ROC praticamente não se alterou (0,835 → 0,830), indicando que a capacidade de ordenação do modelo generaliza bem.

![Figura 3 — Matriz de confusão no teste (Random Forest).](../outputs/figures/03_matriz_confusao_teste.png){ style="width: 62%" }

## 3.3 Fatores mais importantes

![Figura 4 — Importância de variáveis do Random Forest.](../outputs/figures/04_importancias_rf.png){ style="width: 82%" }

As maiores importâncias do Random Forest (Figura 4) combinam **geografia** (`latitude` 0,074, `longitude` 0,061, `km` 0,058), **tipo de acidente** (colisão frontal 0,063; atropelamento de pedestre 0,056), **horário contínuo** (`minutos_dia` 0,062) e **magnitude** (`veiculos` 0,053, `pessoas` 0,051). Os coeficientes da Regressão Logística (Figura 5) dão a direção dessas associações: atropelamento de pedestre (+2,22) e colisão frontal (+1,57) elevam fortemente a chance de fatalidade, enquanto engavetamento (−1,62) e incêndio (−3,85) a reduzem; entre as condições da via, pista simples e ambiente rural aparecem com sinal positivo, coerente com a exploração do EP2.

![Figura 5 — Coeficientes padronizados da Regressão Logística.](../outputs/figures/05_coeficientes_logreg.png){ style="width: 82%" }

# 4. Discussão

**O que o experimento mostra.** A questão refinada tem resposta afirmativa, porém qualificada. *É* possível prever fatalidade bem acima do acaso (AUC-ROC 0,830: dado um par fatal/não fatal aleatório, o modelo ordena corretamente 83% das vezes), e os fatores dominantes são interpretáveis e consistentes entre modelos distintos — tipo de acidente, localização e horário. Contudo, no ponto de operação padrão o desempenho absoluto na classe fatal é modesto: revocação de 42,7% com precisão de 36,0%. Para uma aplicação real de triagem, o limiar deveria ser calibrado conforme o custo relativo de perder um acidente fatal versus gerar alertas falsos — a curva precisão×revocação (Figura 2) mostra as trocas disponíveis.

**Criticidade sobre os fatores.** A alta importância de `latitude`/`longitude`/`km` deve ser lida com cautela: variáveis contínuas oferecem mais pontos de corte às árvores e tendem a receber importância inflada em relação a binárias; além disso, geografia é *proxy* de fatores não observados (qualidade do traçado, velocidade praticada, tempo de resposta do socorro). Já `tipo_acidente` merece uma ressalva metodológica: embora conhecido no registro, ele descreve o desenrolar do acidente, não apenas suas condições prévias — um modelo para *prevenção* (antes do acidente) deveria excluí-lo, e nossa formulação responde melhor à pergunta "que registros de ocorrência tendem a ser fatais" do que "que condições produzem fatalidade".

**Limitações e vieses.** (i) A base cobre somente rodovias federais atendidas pela PRF; acidentes sem vítimas têm subnotificação conhecida, o que distorce a proporção de classes e limita a generalização para o trânsito brasileiro. (ii) `causa_acidente` reflete o julgamento do agente no local (viés de registro). (iii) Não há dados do condutor (idade, sexo, embriaguez) nem de volume de tráfego — a exposição não é controlada, então importâncias geográficas confundem risco com volume. (iv) O limiar fixo de 0,5 e a ausência de calibração de probabilidades limitam o uso operacional. (v) A seleção por F1 na validação com grade pequena pode não ter encontrado o ótimo global de cada família. Questões não respondidas: o efeito causal de cada fator (o estudo é observacional e correlacional) e a estabilidade temporal do modelo (treinado e testado no mesmo ano de 2024).

# 5. Conclusão

**O problema.** Queríamos saber se, olhando apenas para as características de um acidente em rodovia federal — onde e quando aconteceu, tipo de pista, clima, causa e tipo de ocorrência —, é possível prever se ele terá vítima fatal, e quais desses fatores mais pesam. A dificuldade central é que acidentes fatais são raros: apenas 7 em cada 100 registros de 2024.

**O que foi feito.** Executamos o plano definido no EP2. Preparamos os 72.654 registros da base da PRF de 2024, separamos os dados em três partes (70% para ensinar os modelos, 15% para escolher a melhor configuração e 15% guardados para a prova final) e comparamos três modelos de aprendizado de máquina: Regressão Logística, Árvore de Decisão e Random Forest. Ao todo foram testadas 20 configurações, sempre compensando a raridade dos acidentes fatais para que os modelos não os ignorassem.

**O que encontramos.** O melhor modelo foi o Random Forest. Na prova final, com dados que ele nunca tinha visto, ele identificou corretamente 332 dos 778 acidentes fatais — cerca de 4 em cada 10. Entre os acidentes que ele apontou como fatais, acertou aproximadamente 1 em cada 3. Pode parecer pouco, mas é muito acima do palpite aleatório: se sorteássemos um acidente fatal e um não fatal, o modelo apontaria corretamente qual é o mais grave em 83% das vezes. Em resumo: o modelo é bom para *ordenar* acidentes por risco, mas ainda erra bastante quando precisa dar um veredito individual de "fatal" ou "não fatal".

**Conclusões úteis.** Três achados se destacam e são acionáveis. Primeiro, o *tipo* do acidente importa mais que o clima ou o dia da semana: colisões frontais e atropelamentos de pedestres são os eventos que mais elevam a chance de morte — o que reforça políticas conhecidas, como duplicação de pistas (que praticamente elimina colisões frontais) e passarelas ou redutores de velocidade em trechos com circulação de pedestres. Segundo, a *localização* (estado, rodovia, quilômetro) carrega muita informação: a fatalidade se concentra em certos trechos, o que sugere que fiscalização e melhorias de engenharia renderiam mais se priorizadas nesses pontos do que se distribuídas uniformemente. Terceiro, o *horário* também pesa — acidentes de madrugada e à noite tendem a ser mais letais —, apoiando ações focadas nesses períodos. Um modelo como este poderia, na prática, servir de ferramenta de triagem: ranquear trechos e condições de maior risco para orientar onde agir primeiro, e não como juiz definitivo de cada caso.

**Direções futuras.** (1) Calibrar probabilidades e otimizar o limiar por custo, reportando curvas de decisão; (2) testar Gradient Boosting (XGBoost/LightGBM) e *target encoding* para alta cardinalidade; (3) reformular o problema para prevenção, excluindo `tipo_acidente` e agregando por trecho rodoviário com dados de volume de tráfego (risco por exposição); (4) validar temporalmente com dados de 2025 e anos anteriores; (5) enriquecer a base com dados de condutores e frota (fontes SENATRAN) para reduzir vieses de variável omitida.
