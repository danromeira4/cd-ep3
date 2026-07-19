# cd-ep3 — Execução do Estudo com Aprendizado de Máquina (ACH2177, EP3)

Executa o planejamento de modelagem definido na Seção 5 do relatório do EP2:
predição binária **fatal × não fatal** sobre a base BAT/PRF 2024
(`base/datatran2024.csv`), com Regressão Logística, Árvore de Decisão e
Random Forest.

## Estrutura

```
cd-ep3/
├── base/datatran2024.csv        # base completa da PRF (2024)
├── src/cdep3/                   # pacote com o código do experimento
│   ├── data.py                  # carga e remoção da subamostra do EP2
│   ├── curation.py              # curadoria (mesmas rotinas do EP2)
│   ├── features.py              # alvo binário, preditores, AgrupadorTopN
│   ├── models.py                # pré-processamento, grades, pipelines
│   ├── evaluation.py            # divisão 70/15/15 e métricas
│   ├── plots.py                 # figuras (ROC, PR, confusão, importâncias)
│   └── report_pdf.py            # markdown -> PDF (WeasyPrint)
├── scripts/
│   ├── rodar_experimentos.py    # execução completa de ponta a ponta
│   ├── rodar_incremental.py     # execução em etapas com checkpoints
│   └── rf_chunk.py              # treino de RF em blocos (warm_start)
├── outputs/
│   ├── tables/                  # CSVs com todos os números do relatório
│   ├── figures/                 # PNGs usados no relatório
│   └── checkpoints/             # artefatos intermediários (joblib)
└── report/
    ├── relatorio.md             # fonte do relatório
    └── relatorio.pdf            # relatório final (8 páginas)
```

## Instalação

Com **uv** (recomendado):

```bash
uv venv && uv pip install -e .
```

Com **pip**:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
# ou, sem venv:
pip install --break-system-packages scikit-learn pandas numpy matplotlib markdown pyyaml weasyprint
```

O WeasyPrint exige as bibliotecas de sistema Pango/Cairo (no Ubuntu:
`apt install libpango-1.0-0 libpangocairo-1.0-0`).

## Execução

### Caminho normal (máquina sem limite de tempo)

```bash
python3 scripts/rodar_experimentos.py
```

Roda tudo: curadoria → alvo binário → divisão 70/15/15 estratificada
(semente 42) → busca de hiperparâmetros na validação (seleção por F1 da
classe fatal) → campeão avaliado uma única vez no teste → tabelas em
`outputs/tables/` e figuras em `outputs/figures/`.

### Caminho incremental (ambientes com limite de tempo por chamada)

Usado na execução original (sandbox com limite de 45 s por comando):

```bash
python3 scripts/rodar_incremental.py prep        # prepara e salva os splits
python3 scripts/rodar_incremental.py fit 30      # repete até completar a grade
python3 scripts/rf_chunk.py 14                   # RFs lentas, em blocos de árvores
python3 scripts/rf_chunk.py 14 melhor            # retreina e salva o RF campeão
python3 scripts/rodar_incremental.py final       # teste, tabelas e figuras
```

Cada chamada retoma do último checkpoint em `outputs/checkpoints/`;
os resultados finais são idênticos aos do caminho normal (mesma semente,
mesmos dados, mesma grade).

### Relatório em PDF

```bash
python3 -c "
import sys; sys.path.insert(0, 'src')
from cdep3.report_pdf import construir_pdf
construir_pdf('report/relatorio.md', 'report/relatorio.pdf')"
```

## Reprodutibilidade

- Semente **42** em todas as etapas aleatórias (subamostra removida,
  divisão estratificada, modelos).
- A subamostra exploratória do EP2 (`sample(n=500, random_state=42)`) é
  removida da base antes da modelagem.
- Ambiente da execução original: Python 3.10.12, Linux 6.8 (Ubuntu 22.04),
  2 vCPUs; numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, matplotlib 3.10.9.

## Resultados principais

Campeão: **Random Forest** (300 árvores, profundidade livre,
`min_samples_leaf=5`, `class_weight="balanced"`). No teste (n=10.899,
usado uma única vez): F1 fatal 0,391 · acurácia balanceada 0,684 ·
AUC-ROC 0,830 · log-loss 0,294.
