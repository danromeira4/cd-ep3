"""Treina configs de Random Forest em blocos de arvores (warm_start),
com checkpoint em disco, para ambientes com limite de tempo por chamada.

Uso: python scripts/rf_chunk.py [budget_s] [melhor]
Sem "melhor": retoma a proxima config pendente da grade de RF.
Com "melhor": retreina a melhor config (pela busca) e salva o pipeline.
"""

import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from cdep3 import evaluation, features, models

CKPT = RAIZ / "outputs" / "checkpoints"
N_TOTAL = 300
BLOCO = 50

budget = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
modo_melhor = len(sys.argv) > 2 and sys.argv[2] == "melhor"
inicio = time.time()

splits = joblib.load(CKPT / "splits.joblib")
X_tr, y_tr = splits["X_tr"], splits["y_tr"]
X_val, y_val = splits["X_val"], splits["y_val"]

busca_path = CKPT / "busca_parcial.csv"
feitas = set()
if busca_path.exists():
    parcial = pd.read_csv(busca_path)
    feitas = set(zip(parcial["modelo"], parcial["hiperparametros"]))

if modo_melhor:
    rf_rows = parcial[parcial["modelo"] == "Random Forest"]
    assert len(rf_rows) == len(models.GRADES["Random Forest"]), "busca RF incompleta"
    pendentes = [json.loads(rf_rows.sort_values("f1_fatal").iloc[-1]["hiperparametros"])]
else:
    pendentes = [
        p for p in models.GRADES["Random Forest"]
        if ("Random Forest", json.dumps(p)) not in feitas
    ]
if not pendentes:
    print("RF COMPLETO")
    sys.exit(0)

# Pre-processador ajustado uma vez e cacheado.
prep_path = CKPT / "prep_ajustado.joblib"
if prep_path.exists():
    prep, X_tr_t, X_val_t = joblib.load(prep_path)
else:
    num, baixa, alta, binarias = features.listar_preditores(X_tr)
    prep = models.montar_preprocessador(num, baixa, alta, binarias)
    X_tr_t = prep.fit_transform(X_tr)
    X_val_t = prep.transform(X_val)
    joblib.dump((prep, X_tr_t, X_val_t), prep_path)
print(f"prep pronto ({time.time()-inicio:.1f}s)", flush=True)

params = pendentes[0]
rf_path = CKPT / "rf_em_andamento.joblib"
rf = None
if rf_path.exists():
    try:
        salvo = joblib.load(rf_path)
        if salvo["params"] == params:
            rf = salvo["rf"]
    except Exception as exc:  # checkpoint corrompido: recomeca a config
        print(f"checkpoint invalido ({exc}); recomecando config", flush=True)
if rf is None:
    rf = RandomForestClassifier(
        n_estimators=0, warm_start=True, class_weight="balanced",
        random_state=models.SEMENTE, n_jobs=-1, **params,
    )

t_fit0 = time.time()
while rf.n_estimators < N_TOTAL and time.time() - inicio < budget:
    rf.n_estimators = min(rf.n_estimators + BLOCO, N_TOTAL)
    rf.fit(X_tr_t, y_tr)
    print(f"[rf] {params} arvores={rf.n_estimators} "
          f"({time.time()-t_fit0:.1f}s)", flush=True)

if rf.n_estimators < N_TOTAL:
    joblib.dump({"params": params, "rf": rf}, rf_path)
    print(f"checkpoint: {rf.n_estimators}/{N_TOTAL} arvores")
    sys.exit(0)

# Config concluida: avalia na validacao e registra.
prob = rf.predict_proba(X_val_t)[:, 1]
pred = (prob >= 0.5).astype(int)
met = evaluation.calcular_metricas(y_val, pred, prob)
if modo_melhor:
    pipe = Pipeline([("prep", prep), ("modelo", rf)])
    joblib.dump(
        {"pipeline": pipe, "params": params, "metricas": met, "prob_val": prob},
        CKPT / "melhor_Random_Forest.joblib",
    )
    print(f"[melhor] Random Forest {params} f1_fatal={met['f1_fatal']:.4f} SALVO")
else:
    linha = {"modelo": "Random Forest", "hiperparametros": json.dumps(params), **met,
             "tempo_treino_s": round(time.time() - t_fit0, 1)}
    pd.DataFrame([linha]).to_csv(
        busca_path, mode="a", header=not busca_path.exists(), index=False
    )
    print(f"[fit] Random Forest {params} f1_fatal={met['f1_fatal']:.4f} CONCLUIDA "
          f"| restam {len(pendentes)-1}")
# Limpa o checkpoint de arvores por sobrescrita (delecao pode ser bloqueada).
joblib.dump({"params": None, "rf": None}, rf_path)
