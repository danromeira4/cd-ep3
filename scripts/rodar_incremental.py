"""Executa o experimento do EP3 em etapas retomáveis (checkpoints em disco).

Mesmo fluxo de rodar_experimentos.py, mas dividido para ambientes com limite
de tempo por chamada. Uso:

    python scripts/rodar_incremental.py prep            # prepara e salva splits
    python scripts/rodar_incremental.py fit [budget_s]  # roda proximas configs
    python scripts/rodar_incremental.py final           # tabelas, teste, figuras
"""

import json
import platform
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

from cdep3 import curation, data, evaluation, features, models, plots

TABELAS = RAIZ / "outputs" / "tables"
FIGURAS = RAIZ / "outputs" / "figures"
CKPT = RAIZ / "outputs" / "checkpoints"


def preparar_dados():
    """Carrega, cura e prepara a base para modelagem (identico ao script cheio)."""
    resumo = {}
    df = data.carregar_base()
    resumo["base_completa"] = len(df)
    df, info_sub = data.remover_subamostra_exploratoria(df)
    resumo["subamostra_removida"] = info_sub["removidos"]
    df, info_alvo = curation.remover_alvo_nulo(df)
    resumo["alvo_nulo_removido"] = info_alvo["removidos"]
    df = curation.converter_km(df)
    df = curation.horario_para_minutos(df)
    df = curation.decompor_tracado_via(df)
    df, info_coord = curation.validar_coordenadas(df)
    df = df[df["coord_valida"]].reset_index(drop=True)
    resumo["coordenadas_invalidas_removidas"] = (
        info_coord["invalidas"] + info_coord["nulas"]
    )
    df = features.extrair_temporais(df)
    y = features.construir_alvo(df)
    num, baixa, alta, binarias = features.listar_preditores(df)
    X = df[num + baixa + alta + binarias].copy()
    resumo["registros_modelagem"] = len(X)
    resumo["n_preditores_brutos"] = X.shape[1]
    resumo["prevalencia_fatal"] = round(float(y.mean()), 4)
    return X, y, resumo


def etapa_prep() -> None:
    """Prepara os dados, divide e salva os splits em disco."""
    TABELAS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    np.random.seed(models.SEMENTE)
    X, y, resumo = preparar_dados()
    X_tr, X_val, X_te, y_tr, y_val, y_te = evaluation.dividir_dados(X, y)
    resumo.update(
        {"treino": len(X_tr), "validacao": len(X_val), "teste": len(X_te),
         "fatal_treino": int(y_tr.sum()), "fatal_validacao": int(y_val.sum()),
         "fatal_teste": int(y_te.sum())}
    )
    pd.Series(resumo, name="valor").rename_axis("etapa").to_csv(
        TABELAS / "resumo_preparacao.csv"
    )
    joblib.dump(
        {"X_tr": X_tr, "X_val": X_val, "X_te": X_te,
         "y_tr": y_tr, "y_val": y_val, "y_te": y_te},
        CKPT / "splits.joblib",
    )
    print("prep OK:", json.dumps(resumo, ensure_ascii=False))


def lista_configs() -> list:
    """Lista todas as configuracoes (modelo, params) na ordem da grade."""
    return [
        (nome, params) for nome, grade in models.GRADES.items() for params in grade
    ]


def etapa_fit(budget_s: float) -> None:
    """Roda as proximas configuracoes dentro do orcamento de tempo."""
    inicio = time.time()
    splits = joblib.load(CKPT / "splits.joblib")
    X_tr, y_tr = splits["X_tr"], splits["y_tr"]
    X_val, y_val = splits["X_val"], splits["y_val"]

    busca_path = CKPT / "busca_parcial.csv"
    feitas = set()
    if busca_path.exists():
        parcial = pd.read_csv(busca_path)
        feitas = set(zip(parcial["modelo"], parcial["hiperparametros"]))

    num, baixa, alta, binarias = features.listar_preditores(X_tr)
    prep = models.montar_preprocessador(num, baixa, alta, binarias)

    pendentes = [
        (n, p) for n, p in lista_configs() if (n, json.dumps(p)) not in feitas
    ]
    if not pendentes:
        print("fit COMPLETO: nada pendente")
        return

    for nome, params in pendentes:
        if time.time() - inicio > budget_s:
            break
        t0 = time.time()
        pipe = models.montar_pipeline(nome, params, prep)
        pipe.fit(X_tr, y_tr)
        prob = pipe.predict_proba(X_val)[:, 1]
        pred = (prob >= 0.5).astype(int)
        met = evaluation.calcular_metricas(y_val, pred, prob)
        linha = {"modelo": nome, "hiperparametros": json.dumps(params), **met,
                 "tempo_treino_s": round(time.time() - t0, 1)}
        pd.DataFrame([linha]).to_csv(
            busca_path, mode="a", header=not busca_path.exists(), index=False
        )
        # Atualiza melhor pipeline/probabilidades do modelo, se houver melhora.
        melhor_path = CKPT / f"melhor_{nome.replace(' ', '_')}.joblib"
        melhor_f1 = -1.0
        if melhor_path.exists():
            melhor_f1 = joblib.load(melhor_path)["metricas"]["f1_fatal"]
        if met["f1_fatal"] > melhor_f1:
            joblib.dump(
                {"pipeline": pipe, "params": params, "metricas": met, "prob_val": prob},
                melhor_path,
            )
        print(f"[fit] {nome} {params} f1_fatal={met['f1_fatal']:.4f} "
              f"({linha['tempo_treino_s']}s)", flush=True)

    restantes = len(pendentes) - sum(
        1 for _ in range(0)
    )
    parcial = pd.read_csv(busca_path)
    print(f"progresso: {len(parcial)}/{len(lista_configs())} configs")


def nomes_features(pipeline) -> list:
    """Recupera nomes das variaveis apos o pre-processamento."""
    nomes = pipeline.named_steps["prep"].get_feature_names_out()
    return [n.split("__", 1)[-1] for n in nomes]


def etapa_final() -> None:
    """Consolida tabelas, avalia campeao no teste e gera figuras."""
    splits = joblib.load(CKPT / "splits.joblib")
    X_te, y_te = splits["X_te"], splits["y_te"]
    y_val = splits["y_val"]

    parcial = pd.read_csv(CKPT / "busca_parcial.csv")
    assert len(parcial) == len(lista_configs()), "busca incompleta"
    parcial.to_csv(TABELAS / "busca_hiperparametros.csv", index=False)

    melhores, probs_val = {}, {}
    for nome in models.GRADES:
        d = joblib.load(CKPT / f"melhor_{nome.replace(' ', '_')}.joblib")
        melhores[nome] = d
        probs_val[nome] = d["prob_val"]

    val = pd.DataFrame(
        [
            {"modelo": n, "hiperparametros": json.dumps(m["params"]), **m["metricas"]}
            for n, m in melhores.items()
        ]
    ).sort_values("f1_fatal", ascending=False)
    val.to_csv(TABELAS / "metricas_validacao.csv", index=False)

    plots.curvas_roc(probs_val, y_val, FIGURAS / "01_roc_validacao.png")
    plots.curvas_precisao_revocacao(
        probs_val, y_val, FIGURAS / "02_precisao_revocacao_validacao.png"
    )

    campeao = val.iloc[0]["modelo"]
    pipe_campeao = melhores[campeao]["pipeline"]
    prob_te = pipe_campeao.predict_proba(X_te)[:, 1]
    pred_te = (prob_te >= 0.5).astype(int)
    met_te = evaluation.calcular_metricas(y_te, pred_te, prob_te)
    pd.DataFrame([{"modelo": campeao, **met_te}]).to_csv(
        TABELAS / "metricas_teste.csv", index=False
    )
    matriz = evaluation.matriz_confusao(y_te, pred_te)
    matriz.to_csv(TABELAS / "matriz_confusao_teste.csv")
    plots.figura_matriz_confusao(
        matriz, f"Matriz de confusão no teste — {campeao}",
        FIGURAS / "03_matriz_confusao_teste.png",
    )

    rf = melhores["Random Forest"]["pipeline"]
    imp = pd.Series(
        rf.named_steps["modelo"].feature_importances_, index=nomes_features(rf)
    )
    imp.sort_values(ascending=False).to_csv(TABELAS / "importancias_rf.csv")
    plots.figura_importancias(
        imp, "Importância de variáveis — Random Forest",
        FIGURAS / "04_importancias_rf.png",
    )
    lr = melhores["Regressão Logística"]["pipeline"]
    coef = pd.Series(lr.named_steps["modelo"].coef_[0], index=nomes_features(lr))
    coef.reindex(coef.abs().sort_values(ascending=False).index).to_csv(
        TABELAS / "coeficientes_logreg.csv"
    )
    plots.figura_importancias(
        coef, "Coeficientes (padronizados) — Regressão Logística",
        FIGURAS / "05_coeficientes_logreg.png",
    )

    amb = {
        "python": platform.python_version(),
        "sistema": f"{platform.system()} {platform.release()}",
        "processador_nucleos": str(__import__("os").cpu_count()),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }
    pd.Series(amb, name="versao").rename_axis("componente").to_csv(
        TABELAS / "ambiente.csv"
    )
    print("final OK | campeão:", campeao)
    print(val.to_string(index=False))
    print("teste:", json.dumps(met_te))


if __name__ == "__main__":
    etapa = sys.argv[1] if len(sys.argv) > 1 else "fit"
    if etapa == "prep":
        etapa_prep()
    elif etapa == "fit":
        etapa_fit(float(sys.argv[2]) if len(sys.argv) > 2 else 25.0)
    elif etapa == "final":
        etapa_final()
    else:
        raise SystemExit(f"etapa desconhecida: {etapa}")
