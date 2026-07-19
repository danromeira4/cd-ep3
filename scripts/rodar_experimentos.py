"""Executa o experimento completo do EP3 e salva tabelas e figuras.

Fluxo (conforme planejamento do EP2, seção 5):
    1. Carrega a base completa e descarta a subamostra exploratória (500, semente 42).
    2. Curadoria (mesma do EP2): alvo nulo, km, horário, traçado, coordenadas.
    3. Alvo binário fatal × não fatal; preditores sem colunas de vazamento.
    4. Divisão 70/15/15 estratificada (semente 42).
    5. Busca de hiperparâmetros na validação (seleção por F1 da classe fatal).
    6. Modelo campeão avaliado UMA única vez no teste.

Uso:
    python scripts/rodar_experimentos.py
"""

import json
import platform
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import matplotlib
import numpy as np
import pandas as pd
import sklearn

from cdep3 import curation, data, evaluation, features, models, plots

TABELAS = RAIZ / "outputs" / "tables"
FIGURAS = RAIZ / "outputs" / "figures"


def preparar_dados() -> tuple[pd.DataFrame, pd.Series, dict]:
    """Carrega, cura e prepara a base para modelagem.

    Returns:
        tuple[pd.DataFrame, pd.Series, dict]: Preditores, alvo e resumo
            numérico das etapas de preparação.
    """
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


def buscar_hiperparametros(preprocessador, X_tr, y_tr, X_val, y_val):
    """Treina todas as configurações e avalia na validação.

    Args:
        preprocessador: ColumnTransformer comum aos modelos.
        X_tr, y_tr: Conjunto de treino.
        X_val, y_val: Conjunto de validação.

    Returns:
        tuple[pd.DataFrame, dict, dict]: Tabela completa da busca, melhores
            pipelines por modelo e probabilidades de validação por modelo.
    """
    linhas, melhores, probs_val = [], {}, {}
    for nome, grade in models.GRADES.items():
        melhor_f1 = -1.0
        for params in grade:
            t0 = time.time()
            pipe = models.montar_pipeline(nome, params, preprocessador)
            pipe.fit(X_tr, y_tr)
            prob = pipe.predict_proba(X_val)[:, 1]
            pred = (prob >= 0.5).astype(int)
            met = evaluation.calcular_metricas(y_val, pred, prob)
            linhas.append(
                {"modelo": nome, "hiperparametros": json.dumps(params), **met,
                 "tempo_treino_s": round(time.time() - t0, 1)}
            )
            print(f"[busca] {nome} {params} f1_fatal={met['f1_fatal']:.4f}", flush=True)
            if met["f1_fatal"] > melhor_f1:
                melhor_f1 = met["f1_fatal"]
                melhores[nome] = {"pipeline": pipe, "params": params, "metricas": met}
                probs_val[nome] = prob
    return pd.DataFrame(linhas), melhores, probs_val


def nomes_features(pipeline) -> list:
    """Recupera os nomes das variáveis após o pré-processamento.

    Args:
        pipeline: Pipeline ajustado (prep + modelo).

    Returns:
        list: Nomes legíveis das colunas transformadas.
    """
    nomes = pipeline.named_steps["prep"].get_feature_names_out()
    return [n.split("__", 1)[-1] for n in nomes]


def salvar_ambiente() -> None:
    """Salva a descrição do ambiente de execução em CSV."""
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


def principal() -> None:
    """Executa o experimento de ponta a ponta e persiste os artefatos."""
    TABELAS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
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

    num, baixa, alta, binarias = features.listar_preditores(X)
    prep = models.montar_preprocessador(num, baixa, alta, binarias)

    tabela_busca, melhores, probs_val = buscar_hiperparametros(
        prep, X_tr, y_tr, X_val, y_val
    )
    tabela_busca.to_csv(TABELAS / "busca_hiperparametros.csv", index=False)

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

    # Avaliação final: teste usado uma única vez, no modelo campeão.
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

    # Importância de variáveis (Random Forest) e coeficientes (Reg. Logística).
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
    coef = pd.Series(
        lr.named_steps["modelo"].coef_[0], index=nomes_features(lr)
    )
    coef.reindex(coef.abs().sort_values(ascending=False).index).to_csv(
        TABELAS / "coeficientes_logreg.csv"
    )
    plots.figura_importancias(
        coef, "Coeficientes (padronizados) — Regressão Logística",
        FIGURAS / "05_coeficientes_logreg.png",
    )

    salvar_ambiente()
    print("\n=== RESUMO ===")
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    print("\nValidação (melhor por modelo):")
    print(val.to_string(index=False))
    print(f"\nCampeão: {campeao} | Teste: {json.dumps(met_te, indent=2)}")


if __name__ == "__main__":
    principal()
