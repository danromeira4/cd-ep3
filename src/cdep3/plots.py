"""Figuras do relatório: ROC, precisão-revocação, matriz de confusão e importâncias."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
    auc,
)


def curvas_roc(probs: dict, y_val, caminho: Path) -> Path:
    """Traça as curvas ROC dos modelos na validação.

    Args:
        probs (dict): Nome do modelo -> probabilidades da classe fatal.
        y_val: Rótulos verdadeiros da validação.
        caminho (Path): Arquivo PNG de saída.

    Returns:
        Path: Caminho da figura gerada.
    """
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for nome, p in probs.items():
        fpr, tpr, _ = roc_curve(y_val, p)
        ax.plot(fpr, tpr, label=f"{nome} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Aleatório")
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title("Curvas ROC na validação (classe fatal)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return caminho


def curvas_precisao_revocacao(probs: dict, y_val, caminho: Path) -> Path:
    """Traça as curvas precisão × revocação dos modelos na validação.

    Args:
        probs (dict): Nome do modelo -> probabilidades da classe fatal.
        y_val: Rótulos verdadeiros da validação.
        caminho (Path): Arquivo PNG de saída.

    Returns:
        Path: Caminho da figura gerada.
    """
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for nome, p in probs.items():
        prec, rev, _ = precision_recall_curve(y_val, p)
        ax.plot(rev, prec, label=nome)
    base = float(np.mean(y_val))
    ax.axhline(base, color="k", ls="--", lw=0.8, label=f"Prevalência ({base:.3f})")
    ax.set_xlabel("Revocação (classe fatal)")
    ax.set_ylabel("Precisão (classe fatal)")
    ax.set_title("Curvas precisão × revocação na validação")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return caminho


def figura_matriz_confusao(matriz: pd.DataFrame, titulo: str, caminho: Path) -> Path:
    """Desenha a matriz de confusão como mapa de calor.

    Args:
        matriz (pd.DataFrame): Matriz 2x2 rotulada.
        titulo (str): Título da figura.
        caminho (Path): Arquivo PNG de saída.

    Returns:
        Path: Caminho da figura gerada.
    """
    disp = ConfusionMatrixDisplay(
        matriz.to_numpy(), display_labels=["Não fatal", "Fatal"]
    )
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.set_title(titulo)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return caminho


def figura_importancias(importancias: pd.Series, titulo: str, caminho: Path, top: int = 20) -> Path:
    """Desenha as importâncias (ou coeficientes) mais relevantes.

    Args:
        importancias (pd.Series): Índice = nome da variável, valor = importância.
        titulo (str): Título da figura.
        caminho (Path): Arquivo PNG de saída.
        top (int): Número de variáveis exibidas.

    Returns:
        Path: Caminho da figura gerada.
    """
    topo = importancias.reindex(importancias.abs().sort_values(ascending=False).index)[:top]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    topo.iloc[::-1].plot.barh(ax=ax, color="#4c72b0")
    ax.set_title(titulo)
    ax.set_xlabel("Importância")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return caminho
