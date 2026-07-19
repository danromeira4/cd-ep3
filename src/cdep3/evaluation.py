"""Métricas de avaliação e utilitários de divisão dos dados."""

import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

SEMENTE = 42


def dividir_dados(X: pd.DataFrame, y: pd.Series):
    """Divide em treino (70%), validação (15%) e teste (15%), estratificado.

    A divisão é feita em duas etapas com semente fixa: primeiro separa-se o
    teste (15%); depois, do restante, a validação (15/85 ≈ 17,65%).

    Args:
        X (pd.DataFrame): Preditores.
        y (pd.Series): Alvo binário.

    Returns:
        tuple: X_tr, X_val, X_te, y_tr, y_val, y_te.
    """
    X_resto, X_te, y_resto, y_te = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=SEMENTE
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_resto, y_resto, test_size=0.15 / 0.85, stratify=y_resto, random_state=SEMENTE
    )
    return X_tr, X_val, X_te, y_tr, y_val, y_te


def calcular_metricas(y_verdadeiro, y_pred, y_prob) -> dict:
    """Calcula as métricas planejadas no EP2 para um conjunto de previsões.

    Args:
        y_verdadeiro: Rótulos verdadeiros (0/1).
        y_pred: Rótulos previstos (0/1).
        y_prob: Probabilidade prevista da classe positiva (fatal).

    Returns:
        dict: acurácia balanceada, F1 macro, F1 por classe, AUC-ROC e log-loss.
    """
    return {
        "acuracia_balanceada": balanced_accuracy_score(y_verdadeiro, y_pred),
        "f1_macro": f1_score(y_verdadeiro, y_pred, average="macro"),
        "f1_fatal": f1_score(y_verdadeiro, y_pred, pos_label=1),
        "f1_nao_fatal": f1_score(y_verdadeiro, y_pred, pos_label=0),
        "auc_roc": roc_auc_score(y_verdadeiro, y_prob),
        "log_loss": log_loss(y_verdadeiro, y_prob),
    }


def matriz_confusao(y_verdadeiro, y_pred) -> pd.DataFrame:
    """Monta a matriz de confusão rotulada.

    Args:
        y_verdadeiro: Rótulos verdadeiros (0/1).
        y_pred: Rótulos previstos (0/1).

    Returns:
        pd.DataFrame: Matriz 2x2 com rótulos legíveis.
    """
    m = confusion_matrix(y_verdadeiro, y_pred, labels=[0, 1])
    rot = ["Não fatal", "Fatal"]
    return pd.DataFrame(
        m,
        index=[f"Real: {r}" for r in rot],
        columns=[f"Previsto: {r}" for r in rot],
    )
