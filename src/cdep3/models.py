"""Definição dos modelos, pré-processamento e busca de hiperparâmetros."""

from itertools import product

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from cdep3.features import AgrupadorTopN

SEMENTE = 42

# Grades de hiperparâmetros avaliadas na VALIDAÇÃO (seleção por F1 da classe fatal).
GRADES = {
    "Regressão Logística": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "Árvore de Decisão": [
        {"max_depth": d, "min_samples_leaf": f}
        for d, f in product((4, 6, 8, 12, None), (5, 20))
    ],
    "Random Forest": [
        {"max_depth": d, "min_samples_leaf": f}
        for d, f in product((12, 20, None), (1, 5))
    ],
}


def montar_preprocessador(
    numericas: list, cat_baixa: list, cat_alta: list, binarias: list, top_n: int = 15
) -> ColumnTransformer:
    """Monta o pré-processador de colunas comum a todos os modelos.

    Numéricas: imputação pela mediana + padronização (z-score).
    Categóricas de baixa cardinalidade: One-Hot Encoding.
    Categóricas de alta cardinalidade: agrupamento top-N (aprendido no treino)
    seguido de One-Hot Encoding. Binárias de traçado: repassadas como estão.

    Args:
        numericas (list): Colunas numéricas.
        cat_baixa (list): Categóricas de baixa cardinalidade.
        cat_alta (list): Categóricas de alta cardinalidade.
        binarias (list): Colunas binárias (0/1).
        top_n (int): Categorias preservadas nas colunas de alta cardinalidade.

    Returns:
        ColumnTransformer: Pré-processador pronto para uso em Pipeline.
    """
    num = Pipeline(
        [("imputar", SimpleImputer(strategy="median")), ("escalar", StandardScaler())]
    )
    baixa = Pipeline(
        [
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    alta = Pipeline(
        [
            ("topn", AgrupadorTopN(n=top_n)),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num, numericas),
            ("cat_baixa", baixa, cat_baixa),
            ("cat_alta", alta, cat_alta),
            ("binarias", "passthrough", binarias),
        ]
    )


def instanciar_modelo(nome: str, params: dict):
    """Instancia um modelo pelo nome com os hiperparâmetros dados.

    Todos os modelos usam class_weight='balanced' (tratamento do
    desbalanceamento) e semente fixa quando aplicável.

    Args:
        nome (str): Um de 'Regressão Logística', 'Árvore de Decisão',
            'Random Forest'.
        params (dict): Hiperparâmetros específicos do modelo.

    Returns:
        sklearn.base.BaseEstimator: Modelo instanciado.

    Raises:
        ValueError: Se o nome do modelo for desconhecido.
    """
    if nome == "Regressão Logística":
        return LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEMENTE, **params
        )
    if nome == "Árvore de Decisão":
        return DecisionTreeClassifier(
            class_weight="balanced", random_state=SEMENTE, **params
        )
    if nome == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=SEMENTE,
            n_jobs=-1,
            **params,
        )
    raise ValueError(f"Modelo desconhecido: {nome}")


def montar_pipeline(nome: str, params: dict, preprocessador: ColumnTransformer) -> Pipeline:
    """Monta o pipeline completo pré-processamento + modelo.

    Args:
        nome (str): Nome do modelo (ver instanciar_modelo).
        params (dict): Hiperparâmetros do modelo.
        preprocessador (ColumnTransformer): Pré-processador de colunas.

    Returns:
        Pipeline: Pipeline sklearn pronto para fit/predict.
    """
    from sklearn.base import clone

    return Pipeline(
        [("prep", clone(preprocessador)), ("modelo", instanciar_modelo(nome, params))]
    )
