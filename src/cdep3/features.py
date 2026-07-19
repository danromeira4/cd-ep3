"""Construção do alvo binário e das variáveis preditoras planejadas no EP2."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Rótulo da classe positiva na variável original.
ROTULO_FATAL = "Com Vítimas Fatais"

# Variáveis numéricas (razão) usadas como preditoras.
COLS_NUMERICAS = [
    "pessoas",
    "veiculos",
    "km",
    "minutos_dia",
    "latitude",
    "longitude",
    "mes",
]

# Categóricas de baixa cardinalidade -> One-Hot Encoding direto.
COLS_CATEGORICAS_BAIXA = [
    "fase_dia",
    "tipo_pista",
    "uso_solo",
    "condicao_metereologica",
    "dia_semana",
    "uf",
]

# Categóricas de alta cardinalidade -> agrupamento das N mais frequentes + OHE.
COLS_CATEGORICAS_ALTA = ["causa_acidente", "tipo_acidente", "br"]

# Colunas EXCLUÍDAS dos preditores por vazamento (derivadas do alvo).
COLS_VAZAMENTO = ["mortos", "feridos", "feridos_leves", "feridos_graves", "ilesos", "ignorados"]


class AgrupadorTopN(BaseEstimator, TransformerMixin):
    """Agrupa categorias raras em 'OUTRAS', mantendo as N mais frequentes.

    O conjunto das N categorias mais frequentes é aprendido APENAS no
    conjunto de treino (via fit), evitando vazamento de informação.

    Args:
        n (int): Número de categorias mais frequentes a preservar por coluna.
    """

    def __init__(self, n: int = 15):
        self.n = n

    def fit(self, X: pd.DataFrame, y=None):
        """Aprende as N categorias mais frequentes de cada coluna.

        Args:
            X (pd.DataFrame): Colunas categóricas de alta cardinalidade.
            y: Ignorado (compatibilidade sklearn).

        Returns:
            AgrupadorTopN: A própria instância ajustada.
        """
        X = pd.DataFrame(X)
        self.topn_ = {
            c: set(X[c].astype("string").value_counts().head(self.n).index)
            for c in X.columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Substitui categorias fora do top-N por 'OUTRAS'.

        Args:
            X (pd.DataFrame): Colunas categóricas de alta cardinalidade.

        Returns:
            pd.DataFrame: Colunas com categorias raras agrupadas.
        """
        X = pd.DataFrame(X).copy()
        for c in X.columns:
            s = X[c].astype("string").fillna("OUTRAS")
            X[c] = s.where(s.isin(self.topn_[c]), "OUTRAS")
        return X

    def get_feature_names_out(self, input_features=None):
        """Devolve os nomes das colunas (inalterados pela transformação).

        Args:
            input_features: Nomes de entrada (opcional, padrão sklearn).

        Returns:
            list: Nomes das colunas ajustadas.
        """
        if input_features is not None:
            return list(input_features)
        return list(self.topn_.keys())


def construir_alvo(df: pd.DataFrame) -> pd.Series:
    """Constrói o alvo binário fatal (1) × não fatal (0).

    Args:
        df (pd.DataFrame): Base curada com 'classificacao_acidente'.

    Returns:
        pd.Series: Série binária com nome 'fatal'.

    Raises:
        KeyError: Se a coluna alvo não existir.
    """
    if "classificacao_acidente" not in df.columns:
        raise KeyError("Coluna 'classificacao_acidente' não encontrada.")
    return (df["classificacao_acidente"] == ROTULO_FATAL).astype(int).rename("fatal")


def extrair_temporais(df: pd.DataFrame) -> pd.DataFrame:
    """Extrai o mês a partir de 'data_inversa'.

    O dia da semana já existe na base ('dia_semana') e a hora contínua é
    criada pela curadoria ('minutos_dia').

    Args:
        df (pd.DataFrame): Base com a coluna 'data_inversa' (AAAA-MM-DD).

    Returns:
        pd.DataFrame: Cópia com a coluna numérica 'mes'.

    Raises:
        KeyError: Se 'data_inversa' não existir.
    """
    if "data_inversa" not in df.columns:
        raise KeyError("Coluna 'data_inversa' não encontrada.")
    out = df.copy()
    out["mes"] = pd.to_datetime(out["data_inversa"], errors="coerce").dt.month
    return out


def listar_preditores(df: pd.DataFrame) -> tuple[list, list, list, list]:
    """Lista as colunas preditoras por grupo de tratamento.

    Args:
        df (pd.DataFrame): Base curada (com binárias de traçado já criadas).

    Returns:
        tuple[list, list, list, list]: numéricas, categóricas de baixa
            cardinalidade, categóricas de alta cardinalidade e binárias
            de traçado da via.
    """
    binarias = [c for c in df.columns if c.startswith("tracado_") and c != "tracado_via"]
    return COLS_NUMERICAS, COLS_CATEGORICAS_BAIXA, COLS_CATEGORICAS_ALTA, binarias
