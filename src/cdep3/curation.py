"""Curadoria dos dados: limpeza, conversões e validações planejadas no EP1."""

import numpy as np
import pandas as pd

# Limites aproximados do território brasileiro (graus decimais).
LAT_MIN, LAT_MAX = -34.0, 6.0
LON_MIN, LON_MAX = -74.5, -33.0


def remover_alvo_nulo(
    df: pd.DataFrame, alvo: str = "classificacao_acidente"
) -> tuple[pd.DataFrame, dict]:
    """Remove registros com a variável alvo ausente.

    Args:
        df (pd.DataFrame): Conjunto de dados.
        alvo (str): Nome da coluna alvo.

    Returns:
        tuple[pd.DataFrame, dict]: DataFrame sem nulos no alvo e dicionário com
            'removidos' (int) e 'restantes' (int).

    Raises:
        KeyError: Se a coluna alvo não existir.
    """
    if alvo not in df.columns:
        raise KeyError(f"Coluna '{alvo}' não encontrada.")
    antes = len(df)
    limpo = df.dropna(subset=[alvo]).reset_index(drop=True)
    return limpo, {"removidos": antes - len(limpo), "restantes": len(limpo)}


def converter_km(df: pd.DataFrame, col: str = "km") -> pd.DataFrame:
    """Converte o quilômetro de string com vírgula decimal para float.

    Args:
        df (pd.DataFrame): Conjunto de dados.
        col (str): Nome da coluna de quilômetro.

    Returns:
        pd.DataFrame: Cópia do DataFrame com a coluna convertida para float.

    Raises:
        KeyError: Se a coluna não existir.
    """
    if col not in df.columns:
        raise KeyError(f"Coluna '{col}' não encontrada.")
    out = df.copy()
    out[col] = (
        out[col].astype("string").str.replace(",", ".", regex=False).astype(float)
    )
    return out


def horario_para_minutos(
    df: pd.DataFrame, col: str = "horario", nova_col: str = "minutos_dia"
) -> pd.DataFrame:
    """Converte o horário (HH:MM:SS) em minutos desde a meia-noite.

    Args:
        df (pd.DataFrame): Conjunto de dados.
        col (str): Coluna de horário no formato HH:MM:SS.
        nova_col (str): Nome da nova coluna a criar.

    Returns:
        pd.DataFrame: Cópia do DataFrame com a coluna contínua de minutos.

    Raises:
        KeyError: Se a coluna de horário não existir.
    """
    if col not in df.columns:
        raise KeyError(f"Coluna '{col}' não encontrada.")
    out = df.copy()
    t = pd.to_datetime(out[col], format="%H:%M:%S", errors="coerce")
    out[nova_col] = t.dt.hour * 60 + t.dt.minute
    return out


def decompor_tracado_via(df: pd.DataFrame, col: str = "tracado_via") -> pd.DataFrame:
    """Decompõe a string de traçado da via em variáveis binárias por elemento.

    A coluna original combina elementos separados por ';' (ex.: 'Aclive;Curva').
    Cada elemento distinto vira uma coluna binária prefixada por 'tracado_'.

    Args:
        df (pd.DataFrame): Conjunto de dados.
        col (str): Coluna de traçado da via.

    Returns:
        pd.DataFrame: Cópia do DataFrame com colunas binárias adicionadas.

    Raises:
        KeyError: Se a coluna não existir.
    """
    if col not in df.columns:
        raise KeyError(f"Coluna '{col}' não encontrada.")
    out = df.copy()
    elementos = (
        out[col]
        .fillna("")
        .str.split(";")
        .apply(lambda xs: [e.strip() for e in xs if e.strip()])
    )
    distintos = sorted({e for lista in elementos for e in lista})
    for elem in distintos:
        nome = "tracado_" + elem.lower().replace(" ", "_")
        out[nome] = elementos.apply(lambda lista, e=elem: int(e in lista))
    return out


def validar_coordenadas(
    df: pd.DataFrame, lat: str = "latitude", lon: str = "longitude"
) -> tuple[pd.DataFrame, dict]:
    """Identifica coordenadas fora dos limites do território brasileiro.

    Args:
        df (pd.DataFrame): Conjunto de dados.
        lat (str): Coluna de latitude.
        lon (str): Coluna de longitude.

    Returns:
        tuple[pd.DataFrame, dict]: DataFrame com a coluna booleana 'coord_valida' e
            dicionário com 'invalidas' (int) e 'nulas' (int).

    Raises:
        KeyError: Se as colunas de coordenada não existirem.
    """
    for c in (lat, lon):
        if c not in df.columns:
            raise KeyError(f"Coluna '{c}' não encontrada.")
    out = df.copy()
    dentro = (
        out[lat].between(LAT_MIN, LAT_MAX) & out[lon].between(LON_MIN, LON_MAX)
    )
    out["coord_valida"] = dentro
    nulas = int(out[[lat, lon]].isna().any(axis=1).sum())
    return out, {"invalidas": int((~dentro).sum()) - nulas, "nulas": nulas}
