"""Carregamento da base PRF 2024 e exclusão da subamostra exploratória do EP2."""

from pathlib import Path

import pandas as pd

# Caminho padrão da base bruta (relativo à raiz do projeto).
CAMINHO_BASE = Path(__file__).resolve().parents[2] / "base" / "datatran2024.csv"

# Parâmetros da subamostra exploratória usada no EP2 (a ser descartada aqui).
N_SUBAMOSTRA = 500
SEMENTE_SUBAMOSTRA = 42


def carregar_base(caminho: Path = CAMINHO_BASE) -> pd.DataFrame:
    """Carrega a base bruta de acidentes da PRF 2024.

    Args:
        caminho (Path): Caminho para o arquivo CSV da base.

    Returns:
        pd.DataFrame: Base completa com os registros de acidentes.

    Raises:
        FileNotFoundError: Se o arquivo não existir no caminho informado.
    """
    if not Path(caminho).exists():
        raise FileNotFoundError(f"Base não encontrada: {caminho}")
    return pd.read_csv(
        caminho,
        sep=";",
        encoding="latin-1",
        na_values=["NA", "(null)", ""],
        dtype={"br": "string"},
    )


def remover_subamostra_exploratoria(
    df: pd.DataFrame, n: int = N_SUBAMOSTRA, random_state: int = SEMENTE_SUBAMOSTRA
) -> tuple[pd.DataFrame, dict]:
    """Remove da base os registros usados na exploração do EP2.

    A subamostra do EP2 foi obtida com ``df.sample(n=500, random_state=42)``
    sobre a base completa. Reproduzimos exatamente a mesma chamada para
    identificar os índices e descartá-los, evitando contaminação entre a
    exploração (EP2) e a modelagem (EP3).

    Args:
        df (pd.DataFrame): Base completa de acidentes.
        n (int): Tamanho da subamostra exploratória.
        random_state (int): Semente usada no EP2.

    Returns:
        tuple[pd.DataFrame, dict]: Base sem a subamostra e dicionário com
            'removidos' (int) e 'restantes' (int).

    Raises:
        ValueError: Se n for maior que o número de registros da base.
    """
    if n > len(df):
        raise ValueError(f"n={n} maior que o tamanho da base ({len(df)}).")
    idx = df.sample(n=n, random_state=random_state).index
    limpo = df.drop(index=idx).reset_index(drop=True)
    return limpo, {"removidos": len(idx), "restantes": len(limpo)}
