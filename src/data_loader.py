"""Asset data loading and synthetic data generation for LM-GARCH experiments.

Real data (Oxford-Man Realized Library or similar) should be placed in the
``data/`` directory as CSV files with the following columns:

    date               – ISO 8601 date string (YYYY-MM-DD)
    return             – daily log return (decimal or percentage form)
    realized_variance  – daily realized variance (must be strictly positive)

If a file is not found, :func:`load_asset_data` falls back to
:func:`generate_synthetic_asset_data`, which produces realistic-looking
daily return / realized-variance series via a GARCH(1,1) DGP.

Real data sources
-----------------
Oxford-Man Realized Library: https://realized.oxford-man.ox.ac.uk/
Entries should be downloaded per asset and stored as::

    data/<ASSET_NAME>.csv
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Asset list
# ---------------------------------------------------------------------------

_ASSETS = ["SPX", "FTSE", "DAX", "N225", "KS11", "BTC"]


def get_assets_list() -> list[str]:
    """Return the list of six assets used in the empirical experiments.

    Returns
    -------
    list[str]
        ``['SPX', 'FTSE', 'DAX', 'N225', 'KS11', 'BTC']``
    """
    return list(_ASSETS)


# ---------------------------------------------------------------------------
# Real data loader
# ---------------------------------------------------------------------------

def load_asset_data(
    asset_name: str, data_dir: str = "data/"
) -> tuple[pd.DataFrame, bool]:
    """Load daily return and realized variance data for a single asset.

    Attempts to read ``<data_dir>/<asset_name>.csv``.  If the file does not
    exist, falls back to :func:`generate_synthetic_asset_data` and prints a
    warning.

    The CSV must contain at minimum the columns ``date``, ``return``, and
    ``realized_variance``.  The ``date`` column is parsed and set as a
    ``DatetimeIndex``.

    Parameters
    ----------
    asset_name:
        Ticker symbol, e.g. ``'SPX'``.
    data_dir:
        Directory (absolute or relative to CWD) that contains the CSV files.

    Returns
    -------
    tuple[pd.DataFrame, bool]
        ``(df, is_synthetic)`` where ``df`` has ``DatetimeIndex`` and columns
        ``['return', 'realized_variance']``, and ``is_synthetic`` is ``True``
        when the CSV was not found and synthetic data were generated instead.
    """
    csv_path = Path(data_dir) / f"{asset_name}.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path, parse_dates=["date"], index_col="date")
        required = {"return", "realized_variance"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"{csv_path}: missing required columns {missing}. "
                "Expected columns: date, return, realized_variance."
            )
        df = df[["return", "realized_variance"]].dropna().astype(np.float64)
        df.index.name = "date"
        return df, False

    # Derive an asset-specific seed so each asset gets distinct synthetic data
    asset_seed = int.from_bytes(asset_name.encode(), "big") % (2 ** 31)
    print(
        f"[data_loader] WARNING: {csv_path} not found. "
        f"Falling back to synthetic data for asset '{asset_name}'. "
        "Results will be labelled SYNTHETIC DATA."
    )
    return generate_synthetic_asset_data(seed=asset_seed), True


# ---------------------------------------------------------------------------
# Synthetic DGP
# ---------------------------------------------------------------------------

def generate_synthetic_asset_data(n: int = 4500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic daily return and realized-variance data via GARCH(1,1).

    The data generating process is::

        r_t   = μ + σ_t · z_t,          z_t ~ N(0, 1)
        σ²_t  = ω + α · η²_{t-1} + β · σ²_{t-1}

    with a Rademacher-noisy realized-variance proxy::

        RV_t = σ²_t · exp(0.3 · w_t - 0.045),   w_t ~ N(0, 1)

    Parameters (percentage-return scale, long-run variance ≈ 1)
    ------------------------------------------------------------
    ω = 0.05,  α = 0.05,  β = 0.90  →  E[σ²] = 1.0

    Parameters
    ----------
    n:
        Number of daily observations to generate.
    seed:
        NumPy random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``DatetimeIndex`` (business days) and columns:

        ``'return'``            – daily log return (percentage scale),
        ``'realized_variance'`` – corresponding realized variance proxy.
    """
    rng = np.random.default_rng(seed)

    # GARCH(1,1) parameters (percentage-return scale)
    mu = 0.03          # mean return ~3 bp/day
    omega = 0.05       # baseline variance
    alpha = 0.05       # ARCH coefficient
    beta = 0.90        # GARCH coefficient
    # Long-run variance: omega / (1 - alpha - beta) = 0.05/0.05 = 1.0

    sigma2 = np.empty(n, dtype=np.float64)
    returns = np.empty(n, dtype=np.float64)

    sigma2_0 = omega / (1.0 - alpha - beta)  # unconditional variance
    sigma2_prev = sigma2_0

    z = rng.standard_normal(n)
    for t in range(n):
        sigma2[t] = sigma2_prev
        r = mu + np.sqrt(sigma2_prev) * z[t]
        returns[t] = r
        eta = r - mu
        sigma2_prev = omega + alpha * eta ** 2 + beta * sigma2_prev

    # Realized variance: noisy log-normal proxy of σ²_t
    w = rng.standard_normal(n)
    noise_scale = 0.3
    # Lognormal correction so E[RV_t] ≈ σ²_t
    rv = sigma2 * np.exp(noise_scale * w - 0.5 * noise_scale ** 2)

    dates = pd.bdate_range(start="2005-01-03", periods=n)
    df = pd.DataFrame(
        {"return": returns, "realized_variance": rv},
        index=dates,
        dtype=np.float64,
    )
    df.index.name = "date"
    return df
