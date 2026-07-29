"""Experiment 3 – Empirical Estimation of LM-GARCH on Six Financial Assets.

For each asset the script:
  1. Loads daily returns and realized variance (falls back to synthetic data).
  2. Fits LM-GARCH(p=1.2, τ=1) via QMLE to recover (μ̂, ξ̂, γ̂).
  3. Computes the stability threshold γ̂* and the proximity ratio f̂ = γ̂/γ̂*.
  4. Estimates the long-memory parameter d̂_data from log(η̂²_t) via local Whittle
     with bandwidth m = floor(n^0.65).
  5. Simulates 100 paths from the fitted model and estimates d̂_model for each.
  6. Fits GARCH(1,1), GJR-GARCH, and EGARCH as benchmarks and records QMLE
     log-likelihoods (excluding the −n/2 log(2π) constant).

Results are printed as formatted tables and saved as CSV files under results/.

Required modules (must exist alongside this experiment):
  src.lm_garch   – fit_lm_garch, simulate_lm_garch
  src.local_whittle – local_whittle_estimator
  src.stability  – compute_gamma_star

If any required module is missing, LM-GARCH columns are filled with NaN and
a warning is printed; benchmark comparisons still execute.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving figures

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Project paths
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.benchmarks import (
    compute_gaussian_qloglik,
    fit_garch,
)
from src.data_loader import generate_synthetic_asset_data, get_assets_list, load_asset_data

RESULTS_DIR = _ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Conditional imports of LM-GARCH stack
# ---------------------------------------------------------------------------

_LM_IMPORT_ERROR: str | None = None

try:
    from src.lm_garch import fit_lm_garch, simulate_lm_garch, filter_lm_garch  # type: ignore
    from src.local_whittle import estimate_local_whittle  # type: ignore
    from src.stability import find_gamma_star  # type: ignore
    LM_GARCH_AVAILABLE = True
except ImportError as _e:
    LM_GARCH_AVAILABLE = False
    _LM_IMPORT_ERROR = str(_e)
    print(
        f"\n[exp_3] WARNING: LM-GARCH modules unavailable ({_e}).\n"
        "         LM-GARCH columns will be NaN. "
        "Ensure src/lm_garch.py, src/local_whittle.py, and src/stability.py exist.\n"
    )

# ---------------------------------------------------------------------------
# Fixed model hyperparameters (Table 1 in paper)
# ---------------------------------------------------------------------------

P_LM = 1.2   # long-memory exponent of the power-law kernel
TAU_LM = 1.0  # scaling exponent τ
N_SIM_PATHS = 100  # number of simulation paths for d̂_model distribution

# ---------------------------------------------------------------------------
# Helper: estimate d̂ from a series using local Whittle
# ---------------------------------------------------------------------------


def _estimate_d(series: np.ndarray, n_obs: int) -> float:
    """Local Whittle estimate of d from *series* with bandwidth floor(n^0.65)."""
    m = int(np.floor(n_obs ** 0.65))
    return float(estimate_local_whittle(series, m=m))


# ---------------------------------------------------------------------------
# Per-asset estimation
# ---------------------------------------------------------------------------


def process_asset(
    asset: str,
    df: pd.DataFrame,
    is_synthetic: bool,
) -> dict:
    """Run the full estimation pipeline for one asset.

    Parameters
    ----------
    asset:
        Asset ticker string.
    df:
        DataFrame with columns ``'return'`` and ``'realized_variance'``.
    is_synthetic:
        Whether the data are synthetic (used for labelling).

    Returns
    -------
    dict
        Row of results for this asset.
    """
    returns = df["return"].to_numpy(dtype=np.float64)
    n = len(returns)
    data_label = "SYNTHETIC" if is_synthetic else "REAL"

    row: dict = {
        "asset": asset,
        "data_type": data_label,
        "n_obs": n,
        # LM-GARCH parameters
        "mu_hat": np.nan,
        "xi_hat": np.nan,
        "gamma_hat": np.nan,
        "gamma_star": np.nan,
        "f_hat": np.nan,
        # Memory
        "d_hat_data": np.nan,
        "d_hat_model_mean": np.nan,
        "d_hat_model_se": np.nan,
        # Log-likelihoods (QMLE without 2π constant)
        "loglik_lm_garch": np.nan,
        "loglik_garch": np.nan,
        "loglik_gjr": np.nan,
        "loglik_egarch": np.nan,
    }

    # ------------------------------------------------------------------
    # LM-GARCH estimation
    # ------------------------------------------------------------------
    if LM_GARCH_AVAILABLE:
        try:
            # Demean returns; LM-GARCH is fit to innovations η_t = r_t − μ_r
            mu_return = float(returns.mean())
            eta = returns - mu_return

            lm_fit = fit_lm_garch(eta, p=P_LM, tau=TAU_LM)
            mu_hat = float(lm_fit["params"]["mu"])    # baseline variance intercept
            xi_hat = float(lm_fit["params"]["xi"])
            gamma_hat = float(lm_fit["params"]["gamma"])

            # Filtered conditional variances: σ²_t = μ + X_{t-1}
            sigma2_lm, X_lm, _ = filter_lm_garch(eta, mu_hat, xi_hat, gamma_hat, P_LM, TAU_LM)

            # Stability threshold γ* = find_gamma_star(p, ξ, τ)
            gstar = float(find_gamma_star(P_LM, xi_hat, TAU_LM))

            # Proximity ratio f̂ = γ̂ / γ̂*
            f_hat = gamma_hat / gstar if gstar != 0.0 else np.nan

            # QMLE log-likelihood (already computed inside fit_lm_garch)
            loglik_lm = float(lm_fit["loglik"])

            row.update(
                {
                    "mu_hat": mu_hat,
                    "xi_hat": xi_hat,
                    "gamma_hat": gamma_hat,
                    "gamma_star": gstar,
                    "f_hat": f_hat,
                    "loglik_lm_garch": loglik_lm,
                }
            )

            # d̂_data from log(η̂²_t) via local Whittle
            log_eta2 = np.log(eta ** 2 + 1e-12)  # small offset avoids log(0)
            d_data = _estimate_d(log_eta2, n)
            row["d_hat_data"] = d_data

            # d̂_model: simulate 100 paths, estimate d for each
            d_model_vals: list[float] = []
            for seed_i in range(N_SIM_PATHS):
                try:
                    sim_result = simulate_lm_garch(
                        mu=mu_hat,
                        xi=xi_hat,
                        gamma=gamma_hat,
                        p=P_LM,
                        tau=TAU_LM,
                        n=n,
                        n_burn=500,
                        seed=seed_i,
                    )
                    if sim_result.get("failed", False):
                        continue
                    sim_eta = sim_result["eta"]
                    sim_log_eta2 = np.log(sim_eta ** 2 + 1e-12)
                    d_model_vals.append(_estimate_d(sim_log_eta2, n))
                except Exception as sim_err:
                    print(f"    [exp_3] Simulation path {seed_i} failed: {sim_err}")

            if d_model_vals:
                row["d_hat_model_mean"] = float(np.mean(d_model_vals))
                row["d_hat_model_se"] = float(np.std(d_model_vals, ddof=1))

        except Exception as lm_err:
            print(f"  [exp_3] LM-GARCH estimation failed for {asset}: {lm_err}")

    # ------------------------------------------------------------------
    # Benchmark GARCH models
    # ------------------------------------------------------------------
    for model_type, key in [
        ("GARCH", "loglik_garch"),
        ("GJR", "loglik_gjr"),
        ("EGARCH", "loglik_egarch"),
    ]:
        try:
            fit = fit_garch(returns, model_type=model_type)
            mu_bench = float(fit["params"].get("mu", fit["params"].iloc[0]))
            eta_bench = returns - mu_bench
            sigma2_bench = np.asarray(fit["conditional_variance"], dtype=np.float64)
            row[key] = compute_gaussian_qloglik(eta_bench, sigma2_bench)
        except Exception as bench_err:
            print(f"  [exp_3] {model_type} failed for {asset}: {bench_err}")

    return row


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------


def main() -> None:
    assets = get_assets_list()
    print("=" * 70)
    print("EXP 3 – EMPIRICAL ESTIMATION (LM-GARCH)")
    print("=" * 70)
    if not LM_GARCH_AVAILABLE:
        print(f"  NOTE: LM-GARCH stack unavailable ({_LM_IMPORT_ERROR})")
        print("        Running benchmark comparisons only.\n")

    rows: list[dict] = []

    for asset in assets:
        t0 = time.perf_counter()
        print(f"\n[{asset}] Loading data …")
        try:
            df, is_synthetic = load_asset_data(asset, data_dir=str(_ROOT / "data"))
        except Exception:
            df = generate_synthetic_asset_data()
            is_synthetic = True
            print(f"  ↳ Using synthetic data.")

        print(f"  n = {len(df):,} obs  |  estimating …")
        row = process_asset(asset, df, is_synthetic)
        rows.append(row)
        elapsed = time.perf_counter() - t0
        print(f"  ✓ done in {elapsed:.1f}s")

    results_df = pd.DataFrame(rows).set_index("asset")

    # ------------------------------------------------------------------
    # Table 1: Parameter estimates
    # ------------------------------------------------------------------
    param_cols = ["data_type", "n_obs", "mu_hat", "xi_hat", "gamma_hat", "gamma_star", "f_hat"]
    param_df = results_df[param_cols].copy()
    param_df = param_df.rename(
        columns={
            "data_type": "Data",
            "n_obs": "n",
            "mu_hat": "μ̂",
            "xi_hat": "ξ̂",
            "gamma_hat": "γ̂",
            "gamma_star": "γ̂*",
            "f_hat": "f̂",
        }
    )

    print("\n\n" + "=" * 70)
    print("TABLE 1 — LM-GARCH PARAMETER ESTIMATES  (p=1.2, τ=1)")
    if any(results_df["data_type"] == "SYNTHETIC"):
        print("          [contains SYNTHETIC DATA]")
    print("=" * 70)
    print(param_df.to_string(float_format=lambda x: f"{x:.4f}"))

    param_df.to_csv(RESULTS_DIR / "exp3_params.csv")
    print(f"\n  Saved → results/exp3_params.csv")

    # ------------------------------------------------------------------
    # Table 2: Memory estimates
    # ------------------------------------------------------------------
    mem_cols = ["d_hat_data", "d_hat_model_mean", "d_hat_model_se"]
    mem_df = results_df[mem_cols].rename(
        columns={
            "d_hat_data": "d̂_data",
            "d_hat_model_mean": "mean(d̂_model)",
            "d_hat_model_se": "SE(d̂_model)",
        }
    )

    print("\n" + "=" * 70)
    print("TABLE 2 — LONG-MEMORY PARAMETER  (m = floor(n^0.65))")
    print("=" * 70)
    print(mem_df.to_string(float_format=lambda x: f"{x:.4f}"))

    mem_df.to_csv(RESULTS_DIR / "exp3_memory.csv")
    print(f"\n  Saved → results/exp3_memory.csv")

    # ------------------------------------------------------------------
    # Table 3: QMLE log-likelihoods
    # ------------------------------------------------------------------
    ll_cols = ["loglik_lm_garch", "loglik_garch", "loglik_gjr", "loglik_egarch"]
    ll_df = results_df[ll_cols].rename(
        columns={
            "loglik_lm_garch": "LM-GARCH",
            "loglik_garch": "GARCH(1,1)",
            "loglik_gjr": "GJR-GARCH",
            "loglik_egarch": "EGARCH",
        }
    )

    print("\n" + "=" * 70)
    print("TABLE 3 — GAUSSIAN QMLE LOG-LIKELIHOODS  (excl. −n/2·log(2π))")
    print("=" * 70)
    print(ll_df.to_string(float_format=lambda x: f"{x:.2f}"))

    ll_df.to_csv(RESULTS_DIR / "exp3_loglik.csv")
    print(f"\n  Saved → results/exp3_loglik.csv")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    _plot_memory(results_df, assets)
    _plot_f_hat(results_df, assets)

    print("\nDone.  All results saved to results/\n")


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _plot_memory(results_df: pd.DataFrame, assets: list[str]) -> None:
    """Bar chart comparing d̂_data vs mean(d̂_model) across assets."""
    x = np.arange(len(assets))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    d_data = results_df["d_hat_data"].to_numpy(dtype=float)
    d_model = results_df["d_hat_model_mean"].to_numpy(dtype=float)
    d_model_se = results_df["d_hat_model_se"].to_numpy(dtype=float)

    bars_data = ax.bar(x - width / 2, d_data, width, label="d̂_data", color="#2196F3", alpha=0.85)
    bars_model = ax.bar(
        x + width / 2,
        d_model,
        width,
        yerr=d_model_se,
        label="mean(d̂_model) ± SE",
        color="#FF9800",
        alpha=0.85,
        capsize=4,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(assets, fontsize=11)
    ax.set_ylabel("Long-memory parameter d̂", fontsize=11)
    ax.set_title(
        "Long-Memory Estimates: Data vs Simulated Model\n"
        + ("(SYNTHETIC DATA)" if any(results_df["data_type"] == "SYNTHETIC") else ""),
        fontsize=12,
    )
    ax.legend(fontsize=10)
    ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
    ax.set_ylim(bottom=min(0.0, np.nanmin(d_data) - 0.05))
    fig.tight_layout()

    out_path = RESULTS_DIR / "exp3_memory_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved → results/exp3_memory_comparison.png")


def _plot_f_hat(results_df: pd.DataFrame, assets: list[str]) -> None:
    """Bar chart of proximity ratio f̂ = γ̂/γ̂* by asset."""
    f_vals = results_df["f_hat"].to_numpy(dtype=float)
    x = np.arange(len(assets))

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4CAF50" if (not np.isnan(v) and v < 1.0) else "#F44336" for v in f_vals]
    ax.bar(x, f_vals, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.axhline(1.0, color="black", linewidth=1.2, linestyle="--", label="f̂ = 1 (stability boundary)")
    ax.set_xticks(x)
    ax.set_xticklabels(assets, fontsize=11)
    ax.set_ylabel("f̂ = γ̂ / γ̂*", fontsize=11)
    ax.set_title(
        "Proximity to Stability Boundary (f̂ = γ̂/γ̂*)\n"
        + ("(SYNTHETIC DATA)" if any(results_df["data_type"] == "SYNTHETIC") else ""),
        fontsize=12,
    )
    ax.legend(fontsize=10)
    fig.tight_layout()

    out_path = RESULTS_DIR / "exp3_f_hat.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved → results/exp3_f_hat.png")


if __name__ == "__main__":
    main()
