"""Experiment 4 – Out-of-Sample Volatility Forecast Comparison.

Implements an expanding-window one-step-ahead forecasting exercise for six
financial assets, comparing:

  • LM-GARCH    – long-memory GARCH (if src.lm_garch is importable)
  • GARCH(1,1)  – standard GARCH benchmark
  • FIGARCH     – fractionally-integrated GARCH (if available in arch)
  • HAR-RV      – Heterogeneous Autoregressive Realized Variance (OLS)

Design
------
Split:       70 % in-sample (initial training), 30 % out-of-sample.
Forecasting: expanding-window; models are re-estimated every 250
             out-of-sample steps to trade accuracy for speed.
Evaluation:  forecasts are compared to realized variance via QLIKE loss.
             Diebold-Mariano tests assess significance relative to LM-GARCH.
             HAC bandwidth = floor(n_out^(1/3)).

Timing convention (no look-ahead bias)
---------------------------------------
At out-of-sample step oos = 0, …, n_out-1:
  global_t = n_in + oos          ← index of the observation being forecast
  train     = returns[0:global_t] ← all data *before* global_t (global_t obs)
  The forecast σ̂²_{global_t|global_t-1} is compared to rv[global_t].
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.benchmarks import (
    compute_qlike_loss,
    diebold_mariano_test,
    fit_garch,
    fit_figarch,
    fit_har_rv,
    forecast_garch_one_step,
    forecast_har_rv_one_step,
)
from src.data_loader import generate_synthetic_asset_data, get_assets_list, load_asset_data

RESULTS_DIR = _ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

REESTIMATE_FREQ = 250   # re-estimate every this many out-of-sample steps
IN_SAMPLE_FRAC = 0.70   # fraction of data used for initial estimation

# ---------------------------------------------------------------------------
# Conditional imports
# ---------------------------------------------------------------------------

_LM_IMPORT_ERROR: str | None = None

try:
    from src.lm_garch import fit_lm_garch, filter_lm_garch  # type: ignore
    LM_GARCH_AVAILABLE = True
except ImportError as _e:
    LM_GARCH_AVAILABLE = False
    _LM_IMPORT_ERROR = str(_e)
    print(
        f"\n[exp_4] WARNING: LM-GARCH unavailable ({_e}).\n"
        "         LM-GARCH forecasts will be NaN.\n"
    )

# ---------------------------------------------------------------------------
# Significance stars
# ---------------------------------------------------------------------------


def _stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# LM-GARCH one-step-ahead forecast helper
# ---------------------------------------------------------------------------


def _lm_garch_forecast(lm_fit: dict, eta_train: np.ndarray) -> float:
    """Return σ̂²_{T+1|T} from a fitted LM-GARCH model.

    The model is σ²_t = μ + X_{t-1}.  After running the filter on η[0:T],
    the one-step-ahead forecast for period T+1 is μ + X_T (the last latent
    state).

    Parameters
    ----------
    lm_fit:
        Dict returned by ``fit_lm_garch`` with keys ``'params'`` (sub-dict
        containing ``'mu'``, ``'xi'``, ``'gamma'``).
    eta_train:
        Innovation series (demeaned returns) used for filtering.

    Returns
    -------
    float  σ̂²_{T+1|T} > 0
    """
    mu = float(lm_fit["params"]["mu"])
    xi = float(lm_fit["params"]["xi"])
    gamma = float(lm_fit["params"]["gamma"])
    p = 1.2  # fixed hyperparameter
    tau = 1.0

    _, X_arr, _ = filter_lm_garch(eta_train, mu, xi, gamma, p, tau)
    # σ²_{T+1|T} = μ + X_T
    return float(max(mu + X_arr[-1], 1e-12))


# ---------------------------------------------------------------------------
# Per-asset forecasting loop
# ---------------------------------------------------------------------------


def forecast_asset(
    asset: str,
    df: pd.DataFrame,
    is_synthetic: bool,
) -> dict:
    """Run the full expanding-window forecast for one asset.

    Parameters
    ----------
    asset:
        Ticker symbol.
    df:
        DataFrame with columns ``'return'`` and ``'realized_variance'``.
    is_synthetic:
        Label for output tables.

    Returns
    -------
    dict
        Contains arrays of QLIKE losses and DM test results.
    """
    returns = df["return"].to_numpy(dtype=np.float64)
    rv = df["realized_variance"].to_numpy(dtype=np.float64)
    n = len(returns)
    n_in = int(IN_SAMPLE_FRAC * n)
    n_out = n - n_in
    data_label = "SYNTHETIC" if is_synthetic else "REAL"

    print(f"  n={n:,}  n_in={n_in:,}  n_out={n_out:,}")

    # Storage for one-step-ahead forecasts (σ²_forecast or RV_forecast)
    fc_lm = np.full(n_out, np.nan, dtype=np.float64)
    fc_garch = np.full(n_out, np.nan, dtype=np.float64)
    fc_figarch = np.full(n_out, np.nan, dtype=np.float64)
    fc_har = np.full(n_out, np.nan, dtype=np.float64)
    rv_out = rv[n_in:]  # realized variance for out-of-sample period

    # Cached model fits (updated every REESTIMATE_FREQ steps)
    lm_fit_cache: Optional[dict] = None
    garch_fit_cache: Optional[dict] = None
    figarch_fit_cache: Optional[dict] = None
    har_fit_cache = None
    figarch_available_flag = True  # set to False on first NotImplementedError

    # Re-estimation dates log
    reestimate_steps: list[int] = []

    for oos in range(n_out):
        global_t = n_in + oos  # index of observation to forecast

        # ---- Re-estimation check ----------------------------------------
        should_reestimate = (oos == 0) or (oos % REESTIMATE_FREQ == 0)
        if should_reestimate:
            reestimate_steps.append(global_t)
            train_ret = returns[:global_t]
            train_rv = rv[:global_t]

            # LM-GARCH: fit to demeaned innovations η = r − mean(r)
            if LM_GARCH_AVAILABLE:
                try:
                    eta_train = train_ret - train_ret.mean()
                    lm_fit_cache = fit_lm_garch(eta_train, p=1.2, tau=1.0)
                except Exception as e:
                    if oos == 0:
                        print(f"    LM-GARCH fit failed: {e}")
                    lm_fit_cache = None

            # GARCH(1,1) ------------------------------------------------
            try:
                garch_fit_cache = fit_garch(train_ret, model_type="GARCH")
            except Exception as e:
                if oos == 0:
                    print(f"    GARCH fit failed: {e}")
                garch_fit_cache = None

            # FIGARCH ---------------------------------------------------
            if figarch_available_flag:
                try:
                    figarch_fit_cache = fit_figarch(train_ret)
                except NotImplementedError:
                    figarch_available_flag = False
                    figarch_fit_cache = None
                    if oos == 0:
                        print("    FIGARCH not available; skipping.")
                except Exception as e:
                    if oos == 0:
                        print(f"    FIGARCH fit failed: {e}")
                    figarch_fit_cache = None

            # HAR-RV ----------------------------------------------------
            try:
                har_fit_cache = fit_har_rv(train_rv, h=1)
            except Exception as e:
                if oos == 0:
                    print(f"    HAR-RV fit failed: {e}")
                har_fit_cache = None

        # ---- Forecasts -------------------------------------------------
        train_ret = returns[:global_t]
        train_rv = rv[:global_t]

        if lm_fit_cache is not None:
            try:
                eta_train = train_ret - train_ret.mean()
                fc_lm[oos] = _lm_garch_forecast(lm_fit_cache, eta_train)
            except Exception:
                pass

        if garch_fit_cache is not None:
            try:
                fc_garch[oos] = forecast_garch_one_step(
                    garch_fit_cache, train_ret, "GARCH"
                )
            except Exception:
                pass

        if figarch_fit_cache is not None:
            try:
                fc_figarch[oos] = forecast_garch_one_step(
                    figarch_fit_cache, train_ret, "FIGARCH"
                )
            except Exception:
                pass

        if har_fit_cache is not None and len(train_rv) >= 22:
            try:
                fc_har[oos] = forecast_har_rv_one_step(har_fit_cache, train_rv)
            except Exception:
                pass

    # ---- QLIKE losses --------------------------------------------------
    # Guard against non-positive forecasts
    eps = 1e-10

    def _safe_qlike(fc_arr: np.ndarray) -> np.ndarray:
        valid = (fc_arr > eps) & (rv_out > eps)
        loss = np.full(n_out, np.nan, dtype=np.float64)
        loss[valid] = compute_qlike_loss(fc_arr[valid], rv_out[valid])
        return loss

    ql_lm = _safe_qlike(fc_lm)
    ql_garch = _safe_qlike(fc_garch)
    ql_figarch = _safe_qlike(fc_figarch)
    ql_har = _safe_qlike(fc_har)

    mean_ql = {
        "LM-GARCH": float(np.nanmean(ql_lm)),
        "GARCH(1,1)": float(np.nanmean(ql_garch)),
        "FIGARCH": float(np.nanmean(ql_figarch)),
        "HAR-RV": float(np.nanmean(ql_har)),
    }

    # ---- Diebold-Mariano tests (LM-GARCH vs each benchmark) ------------
    # d_t = loss_LM - loss_benchmark; negative DM → LM-GARCH wins
    dm_results: dict[str, tuple[float, float]] = {}
    for bench_name, ql_bench in [
        ("GARCH(1,1)", ql_garch),
        ("FIGARCH", ql_figarch),
        ("HAR-RV", ql_har),
    ]:
        valid = ~(np.isnan(ql_lm) | np.isnan(ql_bench))
        if valid.sum() < 10:
            dm_results[bench_name] = (np.nan, np.nan)
        else:
            dm_stat, p_val = diebold_mariano_test(ql_lm[valid], ql_bench[valid])
            dm_results[bench_name] = (dm_stat, p_val)

    return {
        "asset": asset,
        "data_label": data_label,
        "n_in": n_in,
        "n_out": n_out,
        "mean_ql": mean_ql,
        "dm_results": dm_results,
        "reestimate_steps": reestimate_steps,
        # Raw loss arrays for aggregate plot
        "ql_lm": ql_lm,
        "ql_garch": ql_garch,
        "ql_figarch": ql_figarch,
        "ql_har": ql_har,
    }


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------


def main() -> None:
    assets = get_assets_list()
    print("=" * 70)
    print("EXP 4 – OUT-OF-SAMPLE FORECAST COMPARISON")
    print("=" * 70)
    if not LM_GARCH_AVAILABLE:
        print(f"  NOTE: LM-GARCH unavailable ({_LM_IMPORT_ERROR})")
        print("        LM-GARCH columns will be NaN.\n")

    asset_results: list[dict] = []

    for asset in assets:
        t0 = time.perf_counter()
        print(f"\n[{asset}] Loading data …")
        try:
            df, is_synthetic = load_asset_data(asset, data_dir=str(_ROOT / "data"))
        except Exception:
            df = generate_synthetic_asset_data()
            is_synthetic = True
            print("  ↳ Using synthetic data.")

        result = forecast_asset(asset, df, is_synthetic)
        asset_results.append(result)
        elapsed = time.perf_counter() - t0
        print(f"  ✓ done in {elapsed:.1f}s")

    # ------------------------------------------------------------------
    # Table 4: Mean QLIKE by asset and model
    # ------------------------------------------------------------------
    qlike_rows = []
    for r in asset_results:
        row = {"Asset": r["asset"], "Data": r["data_label"], "n_out": r["n_out"]}
        row.update(r["mean_ql"])
        qlike_rows.append(row)

    qlike_df = pd.DataFrame(qlike_rows).set_index("Asset")
    # Round for display
    qlike_disp = qlike_df.copy()
    for col in ["LM-GARCH", "GARCH(1,1)", "FIGARCH", "HAR-RV"]:
        if col in qlike_disp.columns:
            qlike_disp[col] = qlike_disp[col].map(lambda x: f"{x:.4f}" if not np.isnan(x) else "—")

    synthetic_note = (
        "\n  [contains SYNTHETIC DATA]" if any(r["data_label"] == "SYNTHETIC" for r in asset_results)
        else ""
    )

    print("\n\n" + "=" * 70)
    print("TABLE 4 — MEAN QLIKE LOSS (out-of-sample)" + synthetic_note)
    print("=" * 70)
    print(qlike_disp.to_string())

    qlike_df.to_csv(RESULTS_DIR / "exp4_qlike.csv")
    print(f"\n  Saved → results/exp4_qlike.csv")

    # ------------------------------------------------------------------
    # Table 5: DM test statistics and p-values
    # ------------------------------------------------------------------
    dm_rows = []
    for r in asset_results:
        row_base = {"Asset": r["asset"], "Data": r["data_label"]}
        for bench_name, (dm_stat, p_val) in r["dm_results"].items():
            stars = _stars(p_val) if not np.isnan(p_val) else ""
            row_base[f"DM ({bench_name})"] = (
                f"{dm_stat:.3f}{stars}" if not np.isnan(dm_stat) else "—"
            )
            row_base[f"p ({bench_name})"] = (
                f"{p_val:.3f}" if not np.isnan(p_val) else "—"
            )
        dm_rows.append(row_base)

    dm_df = pd.DataFrame(dm_rows).set_index("Asset")

    print("\n" + "=" * 70)
    print("TABLE 5 — DIEBOLD-MARIANO TESTS  (LM-GARCH vs Benchmarks)")
    print("          Negative stat → LM-GARCH has lower QLIKE loss")
    print("          *, **, *** = 10%, 5%, 1% significance" + synthetic_note)
    print("=" * 70)
    print(dm_df.to_string())

    # Save numeric version
    dm_num_rows = []
    for r in asset_results:
        row = {"Asset": r["asset"], "Data": r["data_label"]}
        for bench_name, (dm_stat, p_val) in r["dm_results"].items():
            row[f"DM ({bench_name})"] = dm_stat
            row[f"p ({bench_name})"] = p_val
        dm_num_rows.append(row)
    pd.DataFrame(dm_num_rows).set_index("Asset").to_csv(RESULTS_DIR / "exp4_dm_tests.csv")
    print(f"\n  Saved → results/exp4_dm_tests.csv")

    # ------------------------------------------------------------------
    # Plot: QLIKE comparison bar chart
    # ------------------------------------------------------------------
    _plot_qlike_bars(asset_results, assets)

    print("\nDone.  All results saved to results/\n")


# ---------------------------------------------------------------------------
# Plot helper
# ---------------------------------------------------------------------------


def _plot_qlike_bars(asset_results: list[dict], assets: list[str]) -> None:
    """Grouped bar chart of mean QLIKE by asset and model."""
    model_names = ["LM-GARCH", "GARCH(1,1)", "FIGARCH", "HAR-RV"]
    colors = ["#1976D2", "#43A047", "#FB8C00", "#8E24AA"]

    x = np.arange(len(assets))
    n_models = len(model_names)
    width = 0.18
    offsets = np.linspace(-(n_models - 1) / 2, (n_models - 1) / 2, n_models) * width

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (model, color) in enumerate(zip(model_names, colors)):
        values = []
        for r in asset_results:
            v = r["mean_ql"].get(model, np.nan)
            values.append(v)
        ax.bar(x + offsets[i], values, width, label=model, color=color, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(assets, fontsize=11)
    ax.set_ylabel("Mean QLIKE Loss", fontsize=11)
    synthetic_any = any(r["data_label"] == "SYNTHETIC" for r in asset_results)
    ax.set_title(
        "Out-of-Sample QLIKE Loss by Asset and Model\n"
        + ("(SYNTHETIC DATA)" if synthetic_any else ""),
        fontsize=12,
    )
    ax.legend(fontsize=9)
    fig.tight_layout()

    out_path = RESULTS_DIR / "exp4_qlike_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved → results/exp4_qlike_comparison.png")


if __name__ == "__main__":
    main()
