"""
Experiment 2: LM-GARCH Monte Carlo simulation study.

For each (p, ξ, f) configuration:
    - Obtain γ*(p,ξ) from stability diagnostics
    - Set γ = f · γ*
    - Run 100 successful replications (N=25000, burn=5000, keep=20000)
    - For each rep: simulate η_t, compute Y_t = log(η_t²), demean,
      estimate d̂ by local Whittle (m = floor(20000^0.65))
    - Robustness: repeat for a ∈ {0.55, 0.60, 0.70}
    - Verify monotonicity of mean d̂ in f

Results saved to /workspace/project/results/exp2_simulation_results.csv
Plot saved to  /workspace/project/results/exp2_dhat_vs_f.png

Usage:
    python -m exp.exp_2_simulation
    python exp/exp_2_simulation.py
"""

import sys
import os
import csv
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from joblib import Parallel, delayed
    _JOBLIB = True
except ImportError:
    _JOBLIB = False
    warnings.warn("joblib not found; running serially (install with: pip install joblib)")

from src.stability import P_GRID, XI_GRID, TAU_DEFAULT, find_gamma_star
from src.lm_garch import simulate_lm_garch
from src.local_whittle import estimate_local_whittle

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MU = 0.01
TAU = TAU_DEFAULT
N_KEEP = 20_000
N_BURN = 5_000
N_REPS = 100
F_GRID = [0.95, 0.90, 0.80, 0.70]
A_MAIN = 0.65
A_ROBUST = [0.55, 0.60, 0.70]
TIMEOUT_SECONDS = 300

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


# ---------------------------------------------------------------------------
# Single replication
# ---------------------------------------------------------------------------

def _run_one_rep(
    seed: int,
    mu: float,
    xi: float,
    gamma: float,
    p: float,
    tau: float,
    n_keep: int,
    n_burn: int,
    m_main: int,
    m_robust: list[int],
) -> dict | None:
    """Simulate one LM-GARCH replication and return d̂ estimates.

    Returns None if the replication fails (non-finite values).
    """
    try:
        result = simulate_lm_garch(mu, xi, gamma, p, tau, n_keep, n_burn, seed)
        if result["failed"]:
            return None
        eta = result["eta"]
        if not np.all(np.isfinite(eta)):
            return None

        eta2 = eta ** 2
        # Guard: replace zeros with smallest positive float
        eta2 = np.where(eta2 == 0.0, np.finfo(np.float64).tiny, eta2)
        Y = np.log(eta2)
        Y -= Y.mean()

        d_main = estimate_local_whittle(Y, m=m_main)
        d_robust = [estimate_local_whittle(Y, m=m) for m in m_robust]

        return {"d_main": d_main, "d_robust": d_robust}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Run one configuration
# ---------------------------------------------------------------------------

def run_config(
    p: float,
    xi: float,
    f: float,
    gamma_star: float,
    n_reps: int = N_REPS,
    n_keep: int = N_KEEP,
    n_burn: int = N_BURN,
    a_main: float = A_MAIN,
    a_robust: list[float] = A_ROBUST,
    seed_offset: int = 0,
    n_jobs: int = -1,
) -> dict:
    """Run all replications for one (p, ξ, f) configuration.

    Parameters
    ----------
    p, xi, f      : configuration identifiers
    gamma_star    : pre-computed γ*(p,ξ)
    seed_offset   : base seed offset to ensure reproducibility across configs
    n_jobs        : joblib n_jobs (-1 = all CPUs)

    Returns
    -------
    dict with aggregated statistics
    """
    gamma = f * gamma_star
    m_main = int(np.floor(n_keep ** a_main))
    m_robust = [int(np.floor(n_keep ** a)) for a in a_robust]

    seeds = [seed_offset + i for i in range(n_reps)]

    t0 = time.time()

    if _JOBLIB:
        outputs = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_run_one_rep)(
                s, MU, xi, gamma, p, TAU, n_keep, n_burn, m_main, m_robust
            )
            for s in seeds
        )
    else:
        outputs = [
            _run_one_rep(s, MU, xi, gamma, p, TAU, n_keep, n_burn, m_main, m_robust)
            for s in seeds
        ]

    elapsed = time.time() - t0

    good = [o for o in outputs if o is not None]
    n_failed = n_reps - len(good)

    if len(good) == 0:
        return {
            "p": p, "xi": xi, "f": f, "gamma_star": gamma_star, "gamma": gamma,
            "n_good": 0, "n_failed": n_reps,
            "mean_d": np.nan, "se_d": np.nan,
            "mean_d_robust": [np.nan] * len(a_robust),
            "se_d_robust": [np.nan] * len(a_robust),
            "elapsed": elapsed,
        }

    d_main_vals = np.array([o["d_main"] for o in good])
    d_robust_vals = [
        np.array([o["d_robust"][k] for o in good]) for k in range(len(a_robust))
    ]

    return {
        "p": p,
        "xi": xi,
        "f": f,
        "gamma_star": gamma_star,
        "gamma": gamma,
        "n_good": len(good),
        "n_failed": n_failed,
        "mean_d": float(np.mean(d_main_vals)),
        "se_d": float(np.std(d_main_vals) / np.sqrt(len(d_main_vals))),
        "mean_d_robust": [float(np.mean(d_robust_vals[k])) for k in range(len(a_robust))],
        "se_d_robust": [float(np.std(d_robust_vals[k]) / np.sqrt(len(d_robust_vals[k])))
                        for k in range(len(a_robust))],
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# Monotonicity check
# ---------------------------------------------------------------------------

def check_monotonicity(all_results: list[dict]) -> None:
    """Verify that mean d̂ increases as f increases, for each (p, ξ)."""
    print("\n--- Monotonicity check: mean d̂ vs f (should ↑ as f ↑) ---")
    n_violations = 0
    for p in P_GRID:
        for xi in XI_GRID:
            rows = sorted(
                [r for r in all_results if r["p"] == p and r["xi"] == xi],
                key=lambda r: r["f"],
            )
            if len(rows) < 2:
                continue
            means = [r["mean_d"] for r in rows]
            fs = [r["f"] for r in rows]
            for i in range(len(means) - 1):
                if not np.isnan(means[i]) and not np.isnan(means[i + 1]):
                    if means[i] > means[i + 1] + 0.02:  # allow small tolerance
                        n_violations += 1
                        print(
                            f"  VIOLATION: p={p}, ξ={xi}, "
                            f"f={fs[i]}→{fs[i+1]}: "
                            f"d̂={means[i]:.4f}→{means[i+1]:.4f}"
                        )
    if n_violations == 0:
        print("  Monotonicity holds (within tolerance) for all configurations.")
    else:
        print(f"  {n_violations} monotonicity violation(s) detected.")


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_results_csv(all_results: list[dict], path: str) -> None:
    """Save all configuration results to a CSV file."""
    a_labels = [f"a={a}" for a in A_ROBUST]
    fieldnames = [
        "p", "xi", "f", "gamma_star", "gamma",
        "n_good", "n_failed",
        "mean_d", "se_d",
    ] + [f"mean_d_{lbl}" for lbl in a_labels] + [f"se_d_{lbl}" for lbl in a_labels] + ["elapsed_s"]

    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            row = {
                "p": r["p"],
                "xi": r["xi"],
                "f": r["f"],
                "gamma_star": f"{r['gamma_star']:.6f}",
                "gamma": f"{r['gamma']:.6f}",
                "n_good": r["n_good"],
                "n_failed": r["n_failed"],
                "mean_d": f"{r['mean_d']:.6f}" if not np.isnan(r["mean_d"]) else "NA",
                "se_d": f"{r['se_d']:.6f}" if not np.isnan(r["se_d"]) else "NA",
                "elapsed_s": f"{r['elapsed']:.1f}",
            }
            for k, lbl in enumerate(a_labels):
                md = r["mean_d_robust"][k]
                se = r["se_d_robust"][k]
                row[f"mean_d_{lbl}"] = f"{md:.6f}" if not np.isnan(md) else "NA"
                row[f"se_d_{lbl}"] = f"{se:.6f}" if not np.isnan(se) else "NA"
            writer.writerow(row)
    print(f"\nResults saved → {path}")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_dhat_vs_f(all_results: list[dict], out_path: str) -> None:
    """Plot mean d̂ vs f for selected (p, ξ) configurations."""
    selected = [(1.2, 0.25), (1.2, 0.50), (1.5, 0.25), (1.5, 0.50)]
    colors = ["steelblue", "tomato", "seagreen", "darkorange"]
    styles = ["-o", "-s", "-^", "-D"]

    fig, ax = plt.subplots(figsize=(8, 5))

    for (p, xi), col, sty in zip(selected, colors, styles):
        rows = sorted(
            [r for r in all_results if r["p"] == p and r["xi"] == xi],
            key=lambda r: r["f"],
        )
        if not rows:
            continue
        fs = [r["f"] for r in rows]
        means = [r["mean_d"] for r in rows]
        ses = [r["se_d"] for r in rows]
        ax.errorbar(
            fs, means, yerr=[2 * se for se in ses],
            fmt=sty, color=col, lw=1.5, capsize=4, ms=6,
            label=rf"$p={p}$, $\xi={xi}$",
        )

    ax.set_xlabel(r"$f = \gamma / \gamma^*$")
    ax.set_ylabel(r"Mean $\hat{d}$ (± 2 SE)")
    ax.set_title(r"Mean Local Whittle $\hat{d}$ vs $f$  (LM-GARCH Monte Carlo)")
    ax.set_xticks(F_GRID)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 65)
    print("Experiment 2: LM-GARCH Monte Carlo Simulation Study")
    print("=" * 65)
    print(f"  Grid : p={P_GRID}, ξ={XI_GRID}, f={F_GRID}")
    print(f"  N_keep={N_KEEP}, N_burn={N_BURN}, N_reps={N_REPS}, μ={MU}, τ={TAU}")
    print(f"  Main bandwidth exponent a={A_MAIN}  (m = floor({N_KEEP}^{A_MAIN}) = {int(N_KEEP**A_MAIN)})")
    print(f"  Robustness a ∈ {A_ROBUST}")
    if _JOBLIB:
        print("  Parallelisation: joblib (n_jobs=-1)")
    else:
        print("  Parallelisation: none (serial)")

    # ------------------------------------------------------------------
    # 1. Pre-compute γ*(p, ξ)
    # ------------------------------------------------------------------
    print("\nStep 1: pre-computing γ*(p, ξ) …")
    gamma_star_map: dict[tuple[float, float], float | None] = {}
    for p in P_GRID:
        for xi in XI_GRID:
            try:
                gs = find_gamma_star(p, xi, TAU)
                gamma_star_map[(p, xi)] = gs
                print(f"  p={p}, ξ={xi:.2f}  →  γ* = {gs:.4f}")
            except RuntimeError as exc:
                gamma_star_map[(p, xi)] = None
                warnings.warn(f"  γ* not found for p={p}, ξ={xi}: {exc}")

    # ------------------------------------------------------------------
    # 2. Run simulations
    # ------------------------------------------------------------------
    print("\nStep 2: running Monte Carlo simulations …")
    all_results: list[dict] = []
    n_configs = len(P_GRID) * len(XI_GRID) * len(F_GRID)
    done = 0
    seed_base = 0

    for p in P_GRID:
        for xi in XI_GRID:
            gs = gamma_star_map.get((p, xi))
            if gs is None:
                for f in F_GRID:
                    all_results.append({
                        "p": p, "xi": xi, "f": f,
                        "gamma_star": np.nan, "gamma": np.nan,
                        "n_good": 0, "n_failed": N_REPS,
                        "mean_d": np.nan, "se_d": np.nan,
                        "mean_d_robust": [np.nan] * len(A_ROBUST),
                        "se_d_robust": [np.nan] * len(A_ROBUST),
                        "elapsed": 0.0,
                    })
                    done += 1
                continue

            for f in F_GRID:
                done += 1
                print(
                    f"  [{done:3d}/{n_configs}] p={p}, ξ={xi:.2f}, f={f}  "
                    f"(γ={f*gs:.4f}) …",
                    end="", flush=True,
                )
                t0 = time.time()
                try:
                    res = run_config(
                        p=p, xi=xi, f=f, gamma_star=gs,
                        n_reps=N_REPS, n_keep=N_KEEP, n_burn=N_BURN,
                        seed_offset=seed_base,
                    )
                except Exception as exc:
                    warnings.warn(f"\n  Config p={p},ξ={xi},f={f} failed: {exc}")
                    res = {
                        "p": p, "xi": xi, "f": f,
                        "gamma_star": gs, "gamma": f * gs,
                        "n_good": 0, "n_failed": N_REPS,
                        "mean_d": np.nan, "se_d": np.nan,
                        "mean_d_robust": [np.nan] * len(A_ROBUST),
                        "se_d_robust": [np.nan] * len(A_ROBUST),
                        "elapsed": time.time() - t0,
                    }

                elapsed = res["elapsed"]
                if elapsed > TIMEOUT_SECONDS:
                    warnings.warn(
                        f"\n  Config p={p},ξ={xi},f={f} exceeded {TIMEOUT_SECONDS}s "
                        f"(took {elapsed:.0f}s). Results included but flagged."
                    )

                print(
                    f"  mean d̂={res['mean_d']:.4f} ± {res['se_d']:.4f}  "
                    f"({res['n_good']}/{N_REPS} ok)  [{elapsed:.1f}s]"
                )

                all_results.append(res)
                seed_base += N_REPS

    # ------------------------------------------------------------------
    # 3. Monotonicity check
    # ------------------------------------------------------------------
    check_monotonicity(all_results)

    # ------------------------------------------------------------------
    # 4. Save CSV
    # ------------------------------------------------------------------
    csv_path = os.path.join(RESULTS_DIR, "exp2_simulation_results.csv")
    save_results_csv(all_results, csv_path)

    # ------------------------------------------------------------------
    # 5. Plot
    # ------------------------------------------------------------------
    plot_path = os.path.join(RESULTS_DIR, "exp2_dhat_vs_f.png")
    plot_dhat_vs_f(all_results, plot_path)

    # ------------------------------------------------------------------
    # 6. Summary
    # ------------------------------------------------------------------
    good_results = [r for r in all_results if not np.isnan(r["mean_d"])]
    if good_results:
        all_d = [r["mean_d"] for r in good_results]
        print(f"\n--- Summary ---")
        print(f"  Configs completed : {len(good_results)} / {n_configs}")
        print(f"  Mean d̂ range     : [{min(all_d):.4f}, {max(all_d):.4f}]")

    print("\nDone.")


if __name__ == "__main__":
    main()
