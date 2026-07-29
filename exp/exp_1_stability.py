"""
Experiment 1: LM-GARCH numerical stability diagnostics.

Computes γ*(p, ξ) for the full parameter grid, validates key properties
of S(c), Λ(c), and ℓ(γ), and saves plots plus a CSV table of results.

Usage:
    python -m exp.exp_1_stability
    # or from the repository root:
    python exp/exp_1_stability.py
"""

import sys
import os

# Ensure src/ is importable when running as a script
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import csv
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.stability import (
    P_GRID, XI_GRID, TAU_DEFAULT,
    compute_S, compute_Lambda, compute_ell,
    find_c_star, find_gamma_star, compute_J_min,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
TAU = TAU_DEFAULT


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _safe_gamma_star(p: float, xi: float, tau: float) -> float | None:
    """Wrapper that catches RuntimeError and returns None on failure."""
    try:
        return find_gamma_star(p, xi, tau)
    except RuntimeError as exc:
        warnings.warn(f"γ* not found for p={p}, ξ={xi}: {exc}")
        return None


# ---------------------------------------------------------------------------
# 1. Compute the full γ* grid
# ---------------------------------------------------------------------------

def compute_gamma_star_grid(
    p_grid: list[float],
    xi_grid: list[float],
    tau: float,
) -> dict[tuple[float, float], float | None]:
    """Compute γ*(p, ξ) for every (p, ξ) combination in the grid."""
    results: dict[tuple[float, float], float | None] = {}
    n_total = len(p_grid) * len(xi_grid)
    done = 0
    for p in p_grid:
        for xi in xi_grid:
            gs = _safe_gamma_star(p, xi, tau)
            results[(p, xi)] = gs
            done += 1
            status = f"{gs:.4f}" if gs is not None else "FAILED"
            print(f"  [{done:2d}/{n_total}] p={p}, ξ={xi:.2f}  →  γ* = {status}")
    return results


# ---------------------------------------------------------------------------
# 2. Print and save the γ* table
# ---------------------------------------------------------------------------

def print_gamma_star_table(
    gamma_star: dict[tuple[float, float], float | None],
    p_grid: list[float],
    xi_grid: list[float],
) -> None:
    """Print γ* as a formatted 2-D table (rows=ξ, columns=p)."""
    col_w = 10
    header = "ξ \\ p".ljust(8) + "".join(f"{p:>{col_w}.2f}" for p in p_grid)
    print("\n" + "=" * len(header))
    print("γ*(p, ξ)  [τ = 1]")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for xi in xi_grid:
        row = f"{xi:.2f}".ljust(8)
        for p in p_grid:
            gs = gamma_star.get((p, xi))
            row += (f"{gs:>{col_w}.4f}" if gs is not None else "    FAIL")
        print(row)
    print("=" * len(header))


def save_gamma_star_csv(
    gamma_star: dict[tuple[float, float], float | None],
    p_grid: list[float],
    xi_grid: list[float],
    path: str,
) -> None:
    """Save γ* table to a CSV file."""
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["xi"] + [str(p) for p in p_grid])
        for xi in xi_grid:
            row = [str(xi)] + [
                f"{gamma_star[(p, xi)]:.6f}" if gamma_star[(p, xi)] is not None else "NA"
                for p in p_grid
            ]
            writer.writerow(row)
    print(f"\nγ* table saved → {path}")


# ---------------------------------------------------------------------------
# 3. Diagnostic plots for representative parameters
# ---------------------------------------------------------------------------

def plot_S(
    p: float, xi: float, gamma: float, tau: float, out_path: str
) -> None:
    """Plot S(c) vs c showing the zero crossing at c*(γ)."""
    c_star = find_c_star(gamma, p, xi, tau)
    c_max = max(c_star * 3.0, gamma * 5.0)
    c_vals = np.linspace(gamma, c_max, 400)
    S_vals = np.array([compute_S(c, gamma, p, xi, tau) for c in c_vals])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(c_vals, S_vals, lw=2, color="steelblue", label=r"$S(c)$")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.axvline(c_star, color="tomato", lw=1.5, ls=":", label=rf"$c^*={c_star:.3f}$")
    ax.axvline(gamma, color="gray", lw=1.2, ls="-.", label=rf"$\gamma={gamma}$")
    ax.set_xlabel(r"$c$")
    ax.set_ylabel(r"$S(c)$")
    ax.set_title(rf"$S(c)$  —  $p={p}$, $\xi={xi}$, $\gamma={gamma}$, $\tau={tau}$")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  S(c) plot saved → {out_path}")


def plot_Lambda(
    p: float, xi: float, gamma: float, tau: float, out_path: str
) -> None:
    """Plot Λ(c) vs c (should be nondecreasing)."""
    c_star = find_c_star(gamma, p, xi, tau)
    c_max = max(c_star * 3.0, gamma * 5.0)
    c_vals = np.linspace(gamma, c_max, 120)
    L_vals = np.array([compute_Lambda(c, gamma, p, xi, tau) for c in c_vals])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(c_vals, L_vals, lw=2, color="seagreen", label=r"$\Lambda(c)$")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.axvline(c_star, color="tomato", lw=1.5, ls=":", label=rf"$c^*={c_star:.3f}$")
    ax.set_xlabel(r"$c$")
    ax.set_ylabel(r"$\Lambda(c)$")
    ax.set_title(rf"$\Lambda(c)$  —  $p={p}$, $\xi={xi}$, $\gamma={gamma}$, $\tau={tau}$")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Λ(c) plot saved → {out_path}")


def plot_ell(
    p: float, xi: float, tau: float, out_path: str
) -> None:
    """Plot ℓ(γ) vs γ showing the zero crossing at γ*."""
    gamma_star = find_gamma_star(p, xi, tau)
    g_lo = max(gamma_star * 0.05, 0.05)
    g_hi = gamma_star * 5.0
    gamma_vals = np.geomspace(g_lo, g_hi, 80)
    ell_vals = np.array([compute_ell(g, p, xi, tau) for g in gamma_vals])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gamma_vals, ell_vals, lw=2, color="darkorange", label=r"$\ell(\gamma)$")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.axvline(gamma_star, color="purple", lw=1.5, ls=":",
               label=rf"$\gamma^*={gamma_star:.4f}$")
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(r"$\ell(\gamma)$")
    ax.set_title(rf"$\ell(\gamma)$  —  $p={p}$, $\xi={xi}$, $\tau={tau}$")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  ℓ(γ) plot saved → {out_path}")


# ---------------------------------------------------------------------------
# 4. Optional boundary comparison plot
# ---------------------------------------------------------------------------

def plot_boundary_comparison(
    p: float, tau: float, xi_grid: list[float],
    gamma_star: dict[tuple[float, float], float | None],
    out_path: str,
    n_gamma: int = 14,
) -> None:
    """Scatter plot comparing ℓ(γ) < 0 vs J_min < 0 in (γ, ξ) space."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    markers = ["o", "s", "^", "D", "v", "P"]

    for ax, label, fn in zip(
        axes,
        [r"$\ell(\gamma) < 0$ criterion", r"$J_{\min} < 0$ criterion"],
        [
            lambda g, xi: compute_ell(g, p, xi, tau) < 0,
            lambda g, xi: compute_J_min(g, p, xi, tau) < 0,
        ],
    ):
        for xi, mk in zip(xi_grid, markers):
            gs = gamma_star.get((p, xi))
            if gs is None:
                continue
            g_vals = np.geomspace(max(gs * 0.1, 0.05), gs * 3.0, n_gamma)
            flags = []
            for g in g_vals:
                try:
                    flags.append(fn(g, xi))
                except Exception:
                    flags.append(False)
            flags_arr = np.array(flags, dtype=bool)
            stable = g_vals[flags_arr]
            unstable = g_vals[~flags_arr]
            ax.scatter(stable, [xi] * len(stable), marker=mk, color="steelblue",
                       s=25, label=rf"$\xi={xi}$" if label.startswith(r"$\ell") else "")
            ax.scatter(unstable, [xi] * len(unstable), marker=mk, color="tomato",
                       s=25, alpha=0.6)

        ax.set_xlabel(r"$\gamma$")
        ax.set_ylabel(r"$\xi$")
        ax.set_title(f"p={p} — {label}")
        ax.grid(True, alpha=0.3)

    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("Blue = stable (criterion < 0), Red = unstable", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Boundary comparison plot saved → {out_path}")


# ---------------------------------------------------------------------------
# 5. Validation checks
# ---------------------------------------------------------------------------

def validate_properties(
    gamma_star: dict[tuple[float, float], float | None],
    p_grid: list[float],
    xi_grid: list[float],
    tau: float,
) -> None:
    """Check S(γ)>0, S(large c)<0, Λ nondecreasing for a sample of configs."""
    print("\n--- Validation checks ---")
    n_fail = 0

    for p in p_grid[:2]:               # spot-check first two p values
        for xi in xi_grid[:3]:         # and first three ξ values
            gs = gamma_star.get((p, xi))
            if gs is None:
                continue
            gamma = gs  # use γ* as the test γ

            # S(γ) > 0
            s_at_gamma = compute_S(gamma, gamma, p, xi, tau)
            ok1 = s_at_gamma > 0
            if not ok1:
                n_fail += 1
                print(f"  FAIL S(γ)>0: p={p}, ξ={xi}, S(γ)={s_at_gamma:.4f}")

            # S(large c) < 0
            s_large = compute_S(gamma * 1000, gamma, p, xi, tau)
            ok2 = s_large < 0
            if not ok2:
                n_fail += 1
                print(f"  FAIL S(large c)<0: p={p}, ξ={xi}, S(1000γ)={s_large:.4f}")

            # Λ nondecreasing: check at 5 evenly-spaced c values
            c_vals = np.linspace(gamma, gamma * 5, 5)
            L_vals = [compute_Lambda(c, gamma, p, xi, tau) for c in c_vals]
            ok3 = all(L_vals[i] <= L_vals[i + 1] + 1e-6 for i in range(len(L_vals) - 1))
            if not ok3:
                n_fail += 1
                print(f"  FAIL Λ nondecreasing: p={p}, ξ={xi}")

    if n_fail == 0:
        print("  All spot-check validations PASSED.")
    else:
        print(f"  {n_fail} validation(s) FAILED.")


# ---------------------------------------------------------------------------
# 6. Summary statistics
# ---------------------------------------------------------------------------

def print_summary(
    gamma_star: dict[tuple[float, float], float | None],
) -> None:
    vals = [v for v in gamma_star.values() if v is not None]
    if vals:
        print(f"\n--- γ* summary (τ=1) ---")
        print(f"  n computed : {len(vals)} / {len(gamma_star)}")
        print(f"  min γ*     : {min(vals):.4f}")
        print(f"  max γ*     : {max(vals):.4f}")
        print(f"  mean γ*    : {np.mean(vals):.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("Experiment 1: LM-GARCH Stability Diagnostics")
    print("=" * 60)

    # --- 1. Full γ* grid ---
    print("\nComputing γ*(p, ξ) for the full parameter grid …")
    gamma_star = compute_gamma_star_grid(P_GRID, XI_GRID, TAU)

    # --- 2. Table ---
    print_gamma_star_table(gamma_star, P_GRID, XI_GRID)

    csv_path = os.path.join(RESULTS_DIR, "gamma_star_table.csv")
    save_gamma_star_csv(gamma_star, P_GRID, XI_GRID, csv_path)

    # --- 3. Diagnostic plots (representative: p=1.2, ξ=0.50, γ=2.0, τ=1) ---
    REP_P, REP_XI, REP_GAMMA = 1.2, 0.50, 2.0
    print(f"\nGenerating diagnostic plots for p={REP_P}, ξ={REP_XI}, γ={REP_GAMMA} …")

    plot_S(
        REP_P, REP_XI, REP_GAMMA, TAU,
        os.path.join(RESULTS_DIR, "exp1_S_vs_c.png"),
    )
    plot_Lambda(
        REP_P, REP_XI, REP_GAMMA, TAU,
        os.path.join(RESULTS_DIR, "exp1_Lambda_vs_c.png"),
    )
    plot_ell(
        REP_P, REP_XI, TAU,
        os.path.join(RESULTS_DIR, "exp1_ell_vs_gamma.png"),
    )

    # --- 4. Optional boundary comparison (p=1.2 slice) ---
    print("\nGenerating boundary comparison plot …")
    try:
        plot_boundary_comparison(
            REP_P, TAU, XI_GRID, gamma_star,
            os.path.join(RESULTS_DIR, "exp1_boundary_comparison.png"),
        )
    except Exception as exc:
        warnings.warn(f"Boundary comparison skipped: {exc}")

    # --- 5. Validation ---
    validate_properties(gamma_star, P_GRID, XI_GRID, TAU)

    # --- 6. Summary ---
    print_summary(gamma_star)

    print("\nDone. All results saved to", RESULTS_DIR)


if __name__ == "__main__":
    main()
