"""
LM-GARCH model: simulation, filtering, and quasi-maximum-likelihood estimation.

# Custom — Context7 found no library equivalent (LM-GARCH model)

Model equations (t = 1, 2, …):
    σ²_t  = μ + X_{t-1}
    η_t   = σ_t ε_t,  ε_t ~ N(0,1)
    r_t   = c_{t-1} / (c_{t-1} + τ)
    X_t   = X_{t-1} r_t^p + ξ η_t²
    c_t   = X_t / [(X_{t-1}/c_{t-1}) r_t^{p+1} + (ξ/γ) η_t²]

Initialisation: X_0 = 0, c_0 = γ.

Exports:
    simulate_lm_garch, filter_lm_garch, quasi_loglik_lm_garch, fit_lm_garch
"""

import numpy as np
from scipy.optimize import minimize
from typing import Dict, Any


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_lm_garch(
    mu: float,
    xi: float,
    gamma: float,
    p: float,
    tau: float,
    n: int,
    n_burn: int,
    seed: int,
) -> Dict[str, Any]:
    """Simulate n observations from the LM-GARCH model after a burn-in of n_burn.

    Parameters
    ----------
    mu     : baseline variance intercept (μ > 0)
    xi     : innovation scale (ξ > 0)
    gamma  : memory lower bound (γ > 0)
    p      : memory exponent (p > 1)
    tau    : shift parameter (τ > 0)
    n      : number of observations to keep
    n_burn : number of initial burn-in steps to discard
    seed   : random seed for reproducibility

    Returns
    -------
    dict with keys:
        'eta'    : ndarray, shape (n,), simulated innovations η_t
        'sigma2' : ndarray, shape (n,), conditional variances σ²_t
        'X'      : ndarray, shape (n,), latent state X_t
        'c'      : ndarray, shape (n,), threshold level c_t
        'failed' : bool, True if any non-finite values were encountered
    """
    rng = np.random.default_rng(seed)
    n_total = n_burn + n

    # Pre-allocate full buffers (we only store the keep portion)
    eta_out = np.empty(n, dtype=np.float64)
    sigma2_out = np.empty(n, dtype=np.float64)
    X_out = np.empty(n, dtype=np.float64)
    c_out = np.empty(n, dtype=np.float64)

    # Initial state
    X_prev = 0.0
    c_prev = float(gamma)

    failed = False
    eps_all = rng.standard_normal(n_total)

    for t in range(n_total):
        sigma2_t = mu + X_prev
        if sigma2_t <= 0:
            sigma2_t = mu  # guard against floating-point underflow

        eta_t = np.sqrt(sigma2_t) * eps_all[t]
        eta2_t = eta_t ** 2

        # r(c_{t-1})
        r_t = c_prev / (c_prev + tau)

        # Update X
        X_t = X_prev * r_t**p + xi * eta2_t
        X_t = max(X_t, 0.0)  # enforce non-negativity

        # Update c
        denom = (X_prev / c_prev) * r_t ** (p + 1) + (xi / gamma) * eta2_t
        if denom > 0.0:
            c_t = X_t / denom
        else:
            # Denominator zero only when X_prev=0 and eta_t=0 (prob-0 event)
            c_t = float(gamma)
        c_t = max(c_t, float(gamma))  # enforce c_t ≥ γ

        # Check for non-finite values
        if not (np.isfinite(eta_t) and np.isfinite(X_t) and np.isfinite(c_t)):
            failed = True

        # Store only the post-burn portion
        if t >= n_burn:
            idx = t - n_burn
            eta_out[idx] = eta_t
            sigma2_out[idx] = sigma2_t
            X_out[idx] = X_t
            c_out[idx] = c_t

        X_prev = X_t
        c_prev = c_t

    return {
        "eta": eta_out,
        "sigma2": sigma2_out,
        "X": X_out,
        "c": c_out,
        "failed": failed,
    }


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------

def filter_lm_garch(
    eta: np.ndarray,
    mu: float,
    xi: float,
    gamma: float,
    p: float,
    tau: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter latent states (σ²_t, X_t, c_t) from an observed η_t sequence.

    Parameters
    ----------
    eta   : observed innovations, shape (n,)
    mu    : baseline variance intercept (μ > 0)
    xi    : innovation scale (ξ > 0)
    gamma : memory lower bound (γ > 0)
    p     : memory exponent
    tau   : shift parameter (τ > 0)

    Returns
    -------
    sigma2 : ndarray, shape (n,), filtered conditional variances σ²_t
    X      : ndarray, shape (n,), filtered latent state X_t
    c      : ndarray, shape (n,), filtered threshold c_t
    """
    eta = np.asarray(eta, dtype=np.float64)
    n = len(eta)

    sigma2 = np.empty(n, dtype=np.float64)
    X_arr = np.empty(n, dtype=np.float64)
    c_arr = np.empty(n, dtype=np.float64)

    X_prev = 0.0
    c_prev = float(gamma)

    for t in range(n):
        sigma2_t = mu + X_prev
        if sigma2_t <= 0:
            sigma2_t = mu

        eta2_t = eta[t] ** 2
        r_t = c_prev / (c_prev + tau)

        X_t = X_prev * r_t**p + xi * eta2_t
        X_t = max(X_t, 0.0)

        denom = (X_prev / c_prev) * r_t ** (p + 1) + (xi / gamma) * eta2_t
        if denom > 0.0:
            c_t = X_t / denom
        else:
            c_t = float(gamma)
        c_t = max(c_t, float(gamma))

        sigma2[t] = sigma2_t
        X_arr[t] = X_t
        c_arr[t] = c_t

        X_prev = X_t
        c_prev = c_t

    return sigma2, X_arr, c_arr


# ---------------------------------------------------------------------------
# Quasi-log-likelihood
# ---------------------------------------------------------------------------

def quasi_loglik_lm_garch(
    theta: np.ndarray,
    eta: np.ndarray,
    p: float,
    tau: float,
) -> float:
    """Gaussian QMLE negative log-likelihood for the LM-GARCH model.

    Parameters
    ----------
    theta : parameter vector [log μ, log ξ, log γ] (log-scale for positivity)
    eta   : observed innovations, shape (n,)
    p     : memory exponent (fixed)
    tau   : shift parameter (fixed)

    Returns
    -------
    float  negative log-likelihood (to be minimised)
    """
    mu = np.exp(theta[0])
    xi = np.exp(theta[1])
    gamma = np.exp(theta[2])

    sigma2, _, _ = filter_lm_garch(eta, mu, xi, gamma, p, tau)

    # Guard against non-positive variances
    sigma2 = np.maximum(sigma2, 1e-300)

    nll = 0.5 * np.sum(np.log(sigma2) + eta**2 / sigma2)

    if not np.isfinite(nll):
        return 1e20
    return float(nll)


# ---------------------------------------------------------------------------
# QMLE fitting
# ---------------------------------------------------------------------------

def fit_lm_garch(
    eta: np.ndarray,
    p: float,
    tau: float,
    n_starts: int = 10,
) -> Dict[str, Any]:
    """Fit LM-GARCH by Gaussian QMLE with multiple random starting values.

    Uses L-BFGS-B to minimise the negative log-likelihood over
    θ = [log μ, log ξ, log γ].

    Parameters
    ----------
    eta      : observed innovations, shape (n,)
    p        : memory exponent (fixed)
    tau      : shift parameter (fixed)
    n_starts : number of optimisation restarts

    Returns
    -------
    dict with keys:
        'params'      : dict with 'mu', 'xi', 'gamma' (natural scale)
        'loglik'      : float, maximised log-likelihood
        'convergence' : bool, True if the best run converged
        'theta'       : ndarray, optimal [log μ, log ξ, log γ]
    """
    eta = np.asarray(eta, dtype=np.float64)

    # Deterministic grid of starting values
    mu_starts = [0.001, 0.01, 0.1]
    xi_starts = [0.1, 0.5, 1.0]
    gamma_starts = [0.5, 1.0, 2.0, 5.0]
    candidates = [
        (m, x, g)
        for m in mu_starts
        for x in xi_starts
        for g in gamma_starts
    ][:n_starts]

    best_nll = np.inf
    best_result = None

    for mu0, xi0, gamma0 in candidates:
        theta0 = np.array([np.log(mu0), np.log(xi0), np.log(gamma0)])
        try:
            res = minimize(
                quasi_loglik_lm_garch,
                theta0,
                args=(eta, p, tau),
                method="L-BFGS-B",
                options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8},
            )
            if np.isfinite(res.fun) and res.fun < best_nll:
                best_nll = res.fun
                best_result = res
        except Exception:
            continue

    if best_result is None:
        raise RuntimeError("All optimisation restarts failed.")

    mu_hat = float(np.exp(best_result.x[0]))
    xi_hat = float(np.exp(best_result.x[1]))
    gamma_hat = float(np.exp(best_result.x[2]))

    return {
        "params": {"mu": mu_hat, "xi": xi_hat, "gamma": gamma_hat},
        "loglik": float(-best_nll),
        "convergence": bool(best_result.success),
        "theta": best_result.x,
    }
