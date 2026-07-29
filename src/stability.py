"""
Numerical stability diagnostics for the LM-GARCH model (exp_1).

Exports:
    compute_r, compute_kappa_star, compute_h, compute_S, compute_Lambda,
    find_c_star, compute_rho_star, compute_ell, find_gamma_star,
    compute_J, compute_J_min

Parameter grid for exp_1:
    p  in {1.1, 1.2, 1.5, 2.0}
    xi in {0.10, 0.25, 0.50, 0.75, 1.00, 1.10}
    tau = 1
"""

import numpy as np
import scipy.optimize as optimize
from scipy.special import erfcx, roots_hermite  # Using scipy.special.erfcx — Context7 confirmed

# ---------------------------------------------------------------------------
# Parameter grid
# ---------------------------------------------------------------------------
P_GRID = [1.1, 1.2, 1.5, 2.0]
XI_GRID = [0.10, 0.25, 0.50, 0.75, 1.00, 1.10]
TAU_DEFAULT = 1.0

# ---------------------------------------------------------------------------
# Gauss-Hermite quadrature nodes/weights for E[f(U)], U ~ χ²(1)
#
# Derivation: U ~ χ²(1), pdf f_U(u) = exp(-u/2)/(sqrt(2π) sqrt(u)).
# Substitute u = 2w², du = 4w dw for w > 0:
#   E[g(U)] = (2/sqrt(π)) ∫_{-∞}^∞ g(2w²) exp(-w²) dw
#            = (1/sqrt(π)) ∑_i W_i g(2 x_i²)       [Gauss-Hermite]
# where roots_hermite gives nodes x_i and weights W_i for
#   ∫ h(x) exp(-x²) dx ≈ ∑ W_i h(x_i).
# ---------------------------------------------------------------------------
_GH_N = 100
_GH_NODES, _GH_WEIGHTS = roots_hermite(_GH_N)
_GH_U = 2.0 * _GH_NODES**2          # transform: U-values
_GH_W_SCALED = _GH_WEIGHTS / np.sqrt(np.pi)  # scaling factor baked in


# ---------------------------------------------------------------------------
# Core building blocks
# ---------------------------------------------------------------------------

def compute_r(c: float, tau: float) -> float:
    """Return r(c) = c / (c + τ).

    Parameters
    ----------
    c   : threshold level (c > 0)
    tau : scale parameter (τ > 0)

    Returns
    -------
    float in (0, 1)
    """
    if c <= 0:
        raise ValueError(f"c must be positive, got {c}")
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    return c / (c + tau)


def compute_kappa_star(c: float, gamma: float, p: float, xi: float, tau: float) -> float:
    """Return κ*(c) = γ r(c)^(p+1) / (ξ c).

    Parameters
    ----------
    c     : threshold level (c ≥ γ > 0)
    gamma : shape parameter (γ > 0)
    p     : memory exponent (p > 1)
    xi    : scale parameter (ξ > 0)
    tau   : shift parameter (τ > 0)

    Returns
    -------
    float > 0
    """
    if c < gamma:
        raise ValueError(f"c must satisfy c ≥ γ; got c={c}, γ={gamma}")
    r = compute_r(c, tau)
    return gamma * r ** (p + 1) / (xi * c)


def compute_h(kappa: float) -> float:
    """Return h(κ) = sqrt(π/(2κ)) erfcx(sqrt(κ/2)) — stabilised via erfcx.

    Uses the identity erfcx(x) = exp(x²) erfc(x) so h is numerically stable
    for both small and large κ.

    Parameters
    ----------
    kappa : positive scalar (κ > 0)

    Returns
    -------
    float > 0
    """
    if kappa <= 0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    # Using scipy.special.erfcx — Context7 confirmed
    return np.sqrt(np.pi / (2.0 * kappa)) * erfcx(np.sqrt(kappa / 2.0))


def compute_S(c: float, gamma: float, p: float, xi: float, tau: float) -> float:
    """Return S(c) = -(c-γ) + [γ r(c)^p (c - γ r(c)) / (ξ c)] h(κ*(c)).

    S(γ) > 0 and S(c) → -∞ as c → ∞; the first zero is c*(γ).

    Parameters
    ----------
    c     : threshold level (c ≥ γ > 0)
    gamma : shape parameter (γ > 0)
    p     : memory exponent (p > 1)
    xi    : scale parameter (ξ > 0)
    tau   : shift parameter (τ > 0)

    Returns
    -------
    float
    """
    if c < gamma:
        raise ValueError(f"c must satisfy c ≥ γ; got c={c}, γ={gamma}")
    r = compute_r(c, tau)
    kappa = compute_kappa_star(c, gamma, p, xi, tau)
    h = compute_h(kappa)
    bracket = gamma * r**p * (c - gamma * r) / (xi * c)
    return -(c - gamma) + bracket * h


def compute_Lambda(c: float, gamma: float, p: float, xi: float, tau: float) -> float:
    """Return Λ(c) = E[log(r(c)^p + ξ U)], U ~ χ²(1).

    Uses Gauss-Hermite quadrature (100 nodes) via the substitution U = 2w²:
        E[log(r^p + ξU)] = (1/√π) ∑_i W_i log(r^p + 2ξ x_i²)

    Parameters
    ----------
    c     : threshold level (c ≥ γ > 0)
    gamma : shape parameter (γ > 0)
    p     : memory exponent (p > 1)
    xi    : scale parameter (ξ > 0)
    tau   : shift parameter (τ > 0)

    Returns
    -------
    float (expected log value)
    """
    if c < gamma:
        raise ValueError(f"c must satisfy c ≥ γ; got c={c}, γ={gamma}")
    r_p = compute_r(c, tau) ** p
    arg = r_p + xi * _GH_U          # shape (100,); all > 0 since r_p, xi, U ≥ 0
    arg = np.maximum(arg, 1e-300)    # guard against exact zero
    return float(np.dot(_GH_W_SCALED, np.log(arg)))


# ---------------------------------------------------------------------------
# Root-finding: c*(γ)
# ---------------------------------------------------------------------------

def find_c_star(gamma: float, p: float, xi: float, tau: float,
                n_scan: int = 600, c_max_factor: float = 1e5) -> float:
    """Return c*(γ) = first zero of S(c) on [γ, ∞) found by geometric scan + brentq.

    Parameters
    ----------
    gamma        : lower bound (γ > 0)
    p            : memory exponent
    xi           : scale parameter
    tau          : shift parameter
    n_scan       : number of points in geometric scan grid
    c_max_factor : upper scan limit as a multiple of γ (or absolute if γ<1)

    Returns
    -------
    float c* ≥ γ
    """
    c_max = max(gamma * c_max_factor, c_max_factor)
    c_vals = np.geomspace(gamma, c_max, n_scan)

    def _S(c: float) -> float:
        return compute_S(c, gamma, p, xi, tau)

    s_prev = _S(c_vals[0])  # should be > 0
    for i in range(1, len(c_vals)):
        s_curr = _S(c_vals[i])
        if s_prev > 0 and s_curr <= 0:
            return float(optimize.brentq(_S, c_vals[i - 1], c_vals[i],
                                         xtol=1e-10, rtol=1e-10))
        s_prev = s_curr

    raise RuntimeError(
        f"No sign change found for S(c) on [γ, c_max]="
        f"[{gamma}, {c_max}] with p={p}, ξ={xi}, τ={tau}."
    )


def compute_rho_star(gamma: float, p: float, xi: float, tau: float) -> float:
    """Return ρ*(γ) = r(c*(γ))^p = (c*/(c*+τ))^p.

    Parameters
    ----------
    gamma : shape parameter
    p     : memory exponent
    xi    : scale parameter
    tau   : shift parameter

    Returns
    -------
    float in (0, 1)
    """
    c_star = find_c_star(gamma, p, xi, tau)
    return compute_r(c_star, tau) ** p


# ---------------------------------------------------------------------------
# ℓ(γ) and γ*
# ---------------------------------------------------------------------------

def compute_ell(gamma: float, p: float, xi: float, tau: float) -> float:
    """Return ℓ(γ) = E[log(ρ*(γ) + ξ U)], U ~ χ²(1).

    ℓ(γ) < 0 for small γ and > 0 for large γ; its zero is γ*.

    Uses Gauss-Hermite quadrature (100 nodes) via the substitution U = 2w²:
        ℓ(γ) = (1/√π) ∑_i W_i log(ρ* + 2ξ x_i²)

    Parameters
    ----------
    gamma : shape parameter (γ > 0)
    p     : memory exponent
    xi    : scale parameter
    tau   : shift parameter

    Returns
    -------
    float
    """
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    rho_star = compute_rho_star(gamma, p, xi, tau)
    arg = rho_star + xi * _GH_U
    arg = np.maximum(arg, 1e-300)
    return float(np.dot(_GH_W_SCALED, np.log(arg)))


def find_gamma_star(p: float, xi: float, tau: float,
                    gamma_min: float = 1e-2, gamma_max: float = 500.0,
                    n_scan: int = 120) -> float:
    """Return γ* = root of ℓ(γ) = 0 via sign-change bracketing + brentq.

    Parameters
    ----------
    p         : memory exponent
    xi        : scale parameter
    tau       : shift parameter
    gamma_min : lower bound of γ scan
    gamma_max : upper bound of γ scan
    n_scan    : number of log-spaced scan points

    Returns
    -------
    float γ* > 0
    """
    gamma_vals = np.geomspace(gamma_min, gamma_max, n_scan)

    def _ell(g: float) -> float:
        return compute_ell(g, p, xi, tau)

    ell_prev = _ell(gamma_vals[0])
    for i in range(1, len(gamma_vals)):
        ell_curr = _ell(gamma_vals[i])
        if ell_prev * ell_curr < 0:
            return float(optimize.brentq(_ell, gamma_vals[i - 1], gamma_vals[i],
                                         xtol=1e-8, rtol=1e-8))
        ell_prev = ell_curr

    raise RuntimeError(
        f"No sign change found for ℓ(γ) on [{gamma_min}, {gamma_max}] "
        f"with p={p}, ξ={xi}, τ={tau}. "
        f"Last ℓ values: [{_ell(gamma_vals[0]):.4f}, {_ell(gamma_vals[-1]):.4f}]"
    )


# ---------------------------------------------------------------------------
# Boundary comparison: J(λ) and J_min(γ, ξ)
# ---------------------------------------------------------------------------

def compute_J(lambda_: float, gamma: float, p: float, xi: float, tau: float,
              c_max: float = 1e3) -> float:
    """Return J(λ) = sup_{c≥γ} {Λ(c) + λ S(c)}.

    Parameters
    ----------
    lambda_ : Lagrange multiplier (λ > 0)
    gamma   : shape parameter
    p       : memory exponent
    xi      : scale parameter
    tau     : shift parameter
    c_max   : upper bound for supremum search

    Returns
    -------
    float
    """
    if lambda_ <= 0:
        raise ValueError(f"lambda_ must be positive, got {lambda_}")

    def neg_obj(c: float) -> float:
        return -(compute_Lambda(c, gamma, p, xi, tau)
                 + lambda_ * compute_S(c, gamma, p, xi, tau))

    result = optimize.minimize_scalar(neg_obj, bounds=(gamma, c_max),
                                      method='bounded',
                                      options={'xatol': 1e-8})
    return float(-result.fun)


def compute_J_min(gamma: float, p: float, xi: float, tau: float) -> float:
    """Return J_min(γ,ξ) = inf_{λ>0} J(λ) for boundary comparison.

    Parameters
    ----------
    gamma : shape parameter
    p     : memory exponent
    xi    : scale parameter
    tau   : shift parameter

    Returns
    -------
    float
    """
    def obj(lam: float) -> float:
        return compute_J(lam, gamma, p, xi, tau)

    result = optimize.minimize_scalar(obj, bounds=(1e-6, 1e3),
                                      method='bounded',
                                      options={'xatol': 1e-8})
    return float(result.fun)
