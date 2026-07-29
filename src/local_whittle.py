"""
Local Whittle semi-parametric long-memory estimator.

# Custom — Context7 found no library equivalent (Local Whittle estimator)

Reference: Robinson (1995), "Gaussian semiparametric estimation of long range
dependence", Annals of Statistics.

Exports:
    compute_periodogram, local_whittle_criterion, estimate_local_whittle
"""

import numpy as np
from scipy.optimize import minimize_scalar


# ---------------------------------------------------------------------------
# Periodogram
# ---------------------------------------------------------------------------

def compute_periodogram(
    y: np.ndarray,
    m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the periodogram of y at the first m Fourier frequencies.

    The periodogram at frequency λ_j = 2πj/n is defined as
        I(λ_j) = (1 / (2πn)) |Σ_{t=1}^n y_t exp(-i t λ_j)|²

    Computed via the numpy FFT:
        fft(y)[j] = Σ_{t=0}^{n-1} y_t exp(-2πi t j / n)

    The phase shift from the t=1 convention (e^{-iλ_j}) has unit magnitude
    and does not affect I(λ_j).

    Parameters
    ----------
    y : demeaned time series, shape (n,)
    m : number of Fourier frequencies (1 ≤ m < n/2)

    Returns
    -------
    freq : ndarray, shape (m,), Fourier frequencies λ_j = 2πj/n
    I    : ndarray, shape (m,), periodogram ordinates I(λ_j)
    """
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 ≤ m < n; got m={m}, n={n}")

    # FFT over indices j = 1, …, m  (skip j=0, the DC component)
    fft_full = np.fft.fft(y)
    fft_m = fft_full[1 : m + 1]  # indices 1 … m

    freq = 2.0 * np.pi * np.arange(1, m + 1) / n
    I = (np.abs(fft_m) ** 2) / (2.0 * np.pi * n)

    return freq, I


# ---------------------------------------------------------------------------
# Whittle criterion
# ---------------------------------------------------------------------------

def local_whittle_criterion(
    d: float,
    lambda_j: np.ndarray,
    I_j: np.ndarray,
    m: int,
) -> float:
    """Compute the local Whittle criterion Q(d).

    Q(d) = log[(1/m) Σ_{j=1}^m λ_j^{2d} I(λ_j)] - (2d/m) Σ_{j=1}^m log λ_j

    Parameters
    ----------
    d        : long-memory parameter
    lambda_j : Fourier frequencies, shape (m,)
    I_j      : periodogram ordinates, shape (m,)
    m        : bandwidth (number of frequencies used)

    Returns
    -------
    float  Q(d)  (minimised over d to obtain the local Whittle estimate)
    """
    lambda_2d = lambda_j ** (2.0 * d)
    G_hat = np.mean(lambda_2d * I_j)
    if G_hat <= 0.0:
        return 1e20
    log_freq_sum = np.sum(np.log(lambda_j))
    return float(np.log(G_hat) - (2.0 * d / m) * log_freq_sum)


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------

def estimate_local_whittle(
    y: np.ndarray,
    m: int | None = None,
    a: float = 0.65,
    d_bounds: tuple[float, float] = (-0.4, 0.99),
) -> float:
    """Estimate the long-memory parameter d by local Whittle.

    Minimises Q(d) over d ∈ d_bounds using scipy.optimize.minimize_scalar.

    Parameters
    ----------
    y        : (demeaned) time series, shape (n,)
    m        : bandwidth; if None, set to floor(n^a)
    a        : bandwidth exponent used when m is None (default 0.65)
    d_bounds : (d_lo, d_hi) bounds for the optimisation

    Returns
    -------
    float  estimated d̂ ∈ d_bounds
    """
    y = np.asarray(y, dtype=np.float64)
    n = len(y)

    if m is None:
        m = int(np.floor(n ** a))
    if m < 1:
        raise ValueError(f"Bandwidth m must be at least 1; got m={m} (n={n}, a={a})")

    lambda_j, I_j = compute_periodogram(y, m)

    def criterion(d: float) -> float:
        return local_whittle_criterion(d, lambda_j, I_j, m)

    result = minimize_scalar(
        criterion,
        bounds=d_bounds,
        method="bounded",
        options={"xatol": 1e-8},
    )
    return float(result.x)
