"""Benchmark model fitting and forecasting utilities for LM-GARCH experiments.

Implements GARCH-family models via the arch package, HAR-RV via OLS,
QLIKE loss evaluation, and the Diebold-Mariano test for equal predictive
accuracy.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

import statsmodels.api as sm
from arch import arch_model


# ---------------------------------------------------------------------------
# GARCH-family models
# ---------------------------------------------------------------------------

def fit_garch(
    returns: np.ndarray,
    model_type: str = "GARCH",
    p: int = 1,
    o: int = 0,
    q: int = 1,
) -> dict:
    """Fit a GARCH-family model using the arch package.

    Parameters
    ----------
    returns:
        1-D array of demeaned (or raw) returns.
    model_type:
        One of ``'GARCH'``, ``'GJR'``, or ``'EGARCH'``.
    p:
        Lag order for the ARCH term.
    o:
        Asymmetry lag order (used automatically for GJR; overridden to 1).
    q:
        Lag order for the GARCH term.

    Returns
    -------
    dict with keys:
        ``'params'``             – estimated parameter Series,
        ``'conditional_variance'`` – fitted conditional variance array,
        ``'loglik'``             – scalar log-likelihood value,
        ``'result'``             – raw arch ``ARCHModelResult``.
    """
    returns = np.asarray(returns, dtype=np.float64)

    if model_type == "GARCH":
        am = arch_model(returns, vol="Garch", p=p, o=o, q=q, mean="Constant")
    elif model_type == "GJR":
        am = arch_model(returns, vol="Garch", p=p, o=1, q=q, mean="Constant")
    elif model_type == "EGARCH":
        am = arch_model(returns, vol="EGarch", p=p, o=o, q=q, mean="Constant")
    else:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Choose 'GARCH', 'GJR', or 'EGARCH'."
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(disp="off")

    return {
        "params": res.params,
        "conditional_variance": res.conditional_volatility ** 2,
        "loglik": res.loglikelihood,
        "result": res,
    }


def fit_figarch(returns: np.ndarray, p: int = 1, q: int = 1) -> dict:
    """Attempt to fit a FIGARCH(p, d, q) model via the arch package.

    Raises ``NotImplementedError`` if FIGARCH is not available in the
    installed version of arch.

    Parameters
    ----------
    returns:
        1-D array of returns.
    p:
        ARCH lag order.
    q:
        GARCH lag order.

    Returns
    -------
    dict with keys:
        ``'params'``, ``'conditional_variance'``, ``'loglik'``, ``'result'``.
    """
    returns = np.asarray(returns, dtype=np.float64)

    # First attempt: use vol='FIGARCH' keyword in arch_model (arch >= 5.x)
    try:
        am = arch_model(returns, vol="FIGARCH", p=p, q=q, mean="Constant")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = am.fit(disp="off")
        return {
            "params": res.params,
            "conditional_variance": res.conditional_volatility ** 2,
            "loglik": res.loglikelihood,
            "result": res,
        }
    except Exception:
        pass

    # Second attempt: direct import from arch.univariate
    try:
        from arch.univariate import FIGARCH as FIGARCHVol  # type: ignore
        from arch.univariate import ConstantMean, Normal

        cm = ConstantMean(returns)
        cm.volatility = FIGARCHVol(p=p, q=q)
        cm.distribution = Normal()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = cm.fit(disp="off")
        return {
            "params": res.params,
            "conditional_variance": res.conditional_volatility ** 2,
            "loglik": res.loglikelihood,
            "result": res,
        }
    except ImportError:
        raise NotImplementedError(
            "FIGARCH is not available in the installed version of arch. "
            "Upgrade to arch >= 5.0 or install a version that includes "
            "arch.univariate.FIGARCH."
        )


def forecast_garch_one_step(
    fit_result: dict,
    returns: np.ndarray,
    model_type: str,
) -> float:
    """Generate a one-step-ahead conditional variance forecast.

    Uses the fitted arch ``ARCHModelResult`` stored in *fit_result* to
    produce the h=1 variance forecast for the period following the last
    observation.

    Parameters
    ----------
    fit_result:
        Dict returned by :func:`fit_garch` or :func:`fit_figarch`.
    returns:
        Full return series used during fitting (needed for context).
    model_type:
        Model type string (informational; not used for dispatch here).

    Returns
    -------
    float
        One-step-ahead conditional variance forecast σ̂²_{T+1|T}.
    """
    res = fit_result["result"]
    fc = res.forecast(horizon=1, reindex=False)
    # variance DataFrame: shape (1, 1) – single horizon, last date
    sigma2_forecast = float(fc.variance.iloc[-1, 0])
    return sigma2_forecast


# ---------------------------------------------------------------------------
# Gaussian QMLE log-likelihood
# ---------------------------------------------------------------------------

def compute_gaussian_qloglik(eta: np.ndarray, sigma2: np.ndarray) -> float:
    """Compute the Gaussian quasi log-likelihood (without the 2π constant).

    .. math::

        \\ell(\\theta) = -\\frac{1}{2} \\sum_{t} \\left[
            \\log \\sigma_t^2 + \\frac{\\eta_t^2}{\\sigma_t^2}
        \\right]

    Parameters
    ----------
    eta:
        Array of demeaned returns η_t = r_t − μ.
    sigma2:
        Array of conditional variances σ²_t (must be strictly positive).

    Returns
    -------
    float
        Scalar log-likelihood value.
    """
    eta = np.asarray(eta, dtype=np.float64)
    sigma2 = np.asarray(sigma2, dtype=np.float64)
    if np.any(sigma2 <= 0):
        raise ValueError("sigma2 must be strictly positive for all observations.")
    return float(-0.5 * np.sum(np.log(sigma2) + eta ** 2 / sigma2))


# ---------------------------------------------------------------------------
# HAR-RV model
# ---------------------------------------------------------------------------

def fit_har_rv(rv_series: np.ndarray, h: int = 1):
    """Fit the Heterogeneous Autoregressive Realized Variance (HAR-RV) model.

    Specification (Corsi, 2009)::

        RV_{t+h} = β0
                 + βd · RV_t
                 + βw · mean(RV_{t-4:t})
                 + βm · mean(RV_{t-21:t})
                 + ε_t

    where ``mean(RV_{t-4:t})`` is the equally-weighted average of the five
    most recent observations (indices t−4 through t inclusive) and
    ``mean(RV_{t-21:t})`` is the average of the 22 most recent observations.

    Parameters
    ----------
    rv_series:
        1-D array of realized variances (must have length ≥ 22 + h).
    h:
        Forecast horizon (default 1).

    Returns
    -------
    statsmodels ``RegressionResultsWrapper``
        Fitted OLS result with coefficients [β0, βd, βw, βm].
    """
    rv = np.asarray(rv_series, dtype=np.float64)
    n = len(rv)
    if n < 22 + h:
        raise ValueError(
            f"rv_series must have at least {22 + h} observations; got {n}."
        )

    # Build aligned regressor and response arrays
    # Predictors use index t (from 21 to n-h-1 inclusive)
    # Response is RV_{t+h}
    t_start = 21
    t_end = n - h  # exclusive upper bound (last valid t is n-h-1)

    y = rv[t_start + h : n]  # RV_{t+h} for t in [t_start, n-h-1]

    t_range = np.arange(t_start, t_end)
    rv_daily = rv[t_range]
    rv_weekly = np.array([rv[t - 4 : t + 1].mean() for t in t_range])
    rv_monthly = np.array([rv[t - 21 : t + 1].mean() for t in t_range])

    X = sm.add_constant(
        np.column_stack([rv_daily, rv_weekly, rv_monthly]),
        prepend=True,
    )

    model = sm.OLS(y, X)
    result = model.fit()
    return result


def forecast_har_rv_one_step(har_model, rv_history: np.ndarray) -> float:
    """Predict next-period RV from a fitted HAR-RV model.

    Parameters
    ----------
    har_model:
        Fitted statsmodels OLS result from :func:`fit_har_rv`.
    rv_history:
        Recent realized variance history.  Must have at least 22 observations;
        the last element is the most recent value (time T).

    Returns
    -------
    float
        One-step-ahead RV forecast for time T+1.
    """
    rv = np.asarray(rv_history, dtype=np.float64)
    if len(rv) < 22:
        raise ValueError(
            "rv_history must have at least 22 observations to construct "
            "the monthly component."
        )

    rv_daily = rv[-1]
    rv_weekly = rv[-5:].mean()
    rv_monthly = rv[-22:].mean()

    X = np.array([1.0, rv_daily, rv_weekly, rv_monthly])
    return float(har_model.predict(X)[0])


# ---------------------------------------------------------------------------
# Forecast evaluation
# ---------------------------------------------------------------------------

def compute_qlike_loss(
    forecast: np.ndarray | float,
    realized: np.ndarray | float,
) -> np.ndarray:
    """Compute the QLIKE (quasi-likelihood) loss.

    .. math::

        L(h, RV) = \\frac{RV}{h} - \\log\\!\\left(\\frac{RV}{h}\\right) - 1

    The loss is zero when the forecast equals realized variance and strictly
    positive otherwise (by the inequality x − log x ≥ 1 for x > 0).

    Parameters
    ----------
    forecast:
        Variance forecast(s) h (strictly positive).
    realized:
        Realized variance(s) RV (strictly positive).

    Returns
    -------
    np.ndarray
        Element-wise QLIKE loss values (same shape as inputs).
    """
    forecast = np.asarray(forecast, dtype=np.float64)
    realized = np.asarray(realized, dtype=np.float64)
    ratio = realized / forecast
    return ratio - np.log(ratio) - 1.0


def diebold_mariano_test(
    loss1: np.ndarray,
    loss2: np.ndarray,
    max_lag: Optional[int] = None,
) -> tuple[float, float]:
    """Diebold-Mariano test for equal predictive accuracy (Harvey et al. 1997).

    Tests H₀: E[d_t] = 0 where d_t = L₁_t − L₂_t is the loss differential.
    Negative DM statistic indicates model 1 is more accurate than model 2.

    Long-run variance of d_t is estimated with the Newey-West Bartlett kernel
    using bandwidth ``floor(n^(1/3))``.

    Parameters
    ----------
    loss1:
        Loss series from model 1.
    loss2:
        Loss series from model 2 (same length as *loss1*).
    max_lag:
        HAC bandwidth L.  Defaults to ``floor(n^(1/3))``.

    Returns
    -------
    (dm_stat, p_value)
        DM test statistic and two-sided p-value under N(0,1).
    """
    loss1 = np.asarray(loss1, dtype=np.float64)
    loss2 = np.asarray(loss2, dtype=np.float64)
    if loss1.shape != loss2.shape:
        raise ValueError("loss1 and loss2 must have the same shape.")

    d = loss1 - loss2
    n = len(d)

    if max_lag is None:
        max_lag = int(np.floor(n ** (1.0 / 3.0)))

    d_mean = d.mean()
    d_centered = d - d_mean

    # Newey-West long-run variance estimate
    gamma_0 = np.mean(d_centered ** 2)
    lrv = gamma_0
    for k in range(1, max_lag + 1):
        w = 1.0 - k / (max_lag + 1.0)          # Bartlett weight
        gamma_k = np.mean(d_centered[k:] * d_centered[:-k])
        lrv += 2.0 * w * gamma_k

    # Guard against zero variance (identical loss series)
    if lrv <= 0.0:
        return (0.0, 1.0)

    var_d_mean = lrv / n
    dm_stat = d_mean / np.sqrt(var_d_mean)
    p_value = 2.0 * (1.0 - stats.norm.cdf(abs(dm_stat)))

    return (float(dm_stat), float(p_value))
