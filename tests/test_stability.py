"""
Pytest tests for src.stability, src.lm_garch, and src.local_whittle.

Run with:
    pytest tests/test_stability.py -v
"""

import pytest
import numpy as np

from src.stability import (
    compute_r,
    compute_kappa_star,
    compute_h,
    compute_S,
    compute_Lambda,
    find_c_star,
    compute_rho_star,
    compute_ell,
    find_gamma_star,
    P_GRID,
    XI_GRID,
    TAU_DEFAULT,
)
from src.lm_garch import simulate_lm_garch, filter_lm_garch, fit_lm_garch
from src.local_whittle import estimate_local_whittle


# ---------------------------------------------------------------------------
# Fixtures / shared params
# ---------------------------------------------------------------------------

TAU = TAU_DEFAULT  # = 1.0
# Lightweight parameter pairs for fast spot-checks
PARAM_PAIRS = [
    pytest.param(1.2, 0.50, id="p=1.2,xi=0.50"),
    pytest.param(1.5, 0.25, id="p=1.5,xi=0.25"),
    pytest.param(2.0, 1.00, id="p=2.0,xi=1.00"),
]


# ===========================================================================
# src.stability tests
# ===========================================================================


class TestComputeR:
    """test_r_properties: r(c) = c/(c+τ), r(γ)=γ/(γ+τ), 0 < r < 1."""

    @pytest.mark.parametrize("c,tau", [(1.0, 1.0), (3.5, 1.0), (10.0, 2.0)])
    def test_formula(self, c: float, tau: float) -> None:
        r = compute_r(c, tau)
        assert abs(r - c / (c + tau)) < 1e-14

    @pytest.mark.parametrize("gamma,tau", [(1.0, 1.0), (2.5, 1.0), (0.5, 2.0)])
    def test_at_gamma(self, gamma: float, tau: float) -> None:
        r = compute_r(gamma, tau)
        expected = gamma / (gamma + tau)
        assert abs(r - expected) < 1e-14

    @pytest.mark.parametrize("c", [0.1, 1.0, 5.0, 100.0])
    def test_in_unit_interval(self, c: float) -> None:
        r = compute_r(c, TAU)
        assert 0.0 < r < 1.0

    def test_invalid_c_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_r(-1.0, TAU)

    def test_invalid_tau_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_r(1.0, -1.0)


class TestComputeH:
    """test_h_positive: h(κ) > 0 for κ > 0."""

    @pytest.mark.parametrize("kappa", [1e-6, 0.01, 0.5, 1.0, 10.0, 1000.0])
    def test_positive(self, kappa: float) -> None:
        assert compute_h(kappa) > 0.0

    def test_finite(self) -> None:
        for kappa in [1e-4, 1.0, 100.0]:
            assert np.isfinite(compute_h(kappa))

    def test_large_kappa_approx(self) -> None:
        """For large κ, h(κ) ≈ 1/κ."""
        kappa = 1e4
        assert abs(compute_h(kappa) - 1.0 / kappa) < 1e-6

    def test_invalid_kappa_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_h(0.0)
        with pytest.raises(ValueError):
            compute_h(-1.0)


class TestComputeS:
    """test_S_at_gamma_positive and test_S_large_c_negative."""

    @pytest.mark.parametrize("p,xi", [(p, xi) for p, xi in [(1.2, 0.50), (1.5, 0.25), (2.0, 1.0)]])
    def test_at_gamma_positive(self, p: float, xi: float) -> None:
        """S(γ) > 0 for all valid params."""
        gamma = 2.0
        s = compute_S(gamma, gamma, p, xi, TAU)
        assert s > 0.0, f"S(γ) = {s} should be > 0 for p={p}, ξ={xi}"

    @pytest.mark.parametrize("p,xi", [(1.2, 0.50), (1.5, 0.25), (2.0, 1.0)])
    def test_large_c_negative(self, p: float, xi: float) -> None:
        """S(c) < 0 for sufficiently large c."""
        gamma = 2.0
        c_large = gamma * 1e4
        s = compute_S(c_large, gamma, p, xi, TAU)
        assert s < 0.0, f"S(large c) = {s} should be < 0 for p={p}, ξ={xi}"

    def test_c_below_gamma_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_S(0.5, 1.0, 1.2, 0.50, TAU)


class TestComputeLambda:
    """test_Lambda_nondecreasing: Λ(c) is nondecreasing in c."""

    @pytest.mark.parametrize("p,xi", [(1.2, 0.50), (1.5, 0.75), (2.0, 0.25)])
    def test_nondecreasing(self, p: float, xi: float) -> None:
        gamma = 2.0
        c_vals = np.linspace(gamma, gamma * 6, 8)
        Lambda_vals = [compute_Lambda(c, gamma, p, xi, TAU) for c in c_vals]
        for i in range(len(Lambda_vals) - 1):
            assert Lambda_vals[i] <= Lambda_vals[i + 1] + 1e-6, (
                f"Λ not nondecreasing at c={c_vals[i]:.2f} vs {c_vals[i+1]:.2f}: "
                f"Λ={Lambda_vals[i]:.6f} > {Lambda_vals[i+1]:.6f}"
            )

    def test_finite(self) -> None:
        gamma = 2.0
        val = compute_Lambda(gamma, gamma, 1.2, 0.50, TAU)
        assert np.isfinite(val)


class TestFindCStar:
    """c*(γ) is the first zero of S(c) on [γ, ∞)."""

    @pytest.mark.parametrize("p,xi", [(1.2, 0.50), (1.5, 0.25)])
    def test_S_zero_at_c_star(self, p: float, xi: float) -> None:
        gamma = 2.0
        c_star = find_c_star(gamma, p, xi, TAU)
        s = compute_S(c_star, gamma, p, xi, TAU)
        assert abs(s) < 1e-6, f"|S(c*)| = {abs(s):.2e} should be < 1e-6"

    @pytest.mark.parametrize("p,xi", [(1.2, 0.50), (2.0, 1.0)])
    def test_c_star_geq_gamma(self, p: float, xi: float) -> None:
        gamma = 1.5
        c_star = find_c_star(gamma, p, xi, TAU)
        assert c_star >= gamma


class TestComputeEll:
    """ℓ(γ) is the stability criterion."""

    @pytest.mark.parametrize("p,xi", [(1.2, 0.50), (1.5, 0.25)])
    def test_ell_sign_change(self, p: float, xi: float) -> None:
        """test_ell_sign_change: ℓ(γ) changes sign around γ*."""
        gamma_star = find_gamma_star(p, xi, TAU)
        ell_lo = compute_ell(gamma_star * 0.3, p, xi, TAU)
        ell_hi = compute_ell(gamma_star * 3.0, p, xi, TAU)
        assert ell_lo < 0.0, f"ℓ(0.3 γ*) = {ell_lo:.4f} should be < 0"
        assert ell_hi > 0.0, f"ℓ(3 γ*) = {ell_hi:.4f} should be > 0"

    def test_ell_at_gamma_star_near_zero(self) -> None:
        gs = find_gamma_star(1.2, 0.50, TAU)
        assert abs(compute_ell(gs, 1.2, 0.50, TAU)) < 1e-5


class TestFindGammaStar:
    """test_gamma_star_known_case and test_gamma_star_grid."""

    def test_gamma_star_known_case(self) -> None:
        """For p=1.2, ξ=0.50, τ=1, γ* should be around 2–4."""
        gs = find_gamma_star(1.2, 0.50, TAU)
        assert 1.0 < gs < 8.0, f"γ* = {gs:.4f} is outside the expected range (1, 8)"

    def test_gamma_star_positive(self) -> None:
        gs = find_gamma_star(1.5, 0.75, TAU)
        assert gs > 0.0

    @pytest.mark.parametrize("p", P_GRID)
    @pytest.mark.parametrize("xi", XI_GRID)
    def test_gamma_star_grid(self, p: float, xi: float) -> None:
        """test_gamma_star_grid: γ* is positive and finite for every grid point."""
        gs = find_gamma_star(p, xi, TAU)
        assert np.isfinite(gs), f"γ* is not finite for p={p}, ξ={xi}"
        assert gs > 0.0, f"γ* ≤ 0 for p={p}, ξ={xi}"


# ===========================================================================
# src.lm_garch tests
# ===========================================================================


class TestSimulateLmGarch:
    """test_simulate_lm_garch_shape and test_simulate_lm_garch_positivity."""

    # Small n for speed
    MU, XI, GAMMA, P, TAU_V, N, N_BURN = 0.01, 0.50, 2.0, 1.2, 1.0, 200, 50

    def _simulate(self, seed: int = 0) -> dict:
        return simulate_lm_garch(
            self.MU, self.XI, self.GAMMA, self.P, self.TAU_V,
            self.N, self.N_BURN, seed,
        )

    def test_shape(self) -> None:
        """Output arrays all have shape (n,)."""
        result = self._simulate()
        for key in ("eta", "sigma2", "X", "c"):
            assert result[key].shape == (self.N,), (
                f"Key '{key}' has shape {result[key].shape}, expected ({self.N},)"
            )

    def test_sigma2_positive(self) -> None:
        """σ²_t > 0 for all t."""
        result = self._simulate()
        assert np.all(result["sigma2"] > 0.0), "Some σ²_t ≤ 0"

    def test_c_geq_gamma(self) -> None:
        """c_t ≥ γ for all t."""
        result = self._simulate()
        assert np.all(result["c"] >= self.GAMMA - 1e-12), (
            f"Some c_t < γ={self.GAMMA}"
        )

    def test_X_nonnegative(self) -> None:
        """X_t ≥ 0 for all t."""
        result = self._simulate()
        assert np.all(result["X"] >= 0.0), "Some X_t < 0"

    def test_failed_flag_false_normal(self) -> None:
        """No failure flag for standard parameters."""
        result = self._simulate()
        assert result["failed"] is False

    def test_different_seeds_differ(self) -> None:
        r1 = self._simulate(seed=0)
        r2 = self._simulate(seed=1)
        assert not np.allclose(r1["eta"], r2["eta"])

    def test_same_seed_reproduces(self) -> None:
        r1 = self._simulate(seed=42)
        r2 = self._simulate(seed=42)
        np.testing.assert_array_equal(r1["eta"], r2["eta"])

    @pytest.mark.parametrize("p,xi", [(1.1, 0.10), (2.0, 1.10)])
    def test_positivity_various_params(self, p: float, xi: float) -> None:
        result = simulate_lm_garch(0.01, xi, 2.0, p, TAU, 100, 20, seed=0)
        assert np.all(result["sigma2"] > 0.0)
        assert np.all(result["c"] >= 2.0 - 1e-12)


class TestFilterLmGarch:
    """Basic filter correctness checks."""

    def test_filter_shape(self) -> None:
        eta = np.random.default_rng(0).standard_normal(50) * 0.1
        sigma2, X, c = filter_lm_garch(eta, 0.01, 0.5, 2.0, 1.2, 1.0)
        assert sigma2.shape == eta.shape
        assert X.shape == eta.shape
        assert c.shape == eta.shape

    def test_filter_sigma2_positive(self) -> None:
        eta = np.random.default_rng(1).standard_normal(100) * 0.1
        sigma2, _, _ = filter_lm_garch(eta, 0.01, 0.5, 2.0, 1.2, 1.0)
        assert np.all(sigma2 > 0.0)

    def test_filter_c_geq_gamma(self) -> None:
        eta = np.random.default_rng(2).standard_normal(100) * 0.1
        gamma = 2.0
        _, _, c = filter_lm_garch(eta, 0.01, 0.5, gamma, 1.2, 1.0)
        assert np.all(c >= gamma - 1e-12)

    def test_filter_consistent_with_zero_eta(self) -> None:
        """With η_t ≡ 0 the filter collapses to X_t = 0, σ²_t = μ for all t."""
        n = 50
        mu, xi, gamma, p, tau = 0.05, 0.5, 2.0, 1.2, 1.0
        eta = np.zeros(n)
        sigma2, X, c = filter_lm_garch(eta, mu, xi, gamma, p, tau)
        # X_t = X_{t-1} * r^p + ξ * 0 = 0 for all t (since X_0=0)
        np.testing.assert_allclose(sigma2, mu, rtol=1e-12)
        np.testing.assert_allclose(X, 0.0, atol=1e-15)


# ===========================================================================
# src.local_whittle tests
# ===========================================================================


class TestLocalWhittle:
    """test_local_whittle_bounds and test_local_whittle_iid."""

    def test_bounds_iid(self) -> None:
        """test_local_whittle_bounds: d̂ ∈ (-0.4, 0.99) for iid noise."""
        rng = np.random.default_rng(0)
        y = rng.standard_normal(2000)
        y -= y.mean()
        d_hat = estimate_local_whittle(y)
        assert -0.4 <= d_hat <= 0.99, f"d̂ = {d_hat:.4f} out of bounds"

    def test_local_whittle_iid(self) -> None:
        """test_local_whittle_iid: for iid white noise, d̂ ≈ 0."""
        rng = np.random.default_rng(123)
        y = rng.standard_normal(5000)
        y -= y.mean()
        d_hat = estimate_local_whittle(y)
        assert abs(d_hat) < 0.25, (
            f"d̂ = {d_hat:.4f} for iid noise — expected |d̂| < 0.25"
        )

    @pytest.mark.parametrize("a", [0.55, 0.60, 0.65, 0.70])
    def test_bandwidth_variants(self, a: float) -> None:
        """Estimate with various bandwidth exponents, all in bounds."""
        rng = np.random.default_rng(42)
        y = rng.standard_normal(3000)
        y -= y.mean()
        d_hat = estimate_local_whittle(y, a=a)
        assert -0.4 <= d_hat <= 0.99

    def test_explicit_m(self) -> None:
        """Passing explicit m gives a valid estimate."""
        rng = np.random.default_rng(7)
        y = rng.standard_normal(1000)
        y -= y.mean()
        d_hat = estimate_local_whittle(y, m=30)
        assert -0.4 <= d_hat <= 0.99

    def test_long_memory_positive_d(self) -> None:
        """A fractionally-integrated series should yield d̂ > 0."""
        rng = np.random.default_rng(0)
        n = 4000
        # Construct a rough I(d) process via Hosking's method-of-moments
        # approximation: ARFIMA(0,d,0) with d=0.3 using truncated MA
        d_true = 0.30
        eps = rng.standard_normal(n + 200)
        ma_order = 200
        k = np.arange(1, ma_order + 1, dtype=np.float64)
        # psi_k = Γ(k+d) / (Γ(d) Γ(k+1))  (approximated via log-gamma)
        from scipy.special import gammaln
        log_psi = gammaln(k + d_true) - gammaln(d_true) - gammaln(k + 1)
        psi = np.exp(log_psi)
        y = eps[ma_order:]
        for j in range(1, ma_order + 1):
            y = y + psi[j - 1] * eps[ma_order - j: n + ma_order - j]
        y = y[:n]
        y -= y.mean()
        d_hat = estimate_local_whittle(y)
        assert d_hat > 0.05, f"d̂ = {d_hat:.4f} should be positive for d_true={d_true}"
