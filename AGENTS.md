# AGENTS.md – LM-GARCH Project Knowledge

## Project Purpose
Numerical experiments for the LM-GARCH (Long-Memory GARCH) stability
diagnostics paper.  Four experiments (exp_1 through exp_4) cover:
stability-threshold mapping, Monte Carlo simulation of local Whittle,
empirical estimation on six assets, and out-of-sample forecast comparison.

---

## Repository Layout

```
src/benchmarks.py       – GARCH/HAR-RV fitting, QLIKE, DM test
src/data_loader.py      – asset CSV loader + GARCH synthetic DGP fallback
src/lm_garch.py         – LM-GARCH simulate/filter/fit (pre-existing)
src/local_whittle.py    – local Whittle estimator (pre-existing)
src/stability.py        – stability threshold γ* (pre-existing)
exp/exp_1_stability.py  – stability surface (pre-existing)
exp/exp_2_simulation.py – Monte Carlo (pre-existing)
exp/exp_3_empirical.py  – empirical estimation (created in session)
exp/exp_4_forecast.py   – OOS forecast comparison (created in session)
tests/test_benchmarks.py – 38 pytest tests (all pass)
tests/test_stability.py – pre-existing stability tests
conftest.py             – adds project root to sys.path for pytest
```

---

## Critical Module Interfaces (pre-existing src/ files)

### src/lm_garch.py
Model: σ²_t = μ + X_{t-1},  X_t = X_{t-1}·r_t^p + ξ·η²_t,  η_t = σ_t·ε_t

```python
# IMPORTANT: takes eta (demeaned returns), NOT raw returns
fit_lm_garch(eta, p, tau, n_starts=10)
# Returns: {'params': {'mu', 'xi', 'gamma'}, 'loglik', 'convergence', 'theta'}

filter_lm_garch(eta, mu, xi, gamma, p, tau)
# Returns: (sigma2, X, c)  – all shape (n,)
# One-step-ahead forecast: mu + X[-1]

simulate_lm_garch(mu, xi, gamma, p, tau, n, n_burn, seed)
# Returns: {'eta', 'sigma2', 'X', 'c', 'failed'}  – n_burn is REQUIRED
```

### src/local_whittle.py
```python
estimate_local_whittle(y, m=None, a=0.65, d_bounds=(-0.4, 0.99))
# Function name is estimate_local_whittle, NOT local_whittle_estimator
# m keyword arg (not positional); if None, uses floor(n^a)
```

### src/stability.py
```python
find_gamma_star(p, xi, tau, gamma_min=1e-2, gamma_max=500.0, n_scan=120)
# Function name is find_gamma_star, NOT compute_gamma_star
# arg order: (p, xi, tau)
```

---

## Fixed Hyperparameters (experiments 3 & 4)
- p = 1.2  (long-memory exponent)
- τ = 1.0  (shift parameter)
- Local Whittle bandwidth m = floor(n^0.65)
- Re-estimation frequency (exp_4): every 250 out-of-sample steps
- Train/test split (exp_4): 70 % / 30 %

---

## Asset List
`['SPX', 'FTSE', 'DAX', 'N225', 'KS11', 'BTC']` – 6 assets

Real data: Oxford-Man Realized Library CSV → `data/<TICKER>.csv`
Columns needed: `date`, `return`, `realized_variance`
If file absent → falls back to GARCH(1,1) synthetic DGP (n=4500, seed=42).

---

## Running Tests
```bash
cd /workspace/project
pytest tests/               # 38 tests, ~1.5 s
```

## Running Experiments
```bash
python exp/exp_3_empirical.py   # ~minutes per asset (100 sim paths each)
python exp/exp_4_forecast.py    # ~minutes per asset (expanding window)
```
Results saved to `results/`.

---

## src/stability.py — Numerical Details

### Gauss-Hermite quadrature for E[f(U)], U ~ χ²(1)
compute_Lambda and compute_ell both use 100-node Gauss-Hermite quadrature via the
substitution U = 2w², so U-values become `2 * nodes²` and weights are `W_i / sqrt(π)`.
This is ~100× faster than scipy.integrate.quad and avoids scipy.stats overhead.

```python
_GH_NODES, _GH_WEIGHTS = roots_hermite(100)
_GH_U = 2.0 * _GH_NODES**2            # χ²(1) samples
_GH_W_SCALED = _GH_WEIGHTS / sqrt(π)  # pre-scaled weights
# E[f(U)] = np.dot(_GH_W_SCALED, f(_GH_U))
```

### compute_J / compute_J_min — nested optimisation
Expensive: minimize_scalar (λ) → minimize_scalar (c) → Lambda (fast GH).
Use c_max=1e3 (default) not 1e5 to keep bounded search tractable.

### find_c_star scan parameters
n_scan=600, c_max_factor=1e5 — generous but safe for all grid configs.
For all 24 (p, ξ) grid points the zero is found without error.

### γ* grid results (τ=1, for reference)
p=1.1: 5.42, 2.03, 0.91, 0.55, 0.36, 0.31  (ξ=0.10→1.10)
p=1.2: 6.22, 2.35, 1.07, 0.65, 0.44, 0.38
p=1.5: 8.72, 3.36, 1.58, 0.98, 0.68, 0.59
p=2.0: 13.17, 5.17, 2.49, 1.58, 1.12, 0.99

---

## LM-GARCH initialisation (filter / simulate)
Both start from X_0=0, c_0=γ. At t=1 with X_0=0, the c_t formula gives c_1=γ exactly
(the 0/0 case is guarded with `c_t = gamma` when denominator=0). The filter and simulate
σ²_t arrays will NOT match unless the filter also starts from the post-burn state.

---

## Key Implementation Notes

1. **compute_gaussian_qloglik(eta, sigma2)** = -(½) Σ[log σ²_t + η²_t/σ²_t]
   (excludes −n/2·log(2π) constant; consistent with fit_lm_garch['loglik'])

2. **QLIKE loss**: L(h, RV) = RV/h − log(RV/h) − 1  (≥0, =0 iff h=RV)

3. **DM test**: HAC bandwidth = floor(n_out^(1/3)); negative stat = LM wins

4. **FIGARCH**: try `arch_model(…, vol='FIGARCH')` first, then
   `arch.univariate.FIGARCH`; gracefully `raise NotImplementedError` if absent.

5. **HAR-RV**: predict RV_{t+1} from [1, RV_t, mean(RV_{t-4:t}), mean(RV_{t-21:t})]
   using statsmodels OLS.  Minimum history: 22 obs for monthly component.
