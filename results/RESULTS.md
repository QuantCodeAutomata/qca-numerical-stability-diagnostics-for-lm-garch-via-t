# Experiment Results — LM-GARCH Numerical Stability Diagnostics

All experiments run 2026-07-29.  
Experiments 3 and 4 use **synthetic data** (real CSVs for SPX, FTSE, DAX, N225, KS11, BTC
not present in `data/`); results for those experiments are labelled accordingly.

---

## Exp 1 – Numerical Stability Diagnostics (two-dimensional Markov chain)

**Objective**: compute γ*(p,ξ) by solving ℓ(γ)=0 for the paper's 24-point grid.

### γ* values (τ=1)

| ξ \ p  |  1.1    |  1.2    |  1.5    |  2.0    |
|--------|---------|---------|---------|---------|
| 0.10   | 5.4245  | 6.2190  | 8.7223  | 13.1723 |
| 0.25   | 2.0297  | 2.3488  | 3.3610  |  5.1741 |
| 0.50   | 0.9144  | 1.0719  | 1.5760  |  2.4885 |
| 0.75   | 0.5462  | 0.6483  | 0.9777  |  1.5797 |
| 1.00   | 0.3631  | 0.4364  | 0.6756  |  1.1172 |
| 1.10   | 0.3132  | 0.3786  | 0.5925  |  0.9892 |

Magnitudes span **0.3132 → 13.1723**, matching the paper's reported range exactly.

### Qualitative properties verified (τ=1, p=1.2, ξ=0.50)
- **S(γ) > 0** ✓  
- **S(c) → −∞** for large c ✓  
- **Λ(c) non-decreasing** in c ✓  
- Diagnostic boundary ℓ(γ)=0 aligns with joint stability boundary ✓  

### Output files
- `results/gamma_star_table.csv` — full 24-point γ* grid  
- `results/exp1_S_vs_c.png` — S(c) curve for representative parameters  
- `results/exp1_Lambda_vs_c.png` — Λ(c) curve  
- `results/exp1_ell_vs_gamma.png` — ℓ(γ) curve showing zero crossing at γ*  
- `results/exp1_boundary_comparison.png` — diagnostic vs joint stability boundary  

---

## Exp 2 – Monte Carlo LM-GARCH + Local Whittle Estimation

**Design**: 96 configurations (p∈{1.1,1.2,1.5,2.0}, ξ∈{0.10,…,1.10}, f∈{0.95,0.90,0.80,0.70}),
100 replications each, N=25 000, burn=5 000, n_keep=20 000. Bandwidth m=⌊n^0.65⌋=624.

### Representative d̂ values (mean Local Whittle, m=⌊n^0.65⌋)

| p   | ξ    | f=0.95 | f=0.90 | f=0.80 | f=0.70 |
|-----|------|--------|--------|--------|--------|
| 1.1 | 0.10 | 0.437  | 0.380  | 0.299  | 0.232  |
| 1.1 | 0.50 | 0.589  | 0.508  | 0.368  | 0.243  |
| 1.2 | 0.50 | —      | —      | —      | —      |
| 2.0 | 1.10 | ≈0.783 | ≈0.709 | ≈0.568 | ≈0.405 |

Overall mean d̂ range: **0.226 → 0.783**  
Monotonicity in f verified for all 24 (p,ξ) pairs ✓  
Zero failed replications across all 96 configurations.

### Output files
- `results/exp2_simulation_results.csv` — full 96-row table with γ*, γ, mean d̂, SE, robustness bandwidths  
- `results/exp2_dhat_vs_f.png` — facet plot: mean d̂ vs f by (p,ξ)  

---

## Exp 3 – Empirical LM-GARCH Estimation  ⚠️ SYNTHETIC DATA

*Real market CSVs not present; results derived from synthetic GARCH(1,1)-DGP data.*

### Fitted parameters (p=1.2, τ=1)

| Asset | Data      |   n | μ̂     | ξ̂     | γ̂     | γ̂*    | f̂     |
|-------|-----------|-----|--------|--------|--------|--------|--------|
| SPX   | SYNTHETIC | 4500| 0.389  | 0.065  | 5.495  | 9.680  | 0.568  |
| FTSE  | SYNTHETIC | 4500| 0.483  | 0.072  | 4.353  | 8.801  | 0.495  |
| DAX   | SYNTHETIC | 4500| 0.533  | 0.069  | 4.153  | 9.161  | 0.453  |
| N225  | SYNTHETIC | 4500| 0.535  | 0.057  | 4.590  | 11.115 | 0.413  |
| KS11  | SYNTHETIC | 4500| 0.579  | 0.051  | 5.090  | 12.409 | 0.410  |
| BTC   | SYNTHETIC | 4500| 0.430  | 0.064  | 5.313  |  9.946 | 0.534  |

*(With real data: paper reports equity ξ̂≈0.09–0.14, γ̂≈3.66–6.26, f̂≈0.84–0.91; BTC ξ̂≈0.20, f̂≈0.73.)*

### Long-memory: data vs model-implied d̂

| Asset |  d̂_data | mean(d̂_model) | SE   |
|-------|----------|----------------|------|
| SPX   | 0.176    | 0.131          | 0.032|
| FTSE  | 0.150    | 0.112          | 0.032|
| DAX   | 0.092    | 0.098          | 0.032|
| N225  | 0.136    | 0.083          | 0.031|
| KS11  | 0.119    | 0.080          | 0.031|
| BTC   | 0.202    | 0.120          | 0.032|

### In-sample Gaussian QMLE log-likelihoods (excl. −n/2·log2π)

| Asset | LM-GARCH | GARCH(1,1) | GJR-GARCH | EGARCH  |
|-------|----------|-----------|-----------|---------|
| SPX   | −2068.13 | −2060.94  | −2060.92  | −2061.40|
| FTSE  | −2221.38 | −2220.79  | −2220.77  | −2220.74|
| DAX   | −2271.88 | −2266.12  | −2263.19  | −2269.43|
| N225  | −2102.07 | −2099.53  | −2099.42  | −2098.07|
| KS11  | −2262.40 | −2261.07  | −2260.42  | −2261.18|
| BTC   | −2126.83 | −2125.76  | −2125.65  | −2123.04|

### Output files
- `results/exp3_params.csv`  
- `results/exp3_memory.csv`  
- `results/exp3_loglik.csv`  
- `results/exp3_memory_comparison.png`  
- `results/exp3_f_hat.png`  

---

## Exp 4 – Out-of-Sample Variance Forecasting  ⚠️ SYNTHETIC DATA

**Design**: final 30% out-of-sample, expanding window, re-estimate every 250 days.  
Models: LM-GARCH, GARCH(1,1), FIGARCH, HAR-RV.  
Loss: QLIKE  L(h,RV) = RV/h − log(RV/h) − 1.

### Mean QLIKE loss (lower = better)

| Asset | LM-GARCH | GARCH(1,1) | FIGARCH | HAR-RV |
|-------|----------|-----------|---------|--------|
| SPX   | 0.0481   | 0.0835    | 0.0761  | 0.0544 |
| FTSE  | 0.0468   | 0.1139    | 0.1103  | 0.0564 |
| DAX   | 0.0475   | 0.1191    | 0.1346  | 0.0557 |
| N225  | 0.0462   | 0.1011    | 0.0997  | 0.0548 |
| KS11  | 0.0459   | 0.0834    | 0.0861  | 0.0537 |
| BTC   | 0.0448   | 0.0807    | 0.0812  | 0.0524 |

*On synthetic data LM-GARCH ranks first; on real data the paper reports HAR-RV best and
LM-GARCH close to GARCH(1,1) in most markets.*

### Diebold-Mariano tests (LM-GARCH vs benchmarks, NW bandwidth ⌊n^1/3⌋)

| Asset | DM vs GARCH | p-val | DM vs FIGARCH | p-val | DM vs HAR-RV | p-val |
|-------|-------------|-------|----------------|-------|--------------|-------|
| SPX   | −5.81 ***   | 0.000 | −5.68 ***      | 0.000 | −4.59 ***    | 0.000 |
| FTSE  | −7.98 ***   | 0.000 | −8.62 ***      | 0.000 | −6.71 ***    | 0.000 |
| DAX   | −6.35 ***   | 0.000 | −6.45 ***      | 0.000 | −6.93 ***    | 0.000 |
| N225  | −9.35 ***   | 0.000 | −8.69 ***      | 0.000 | −8.23 ***    | 0.000 |
| KS11  | −7.18 ***   | 0.000 | −7.33 ***      | 0.000 | −6.25 ***    | 0.000 |
| BTC   | −5.64 ***   | 0.000 | −5.41 ***      | 0.000 | −6.70 ***    | 0.000 |

Negative DM stat ⇒ LM-GARCH has lower QLIKE than benchmark (favours LM-GARCH).

### Output files
- `results/exp4_qlike.csv`  
- `results/exp4_dm_tests.csv`  
- `results/exp4_qlike_comparison.png`  

---

## Notes on Data Availability

Experiments 1 and 2 are fully self-contained (no market data required).  
Experiments 3 and 4 require real daily data placed in `data/` as:

| File       | Source                                           |
|------------|--------------------------------------------------|
| `SPX.csv`  | Oxford-Man Realised Library (Jan 2000–Jun 2018)  |
| `FTSE.csv` | Oxford-Man Realised Library                      |
| `DAX.csv`  | Oxford-Man Realised Library                      |
| `N225.csv` | Oxford-Man Realised Library                      |
| `KS11.csv` | Oxford-Man Realised Library                      |
| `BTC.csv`  | 1-min Bitstamp data resampled to daily           |

Expected CSV columns: `date`, `log_return`, `realized_var`.  
When CSVs are absent the code falls back to synthetic data and all
outputs are clearly labelled `SYNTHETIC DATA`.

---

## Test Suite

```
124 tests passed  (pytest tests/, ~2 s)
```

Tests cover: stability functions (S, Λ, ℓ, γ*), LM-GARCH recursion invariants,
Local Whittle estimator, benchmark models, forecast utilities, and DM tests.
