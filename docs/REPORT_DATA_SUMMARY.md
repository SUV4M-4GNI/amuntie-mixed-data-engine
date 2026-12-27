# Verified Experimental Data Summary — Compact A-MUNTIE (10 Seeds)

All numbers below were freshly measured in a single reproducible session (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, Python `3.14.8`, Windows 11 CPU) and logged verbatim in [results/run_log.txt](../results/run_log.txt).  
**Seeds (10):** `42, 7, 123, 2024, 99, 101, 202, 303, 404, 505` (minimum exact two-sided Wilcoxon `p = 0.00195`).

---

## 1. Synthetic Mixed-Data Benchmark (`data.py`, 700 train / 200 test, 35 labels = 5%)

Source: [metrics_synth_10seed.csv](../results/metrics_synth_10seed.csv), [wilcoxon_stats.json](../results/wilcoxon_stats.json), [synth_comparison.png](../figures/synth_comparison.png).

| Method | Labels | Split | Macro-F1 Mean ± SD (%) |
|---|---:|---|---:|
| `onehot_kmeans_0` (Baseline B1) | 0 | train | 95.00 ± 1.45 |
| `quantile_kmeans_0` (Baseline B2) | 0 | train | 97.07 ± 0.92 |
| `ours_uniform_0` (uniform ablation) | 0 | train | 94.01 ± 3.73 |
| **`ours_0` (A-MUNTIE full, `tau=0.15`)** | 0 | train | **97.48 ± 0.70** |
| `random_train` / `random_test` | 35 | unlab / test | 89.77 ± 4.08 / 89.60 ± 4.96 |
| `diverse_train` / `diverse_test` | 35 | unlab / test | 98.33 ± 0.78 / 98.20 ± 1.29 |
| `tworound_train` / `tworound_test` | 35 | unlab / test | 97.77 ± 1.43 / 97.77 ± 1.53 |
| `forest_test` (RandomForest, same labels) | 35 | test | 95.64 ± 2.37 |
| `logreg_test` (LogisticRegression, same labels) | 35 | test | 94.67 ± 2.15 |

**Exact Two-Sided Wilcoxon (Holm-Bonferroni):**
- `ours_0` vs `onehot_kmeans_0`: `+2.47 pp` (`10/0/0`, `p=0.00195`, `p_holm=0.01367`)
- `ours_0` vs `quantile_kmeans_0`: `+0.41 pp` (`7/0/3`, `p=0.13086`, `p_holm=0.13086` — not significant)
- `ours_0` vs `ours_uniform_0`: `+3.46 pp` (`9/0/1`, `p=0.00391`, `p_holm=0.01562`)
- `diverse_test` vs `random_test`: `+8.60 pp` (`10/0/0`, `p=0.00195`, `p_holm=0.01367`)
- `tworound_test` vs `random_test`: `+8.17 pp` (`10/0/0`, `p=0.00195`, `p_holm=0.01367`)
- `tworound_test` vs `forest_test`: `+2.13 pp` (`9/0/1`, `p=0.00977`, `p_holm=0.01953`)
- `tworound_test` vs `logreg_test`: `+3.10 pp` (`9/0/1`, `p=0.00391`, `p_holm=0.01562`)

**Missing + Unseen Corruption Curve (10 seeds, [missing_oov_robustness.csv](../results/missing_oov_robustness.csv)):** `0%`: `97.77 ± 1.53`, `10%`: `95.26 ± 1.61`, `20%`: `92.10 ± 2.57`, `30%`: `89.62 ± 2.96`.

---

## 2. Real Benchmarks (10 Seeds)

Sources: [results_nsl_10seed.csv](../results/results_nsl_10seed.csv), [results_business_10seed.csv](../results/results_business_10seed.csv), [wilcoxon_real_stats.json](../results/wilcoxon_real_stats.json), [real_benchmarks.png](../figures/real_benchmarks.png).

### 2a. Real NSL-KDD — 4-Class Attack Families (`Normal`, `DoS`, `Probe`, `R2L+U2R`)
Stratified `1,600` train (`KDDTrain+.txt`) / `600` test (`KDDTest+.txt`), `80` labels (5%).

| Method | Labels | Split | Macro-F1 Mean ± SD (%) |
|---|---:|---|---:|
| `onehot_kmeans_0` (Baseline B1) | 0 | train | 21.97 ± 1.37 |
| `quantile_kmeans_0` (Baseline B2) | 0 | train | 50.45 ± 1.85 |
| `ours_uniform_0` (uniform ablation) | 0 | train | 50.62 ± 1.71 |
| **`ours_0` (A-MUNTIE full, `tau=0.15`)** | 0 | train | **51.36 ± 1.21** |
| `random_train` / `random_test` | 80 | unlab / test | 66.05 ± 5.69 / 50.82 ± 4.14 |
| `diverse_train` / `diverse_test` | 80 | unlab / test | 77.47 ± 5.64 / 52.70 ± 3.90 |
| `tworound_train` / `tworound_test` | 80 | unlab / test | 71.23 ± 5.90 / 53.05 ± 3.14 |
| `forest_test` (RandomForest, same labels) | 80 | test | 52.89 ± 2.40 |
| **`logreg_test` (LogisticRegression, same labels)** | 80 | test | **56.21 ± 3.67** |

- `ours_0` vs `onehot_kmeans_0`: **`+29.38 pp`** (`10/0/0`, `p=0.00195`, `p_holm=0.01367`)
- `ours_0` vs `quantile_kmeans_0`: `+0.91 pp` (`7/0/3`, `p=0.16016`, `p_holm=0.65430` — not significant)
- `ours_0` vs `ours_uniform_0`: `+0.74 pp` (`7/0/3`, `p=0.27539`, `p_holm=0.82617` — not significant)
- `tworound_test` vs `forest_test`: `+0.16 pp` (`5/0/5`, `p=1.00000` — tie)
- `tworound_test` vs `logreg_test`: **`-3.16 pp`** (`1/0/9`, `p=0.00586`, `p_holm=0.03516` — **LogReg wins**; note `lbfgs` hit `max_iter=1000` convergence warning on heavy-tailed byte counts).

### 2b. Real Business Tabular Dataset — German Credit (`credit-g`, 2 Classes)
Cached locally at [credit_g.csv](../data/credit_g.csv); stratified `750` train / `250` test, `37` labels (5%).

| Method | Labels | Split | Macro-F1 Mean ± SD (%) |
|---|---:|---|---:|
| **`onehot_kmeans_0` (Baseline B1)** | 0 | train | **57.82 ± 0.90** |
| `quantile_kmeans_0` (Baseline B2) | 0 | train | 48.74 ± 1.97 |
| `ours_uniform_0` (uniform ablation) | 0 | train | 53.06 ± 4.73 |
| `ours_0` (A-MUNTIE full, `tau=0.15`) | 0 | train | 50.32 ± 1.66 |
| `random_train` / `random_test` | 37 | unlab / test | 54.63 ± 4.97 / 53.37 ± 4.30 |
| `diverse_train` / `diverse_test` | 37 | unlab / test | 54.15 ± 2.87 / 52.24 ± 3.93 |
| `tworound_train` / `tworound_test` | 37 | unlab / test | 51.61 ± 2.39 / 51.53 ± 4.73 |
| `forest_test` (RandomForest, same labels) | 37 | test | 52.26 ± 4.96 |
| **`logreg_test` (LogisticRegression, same labels)** | 37 | test | **59.32 ± 3.78** |

- **Honest negative finding:** `ours_0` lost to `onehot_kmeans_0` by **`-7.50 pp`** (`0/0/10`, `p=0.00195`, `p_holm=0.01367`), and `tworound_test` lost to `logreg_test` by **`-7.78 pp`** (`1/0/9`, `p=0.00391`, `p_holm=0.02344`). `ours_0` edged `quantile_kmeans_0` by `+1.58 pp` (`6/0/4`, `p=0.16016`).

---

## 3. Scalability & True OS Peak RSS ([scalability.csv](../results/scalability.csv))

Measured in isolated fresh subprocesses (`fit() + active_learn(50)` on single CPU thread):

| `n` | Regime | `feat_dim` → `proj_dim` | `fit_s` | `al50_s` | `total_s` | `peak_tracemalloc_mb` | `os_peak_rss_mb` (`peak_wset`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,000 | `full_kmeans+svd32` | 1,018 → 32 | 1.28 | 2.50 | 3.78 | 17.05 | 210.66 |
| 5,000 | `minibatch_kmeans+svd32` | 968 → 32 | 2.30 | 5.30 | 7.59 | 78.55 | 276.93 |
| 10,000 | `minibatch_kmeans+svd32` | 968 → 32 | 3.82 | 7.94 | 11.75 | 156.25 | 361.99 |
| 20,000 | `minibatch_kmeans+svd32` | 958 → 32 | 6.54 | 16.47 | **23.01** | **308.61** | **517.04** |

*(For reference, the baseline blueprint `n=20,000` took ~86 s / ~700 MB traced; the compact upgraded `amuntie.py` is ~3.7× faster and <2.3× less traced memory, well under the 30 s target.)*

---

## 4. Cardinality Capping Quality + Speed (`n=1,200`, [cardinality_audit.csv](../results/cardinality_audit.csv))

| `n_mv` | Mode | `feat_dim` | `fit_s` | `peak_tracemalloc_mb` | `rss_mb` | 0-Label Macro-F1 (%) | ARI |
|---:|---|---:|---:|---:|---:|---:|---:|
| 15 | uncapped | 1,158 | 1.57 | 23.05 | 214.75 | 97.13 | 0.9228 |
| 15 | `capped_15` | 1,158 | 1.28 | 22.64 | 216.59 | 97.13 | 0.9228 |
| 50 | uncapped | 1,488 | 1.48 | 28.80 | 219.69 | 96.86 | 0.9169 |
| 50 | `capped_15` | 1,158 | 1.15 | 22.62 | 217.44 | 97.10 | 0.9234 |
| 100 | uncapped | 1,578 | 1.48 | 30.57 | 222.80 | 96.94 | 0.9191 |
| 100 | `capped_15` | 1,158 | 1.22 | 22.61 | 218.05 | **97.40** | **0.9288** |

---

## 5. Real & Subtle Drift Calibration (10 Seeds, [drift_results.json](../results/drift_results.json))

- **Real NSL-KDD (4-class attack families):**
  - Control holdout: **`none` 10/10** (`js=0.024/0.059`, `unseen_delta=+0.009`, `rare=0.178`, **`oov=0.004`**)
  - Missing/OOV spike: **`missing_or_oov_spike` 10/10** (`js=0.024/0.059`, `unseen_delta=+0.253`, `rare=0.146`, **`oov=0.204`**)
  - Real `KDDTest+` shift: **`distribution_shift` 10/10** (`js=0.085/0.059`, `unseen_delta=+0.022`, `rare=0.134`, `oov=0.008`)
- **Gradual/subtle shift sensitivity (`data.py`, 10 seeds):**
  - `0%` shifted: `none` 10/10 (`js=0.044/0.071`, `oov=0.031`)
  - `10%` shifted: `none` 10/10 (`js=0.056/0.071` — below threshold, honest sensitivity floor)
  - `20%` shifted: `distribution_shift` **9/10**, `none` 1/10 (`js=0.081/0.071`)
  - `30%` shifted: `distribution_shift` **10/10** (`js=0.104/0.071`)
  - `100%` shifted: `distribution_shift` **10/10** (`js=0.313/0.071`)

---

## 6. Explanation Faithfulness & Live Prototype ([explanations_sample.json](../results/explanations_sample.json))

- **60-row faithfulness check (top-3 vs. random-3 columns):**
  - Baseline **mode/median masking:** top-3 mean confidence drop **`0.6103`** vs. random-3 **`0.2524`** (**2.42× larger drop**)
  - `<MISSING>` token injection: top-3 `0.3736` vs. random-3 `0.3287` (confounded by injecting out-of-distribution `<MISSING>` tokens; reported for transparency)
- **Live reloaded prototype:** `demo_artifacts/compact_prototype.joblib` (`5.97 MB`), single-row `predict() + explain()` latency on an unseen row with `<MISSING>` + `<OOV>`: **`20.92 ms`**.

---

## 7. Honest Limitations (Including Blueprint Section 6)

1. Design choices (equal weight per column, representative querying) were guided by synthetic experiments; real NSL-KDD and `credit-g` provide the independent tests.
2. **A-MUNTIE does not universally win:** On `credit-g`, `OHE + RobustScaler + KMeans` (`57.82%`) and `LogisticRegression` (`59.32%`) decisively beat A-MUNTIE. On NSL-KDD, `LogisticRegression` (`56.21%`) beat `tworound_test` (`53.05%`) at 5% labels. As noted in the blueprint, on a noisier variant of `data.py` (5 other seeds), 0-label F1 was `84.4` vs `87.9` for one-hot + k-means.
3. Automatic cluster count `_pick_k()` matched true `k` in only about half of synthetic trials in the blueprint; pass `k` explicitly when known and treat `_pick_k()` as experimental.
4. Gradual distribution shift below ~15% mixed rows is below the conservative 99th-percentile + margin JS threshold (`10%` shifted flagged `0/10`, `20%` flagged `9/10`).
5. Dropped from the legacy 1,821-line version: `HDBSCAN`, `SpectralClustering`, dense `(n, n)` co-association matrix, silhouette gate, and separate helper classes (`SafeCategoricalEncoder`, `ConsensusEnsemble`, `KernelSpaceBlock`).
