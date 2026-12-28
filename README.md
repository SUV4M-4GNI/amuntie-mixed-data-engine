# Compact A-MUNTIE

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Compute: CPU-Only](https://img.shields.io/badge/compute-CPU--only-0d9488.svg)](amuntie.py)
[![UI: Streamlit](https://img.shields.io/badge/dashboard-Streamlit-ff4b4b.svg)](app.py)

A compact, 347-line CPU-only implementation of mixed-data coupling learning with representative active labelling, sparse kNN label propagation, row-level explanations, and calibrated drift checks, paired with a 4-tab Streamlit dashboard (`app.py`).
Built as a final-year project extending **UNTIE** (Zhu, Cao, & Yin, *IEEE TPAMI* 2020; arXiv:2007.10720).

---

## Standard Pipeline vs. Compact A-MUNTIE

Only confirmed, code-verified differences are listed below:

| Aspect | Standard Pipeline (`run.py` Baselines) | Compact A-MUNTIE (`amuntie.py`) |
|---|---|---|
| Categorical encoding | One-hot encoding (`pd.get_dummies`) | Smoothed intra/inter coupling tables with explicit `<MISSING>`, `<RARE>`, and `<OOV>` tokens (`max_card=15`) |
| Numeric features | Median imputation + IQR (`RobustScaler`) or `QuantileTransformer` | Median/IQR scaling, 5 quantile bins for couplings, raw block, and 32-landmark RBF blocks |
| Higher-order interactions | None | Top `n_pairs=3` column pairs ranked by NMI, encoded as composite columns (`a&b`) |
| Feature weighting | Fixed equal weights across encoded columns | Alternating `randomized_svd` (`n_iter=2`) + KL-regularized softmax (`tau=0.15`), equal budget per source column group |
| Clustering | Single `KMeans` run on scaled one-hot matrix | 4-view consensus (`KMeans`/`MiniBatchKMeans` + Ward on `<=300` centers) aligned via Hungarian matching |
| Dense `n × n` matrices | Not built in KMeans | None over all rows; label propagation uses a sparse CSR 15-NN graph |
| Low-budget labelling | Random rows or passive supervised fit (`RF` / `LR`) | Typical-row-first sub-cluster `query()` with uncertainty fallback + sparse label propagation |
| Diagnostics | None built in | Bootstrap `drift()` (separates `missing_rate`, `rare_rate`, `oov_rate`) and deduplicated `explain()` |

---

## 4-Tab Dashboard Workflow (`app.py`)

```text
+-------------------------------+      +-------------------------------+
| Tab 1: Upload & Auto-Group    |      | Tab 2: Smart 5% Labeling      |
| - Built-in sample or CSV      | ---> | - Typical-row sub-cluster     |
| - Hold out target (scoring)   |      |   queue via m.query(budget)   |
| - Fit AMUNTIE + 4-view        |      | - Simulated or manual labels  |
|   consensus (0% labels)       |      | - add_labels + propagate()    |
| - Segment profiles & CSV out  |      |   (1-round in dashboard)      |
+-------------------------------+      +-------------------------------+
                                                       |
                                                       v
+-------------------------------+      +-------------------------------+
| Tab 4: Drift & 10-Seed Proof  |      | Tab 3: Live Row Scoring       |
| - Clean holdout, simulated    | <--- | - Pick unseen holdout row     |
|   OOV/missing or shift, or    |      | - Edit cells (<MISSING>/<OOV>)|
|   optional CSV batch          |      | - predict() + explain() top 3 |
| - Verified CSVs & 4 PNGs      |      | - Latency & data-quality flags|
+-------------------------------+      +-------------------------------+
```

---

## Verified Results (10 Seeds, Reproducible on CPU)

All metrics below come from 10 seeds (`42, 7, 123, 2024, 99, 101, 202, 303, 404, 505`), single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), and report **Macro-F1 mean ± SD (%)**. The exact two-sided Wilcoxon signed-rank tests apply **Holm-Bonferroni within each dataset (`m = 7` pairs)**, not globally across all 21 pairs.

We claim an advantage over a baseline **only where the verified data supports it**.

### 1. Synthetic Mixed-Data Benchmark (`data.py`, 700 train / 200 test, 35 labels = 5%)

| Method | Labels | Split | Macro-F1 (%) | Source File |
|---|---:|---|---:|---|
| `onehot_kmeans_0` | 0% | train | 95.00 ± 1.45 | [metrics_synth_10seed.csv](results/metrics_synth_10seed.csv) |
| `quantile_kmeans_0` | 0% | train | 97.07 ± 0.92 | [metrics_synth_10seed.csv](results/metrics_synth_10seed.csv) |
| `ours_uniform_0` | 0% | train | 94.01 ± 3.73 | [metrics_synth_10seed.csv](results/metrics_synth_10seed.csv) |
| `ours_0` (A-MUNTIE) | 0% | train | **97.48 ± 0.70** | [metrics_synth_10seed.csv](results/metrics_synth_10seed.csv) |
| `random_train` / `random_test` | 5% | unlab / test | 89.77 ± 4.08 / 89.60 ± 4.96 | [metrics_synth_10seed.csv](results/metrics_synth_10seed.csv) |
| `diverse_train` / `diverse_test` | 5% | unlab / test | **98.33 ± 0.78 / 98.20 ± 1.29** | [metrics_synth_10seed.csv](results/metrics_synth_10seed.csv) |
| `tworound_train` / `tworound_test` | 5% | unlab / test | 97.77 ± 1.43 / 97.77 ± 1.53 | [metrics_synth_10seed.csv](results/metrics_synth_10seed.csv) |
| `forest_test` (RandomForest) | 5% | test | 95.64 ± 2.37 | [metrics_synth_10seed.csv](results/metrics_synth_10seed.csv) |
| `logreg_test` (LogisticRegression) | 5% | test | 94.67 ± 2.15 | [metrics_synth_10seed.csv](results/metrics_synth_10seed.csv) |
| `ours_0` vs `onehot_kmeans_0` | — | Wilcoxon | +2.47 pp (10/0/0, `p=0.00195`, `p_holm=0.01367`) | [wilcoxon_stats.json](results/wilcoxon_stats.json) |
| `ours_0` vs `ours_uniform_0` | — | Wilcoxon | +3.46 pp (9/0/1, `p=0.00391`, `p_holm=0.01562`) | [wilcoxon_stats.json](results/wilcoxon_stats.json) |
| `ours_0` vs `quantile_kmeans_0` | — | Wilcoxon | +0.41 pp (7/0/3, `p=0.13086`, n.s.) | [wilcoxon_stats.json](results/wilcoxon_stats.json) |
| `diverse_test` vs `random_test` | — | Wilcoxon | +8.60 pp (10/0/0, `p=0.00195`, `p_holm=0.01367`) | [wilcoxon_stats.json](results/wilcoxon_stats.json) |
| `tworound_test` vs `forest_test` | — | Wilcoxon | +2.13 pp (9/0/1, `p=0.00977`, `p_holm=0.01953`) | [wilcoxon_stats.json](results/wilcoxon_stats.json) |
| `tworound_test` vs `logreg_test` | — | Wilcoxon | +3.10 pp (9/0/1, `p=0.00391`, `p_holm=0.01562`) | [wilcoxon_stats.json](results/wilcoxon_stats.json) |

Missing + unseen corruption curve (0% / 10% / 20% / 30%): `97.77 ± 1.53`, `95.26 ± 1.61`, `92.10 ± 2.57`, `89.62 ± 2.96` ([missing_oov_robustness.csv](results/missing_oov_robustness.csv)); seed-505 confusion matrix ([confusion_matrix.csv](results/confusion_matrix.csv)).

![Synthetic 10-seed benchmark comparison](figures/synth_comparison.png)

![Synthetic missing and unseen robustness](figures/oov_missing_robustness.png)

![Synthetic confusion matrix for seed 505](figures/confusion_matrix.png)

### 2. Real NSL-KDD — Official Shifted Split (`nsl.py`, 4 Classes, 1,600 train / 600 test, 80 labels = 5%)

Trained strictly on `data/KDDTrain+.txt` (`125,973 × 43`) and evaluated on `data/KDDTest+.txt` (`22,544 × 43`), where minority class `R2L+U2R` shifts from 0.83% to 13.10%.

| Method | Labels | Split | Macro-F1 (%) | Source File |
|---|---:|---|---:|---|
| `onehot_kmeans_0` | 0% | train | 21.97 ± 1.37 | [results_nsl_10seed.csv](results/results_nsl_10seed.csv) |
| `quantile_kmeans_0` | 0% | train | 50.45 ± 1.85 | [results_nsl_10seed.csv](results/results_nsl_10seed.csv) |
| `ours_uniform_0` | 0% | train | 50.62 ± 1.71 | [results_nsl_10seed.csv](results/results_nsl_10seed.csv) |
| `ours_0` (A-MUNTIE) | 0% | train | **51.36 ± 1.21** | [results_nsl_10seed.csv](results/results_nsl_10seed.csv) |
| `random_train` / `random_test` | 5% | unlab / test | 66.05 ± 5.69 / 50.82 ± 4.14 | [results_nsl_10seed.csv](results/results_nsl_10seed.csv) |
| `diverse_train` / `diverse_test` | 5% | unlab / test | **77.47 ± 5.64** / 52.70 ± 3.90 | [results_nsl_10seed.csv](results/results_nsl_10seed.csv) |
| `tworound_train` / `tworound_test` | 5% | unlab / test | 71.23 ± 5.90 / 53.05 ± 3.14 | [results_nsl_10seed.csv](results/results_nsl_10seed.csv) |
| `forest_test` (RandomForest) | 5% | test | 52.89 ± 2.40 | [results_nsl_10seed.csv](results/results_nsl_10seed.csv) |
| `logreg_test` (LogisticRegression) | 5% | test | **56.21 ± 3.67** | [results_nsl_10seed.csv](results/results_nsl_10seed.csv) |
| `ours_0` vs `onehot_kmeans_0` | — | Wilcoxon | +29.38 pp (10/0/0, `p=0.00195`, `p_holm=0.01367`) | [wilcoxon_real_stats.json](results/wilcoxon_real_stats.json) |
| `ours_0` vs `quantile_kmeans_0` | — | Wilcoxon | +0.91 pp (7/0/3, `p=0.16016`, n.s.) | [wilcoxon_real_stats.json](results/wilcoxon_real_stats.json) |
| `tworound_test` vs `random_test` | — | Wilcoxon | +2.23 pp (6/0/4, `p=0.13086`, n.s.) | [wilcoxon_real_stats.json](results/wilcoxon_real_stats.json) |
| `tworound_test` vs `forest_test` | — | Wilcoxon | +0.16 pp (5/0/5, `p=1.00000`, tie) | [wilcoxon_real_stats.json](results/wilcoxon_real_stats.json) |
| `tworound_test` vs `logreg_test` | — | Wilcoxon | −3.16 pp (1/0/9, `p=0.00586`, `p_holm=0.03516` — LR wins) | [wilcoxon_real_stats.json](results/wilcoxon_real_stats.json) |

### 3. Real German Credit (`credit-g`, `nsl.py`, 2 Classes, 750 train / 250 test, 37 labels = 5%)

| Method | Labels | Split | Macro-F1 (%) | Source File |
|---|---:|---|---:|---|
| `onehot_kmeans_0` | 0% | train | **57.82 ± 0.90** | [results_business_10seed.csv](results/results_business_10seed.csv) |
| `quantile_kmeans_0` | 0% | train | 48.74 ± 1.97 | [results_business_10seed.csv](results/results_business_10seed.csv) |
| `ours_uniform_0` | 0% | train | 53.06 ± 4.73 | [results_business_10seed.csv](results/results_business_10seed.csv) |
| `ours_0` (A-MUNTIE) | 0% | train | 50.32 ± 1.66 | [results_business_10seed.csv](results/results_business_10seed.csv) |
| `random_train` / `random_test` | 5% | unlab / test | 54.63 ± 4.97 / 53.37 ± 4.30 | [results_business_10seed.csv](results/results_business_10seed.csv) |
| `diverse_train` / `diverse_test` | 5% | unlab / test | 54.15 ± 2.87 / 52.24 ± 3.93 | [results_business_10seed.csv](results/results_business_10seed.csv) |
| `tworound_train` / `tworound_test` | 5% | unlab / test | 51.61 ± 2.39 / 51.53 ± 4.73 | [results_business_10seed.csv](results/results_business_10seed.csv) |
| `forest_test` (RandomForest) | 5% | test | 52.26 ± 4.96 | [results_business_10seed.csv](results/results_business_10seed.csv) |
| `logreg_test` (LogisticRegression) | 5% | test | **59.32 ± 3.78** | [results_business_10seed.csv](results/results_business_10seed.csv) |
| `ours_0` vs `onehot_kmeans_0` | — | Wilcoxon | −7.50 pp (0/0/10, `p=0.00195`, `p_holm=0.01367` — B1 wins) | [wilcoxon_real_stats.json](results/wilcoxon_real_stats.json) |
| `tworound_test` vs `logreg_test` | — | Wilcoxon | −7.78 pp (1/0/9, `p=0.00391`, `p_holm=0.02344` — LR wins) | [wilcoxon_real_stats.json](results/wilcoxon_real_stats.json) |

![Real NSL-KDD and German Credit 10-seed benchmarks](figures/real_benchmarks.png)

### 4. Scalability, Cardinality, Drift & Explanation Faithfulness

Timed in isolated subprocesses on Windows 11 (`Intel64 Family 6 Model 183 Stepping 1`, 16 logical cores, 15.69 GB RAM, Python 3.14.8, single CPU thread). `total_s` covers `AMUNTIE(k=4, seed=42).fit(df)` + `active_learn(50)` on synthetic `make_data(n, 42)` (7 cols), excluding I/O and `predict()`/`drift()`/`explain()`.

| `n` | Regime | `fit_s` | `al50_s` | `total_s` | Traced Peak (`tracemalloc`) | RSS After | OS Peak RSS (`peak_wset`) | Source File |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1,000 | `full_kmeans+svd32` | 1.278 | 2.498 | 3.776 | 17.05 MB | 206.40 MB | 210.66 MB | [scalability.csv](results/scalability.csv) |
| 5,000 | `minibatch_kmeans+svd32` | 2.295 | 5.297 | 7.593 | 78.55 MB | 243.60 MB | 276.93 MB | [scalability.csv](results/scalability.csv) |
| 10,000 | `minibatch_kmeans+svd32` | 3.815 | 7.939 | 11.754 | 156.25 MB | 286.41 MB | 361.99 MB | [scalability.csv](results/scalability.csv) |
| 20,000 | `minibatch_kmeans+svd32` | 6.544 | 16.469 | **23.013** | **308.61 MB** | **364.19 MB** | **517.04 MB** | [scalability.csv](results/scalability.csv) |

| Audit Check | Verified Outcome | Source File |
|---|---|---|
| Cardinality cap (`n=1,200`, `n_mv=100`) | `capped_15`: `feat_dim=1158`, `fit=1.222 s`, `97.40%` F1 vs. uncapped `feat_dim=1578`, `fit=1.484 s`, `96.94%` F1 | [cardinality_audit.csv](results/cardinality_audit.csv) |
| NSL-KDD drift (10 seeds) | Control: `10/10 none` (`oov=0.0035`, `rare=0.1785`); Spike: `10/10 missing_or_oov_spike` (`oov=0.2045`, `miss=0.2525`); `KDDTest+`: `10/10 distribution_shift` (`js=0.0854 > 0.0595`) | [drift_results.json](results/drift_results.json) |
| Subtle shift sensitivity (synthetic, 10 seeds) | `0%`: `0/10`, `10%`: `0/10` (missed), `20%`: `9/10`, `30%`: `10/10`, `100%`: `10/10` | [drift_results.json](results/drift_results.json) |
| Explanation faithfulness (60 rows) | Mode/median masking: top-3 drop `0.6103` vs. random-3 drop `0.2524`; `<MISSING>` injection: `0.3736` vs. `0.3287` | [explanations_sample.json](results/explanations_sample.json) |
| Saved prototype latency | `demo_artifacts/compact_prototype.joblib` (`5.97 MB`), 1-row `predict() + explain()` = `20.92 ms` | [explanations_sample.json](results/explanations_sample.json) |

![Scalability runtime and memory](figures/scalability_runtime_ram.png)

![Cardinality capping speed and quality](figures/cardinality_speed.png)

![Drift calibration on NSL-KDD and subtle synthetic shifts](figures/drift_calibration.png)

---

## Quickstart (CPU-Only)

Pin BLAS/OpenMP to 1 thread to prevent contention in `KMeans` and `randomized_svd` and keep timings reproducible.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tests.py
python run.py
python nsl.py
python scale_audit.py
python -m streamlit run app.py
```

### Linux / macOS (Bash or Zsh)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tests.py
python run.py
python nsl.py
python scale_audit.py
python -m streamlit run app.py
```

---

## 4-Tab Dashboard Walkthrough (Built-In Datasets)

The dashboard works directly out of the box with the three built-in datasets (`Synthetic Mixed Orders (900 rows)`, `German Credit (credit-g, 1,000 rows)`, and `NSL-KDD Sample (4-class, 1,200 train + 400 test)`). Uploading your own CSV is also available as an optional workflow in Tabs 1 and 4.

1. **Tab 1 — Upload & Auto-Group (0% Labels):** Pick a built-in dataset (or optionally upload a raw CSV). Choose the target column to hold aside strictly for scoring, set manual `k` (or experimental Auto-`k`) and `max_card`, then click **Run A-MUNTIE Engine**. Inspect the KPI cards, cluster profile table, size chart, and optional grouped CSV download.
2. **Tab 2 — Smart 5% Labeling Queue:** Review the top representative rows selected by `m.query(budget)` (most typical row per sub-cluster). Click **Simulate Analyst Labels** (uses held-aside demo truth) or assign labels manually in the expander to run `add_labels()` and sparse 15-NN `propagate()`, then check confidence and segment counts.
3. **Tab 3 — Live Row Scoring & Report Card:** Select an unseen holdout row, optionally edit fields to blank (`<MISSING>`) or unseen text (`<OOV>`), and click **Score & Explain This Row**. View the predicted segment, single-row latency, data-quality flag badges, and the top-3 deduplicated feature contributions.
4. **Tab 4 — Drift Watchdog & 10-Seed Proof:** Test incoming batches (`Clean holdout batch`, `Simulate Missing / OOV spike`, `Simulate Distribution Shift`, or an optional uploaded CSV batch) and click **Run Drift Check** to see the status banner and JS distance / unseen-delta thresholds. Scroll down to inspect the verified 10-seed CSV tables and four embedded benchmark plots loaded directly from `results/` and `figures/`.

---

## Limitations & Trade-offs

1. **German Credit (`credit-g`) baseline gaps:** On this clean binary dataset, simple `onehot_kmeans_0` beats `ours_0` (`57.82%` vs. `50.32%`, 10/0, `p=0.00195`), active learning does **not** beat random labelling (`diverse_test − random_test = −1.13 pp`; `tworound_test − random_test = −1.84 pp`; `tworound_train − random_train = −3.02 pp`), and `logreg_test` beats `tworound_test` (`59.32%` vs. `51.53%`, `p=0.00391`).
2. **NSL-KDD supervised & skew baselines:** On the official shifted split (`nsl.py`), `ours_0` vs. `quantile_kmeans_0` (`+0.91 pp`, `p=0.16016`) and `tworound_test` vs. `random_test` (`+2.23 pp`, `p=0.13086`) are not statistically significant. `logreg_test` leads `tworound_test` (`56.21%` vs. `53.05%`, `p=0.00586`) despite 8 `lbfgs` `ConvergenceWarning`s at `max_iter=1000`.
3. **`drift()` bootstrap constraint (`len(batch) < len(train)`):** In `amuntie.py`, `drift()` resamples `size = min(len(batch), len(self.train))` rows **without replacement**. Whenever `len(batch) >= len(self.train)`, every bootstrap draw equals the entire training set, collapsing `js_threshold` to `0.03` and `unseen_delta_threshold` to `0.05` and causing false alarms on i.i.d. batches (documented in [AUDIT.md](AUDIT.md)).
4. **Labeled-subset pairwise complexity:** `_learn_weights()` builds `np.triu_indices(len(idx), 1)`, which is `O(budget²)` — negligible at a 5% labelling budget, but quadratic if a user passes nearly all `n` rows as labeled.
5. **Subtle drift floor & terminology:** Shifts affecting only 10% of rows went undetected (`0/10`) under the conservative 99th-percentile + margin threshold; detection reached `9/10` at 20%. Also, `scipy.spatial.distance.jensenshannon` computes **JS distance** (`√JSD`), though `app.py` labels it "JS Divergence".
6. **Dashboard demo caveats:** `app.py` Tab 2 runs 1-round `query() → add_labels() → propagate()` rather than 2-round `active_learn()`, and `app.py`'s built-in NSL-KDD sample mixes `KDDTrain+` and `KDDTest+` before splitting 80/20 (unlike `nsl.py`'s official shifted split reported above; see [docs/VIVA_PREP.md](docs/VIVA_PREP.md)).
7. **Other practical caveats:** `_pick_k()` is experimental (pass `k` explicitly when known); `requirements.txt` uses loose `>=` bounds and `demo_artifacts/compact_prototype.joblib` stores `train` with pandas 3.x `StringDtype` (which may break on pandas 2.x); `scale_audit.py` reads `peak_wset` (Windows-only in `psutil`, falling back to point-in-time `rss` on Linux/macOS); `run.py` fits `forest_test` and `logreg_test` on `tworound` queried indices rather than random indices; and `tau=0.15` was selected after comparing `tau=0.15`, `0.5`, and uniform on synthetic and NSL-KDD zero-label `ours_0` ([docs/ALGORITHM_AND_METHODOLOGY.md](docs/ALGORITHM_AND_METHODOLOGY.md)).

---

## Citation & What We Changed From UNTIE

> Chengzhang Zhu, Longbing Cao, and Jianping Yin, *"Unsupervised Heterogeneous Coupling Learning for Categorical Representation,"* IEEE TPAMI (2020), arXiv:2007.10720v1 [cs.LG].

**Changes made from UNTIE in Compact A-MUNTIE:**
1. **Mixed-data support:** Added numeric median/IQR scaling, 5 quantile-binned columns for coupling tables, raw numeric block, and 32-landmark RBF blocks.
2. **Higher-order interactions:** Added top `n_pairs=3` NMI column-pair composite columns (`a&b`).
3. **Unknown-value handling & capping:** Added smoothed `(+1)` coupling tables with `<MISSING>`, `<RARE>`, and `<OOV>` tokens and per-column `max_card=15` capping.
4. **Compact kernel & weight optimization:** Reduced 14 kernels to 5 scale-adaptive kernels, added KL-to-uniform softmax regularization (`tau=0.15`) to prevent zero-weight collapse, equalized weight budget per source column group, and used `float32` buffers + `randomized_svd(n_iter=2)` + early stopping + `<=32`-dim projection (`_proj()`).
5. **Active learning, propagation, drift & explanations:** Added 4-view consensus clustering, typical-row-first `query()` with uncertainty fallback, 2-round `active_learn()`, sparse CSR 15-NN `propagate()` / `predict()`, bootstrap `drift()`, and deduplicated `explain()`, plus the Streamlit dashboard.

---

## Team & License

- **Team:** Suvam Bhattacharya, Indrajit Mondal, Chinmoy Pal, Avik Sahoo
- **License:** [MIT License](LICENSE)
- **Additional docs:** [AUDIT.md](AUDIT.md) · [docs/ALGORITHM_AND_METHODOLOGY.md](docs/ALGORITHM_AND_METHODOLOGY.md) · [docs/REPORT_DATA_SUMMARY.md](docs/REPORT_DATA_SUMMARY.md) · [docs/VIVA_PREP.md](docs/VIVA_PREP.md)
