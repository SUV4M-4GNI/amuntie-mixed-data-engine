# Compact A-MUNTIE: Mixed-Data Coupling Learning, Active Selection & Drift Diagnostics

Final-year project implementing a compact, CPU-only, memory-bounded extension of **UNTIE** (Zhu, Cao, & Yin, *IEEE TPAMI* 2020; arXiv:2007.10720). A-MUNTIE handles mixed categorical/numeric tables with missing and unseen values, learns multi-kernel coupling weights with zero labels, selects representative rows for low-budget active labelling, propagates labels over a sparse kNN graph, calibrates drift thresholds without test leakage, and produces deduplicated row-level explanations.

> **Honest Framing:** A-MUNTIE is **not** a universal replacement for supervised models or Euclidean clustering. On clean binary business data (German Credit `credit-g`), `OHE + RobustScaler + KMeans` and `LogisticRegression` significantly outperform A-MUNTIE; on real NSL-KDD 4-class attack families, A-MUNTIE strongly beats `OHE + RobustScaler + KMeans` (`+29.38 pp`, `p=0.00195`) and edges `QuantileTransformer + KMeans`, while `LogisticRegression` on the same 5% labels still leads on held-out test Macro-F1. See [docs/REPORT_DATA_SUMMARY.md](docs/REPORT_DATA_SUMMARY.md).

## Project Structure

```text
E:\final year project\
├── amuntie.py                 # Single lean core module (347 lines, 16.7 KB — untouched)
├── app.py                     # Sleek single-file Streamlit analyst dashboard (4 tabs)
├── data.py                    # Synthetic 4-class mixed-data parity generator (19 lines)
├── tests.py                   # Automated verification: missing/OOV, leakage, drift, deduplication, faithfulness (102 lines)
├── run.py                     # 10-seed synthetic benchmark, B1/B2/uniform ablations, exact Wilcoxon + plots (214 lines)
├── nsl.py                     # 10-seed real NSL-KDD (4-class attack families) + German Credit (credit-g) (123 lines)
├── scale_audit.py             # OS RSS + tracemalloc scalability, cardinality quality, real/subtle drift & prototype check (296 lines)
├── requirements.txt           # Lightweight CPU-only dependencies (incl. psutil, joblib, streamlit)
├── .gitignore                 # Ignores __pycache__/, *.pyc, .venv/, .vscode/, temp/cache files
├── data/
│   ├── KDDTrain+.txt          # Real NSL-KDD train split (125,973 rows, 43 cols)
│   ├── KDDTest+.txt           # Real NSL-KDD test split (22,544 rows, 43 cols)
│   └── credit_g.csv           # Cached OpenML German Credit (credit-g, 1,000 rows, 21 cols)
├── demo_artifacts/
│   └── compact_prototype.joblib # Saved compact model for live 1-row latency check (5.97 MB)
├── results/                   # Clean verified 10-seed benchmark outputs (CSV, JSON, run_log.txt)
├── figures/                   # 7 verified plots from the 10-seed compact audit
└── docs/                      # Methodology, data summary, debugging log, and viva Q&A
```

## Setup (Windows PowerShell, CPU-Only)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Verified on Windows 11 with **Python 3.14.8**, `numpy 2.5.2`, `scipy 1.18.1`, `pandas 3.0.5`, `scikit-learn 1.9.0`, `matplotlib 3.11.1`, `joblib 1.6.0`, and `psutil 7.2.2` (no GPU, no PyTorch/TensorFlow).

## Exact Reproduction Commands

Setting single-threaded BLAS/OpenMP avoids multi-thread contention/hangs in `KMeans` and `randomized_svd` on Windows and keeps timings deterministic:

```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python -m py_compile amuntie.py data.py tests.py run.py nsl.py scale_audit.py
python tests.py
python run.py
python nsl.py
python scale_audit.py
```

Total single-session runtime on CPU: **~4m 35s** (logged in [results/run_log.txt](results/run_log.txt)).

### Launch the Interactive Dashboard

```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python -m streamlit run app.py
```

## Verified Highlights (Fresh 10-Seed Compact Run)

- **Ultra-compact core:** `amuntie.py` reduced from **1,821 lines (76,450 B)** → **347 lines (16,704 B)**, single `AMUNTIE` class + 2 tiny helpers (`clean`, `kernels`), **zero** dense `(n, n)` matrices, **zero** spectral connectivity warnings.
- **Automated tests:** `tests.py` exits `0` (`ALL PASSED`), including clean control `oov_rate = 0.020` (`rare_rate = 0.133`), deduplicated top-3 explanations, and mode/median perturbation faithfulness (`top3_drop = 0.5254` vs. `random3_drop = 0.3793`).
- **Scalability (`n = 20,000`, isolated subprocess):** `fit + active_learn(50)` completes in **23.01 s** (`fit = 6.54 s`, `al50 = 16.47 s`) with **308.61 MB** peak `tracemalloc` and **517.04 MB** true OS peak RSS (`peak_wset`). Regime switches to `MiniBatchKMeans` at `n > 3000` with SVD projection `<= 32` dims.
- **Synthetic 10-seed (`data.py`):** `ours_0 = 97.48 ± 0.70%` vs. `onehot_kmeans_0 = 95.00 ± 1.45%` (`+2.47 pp`, `10/0/0`, `p = 0.00195`), `ours_uniform_0 = 94.01 ± 3.73%` (`+3.46 pp`, `9/0/1`, `p = 0.00391`), and `quantile_kmeans_0 = 97.07 ± 0.92%` (`+0.41 pp`, `7/0/3`, `p = 0.13086`).
- **Real NSL-KDD 4-class attack families (`Normal`, `DoS`, `Probe`, `R2L+U2R`, 10 seeds):** `ours_0 = 51.36 ± 1.21%` vs. `onehot_kmeans_0 = 21.97 ± 1.37%` (`+29.38 pp`, `10/0/0`, `p = 0.00195`) and `quantile_kmeans_0 = 50.45 ± 1.85%` (`+0.91 pp`, `p = 0.16016`). At 5% labels, `tworound_test = 53.05 ± 3.14%` ties `forest_test = 52.89 ± 2.40%` (`p = 1.00000`), while `logreg_test = 56.21 ± 3.67%` leads (`p = 0.00586`).
- **Real Business Data (`credit-g`, 10 seeds — honest negative):** `onehot_kmeans_0 = 57.82 ± 0.90%` beats `ours_0 = 50.32 ± 1.66%` (`-7.50 pp`, `0/0/10`, `p = 0.00195`), and `logreg_test = 59.32 ± 3.78%` beats `tworound_test = 51.53 ± 4.73%` (`-7.78 pp`, `p = 0.00391`).
- **Real NSL-KDD drift (10 seeds):** `10/10` clean controls → `none` (`oov = 0.004`, `rare = 0.178`), `10/10` spikes → `missing_or_oov_spike` (`oov = 0.204`), `10/10` real `KDDTest+` → `distribution_shift` (`js = 0.085 > 0.059`).
