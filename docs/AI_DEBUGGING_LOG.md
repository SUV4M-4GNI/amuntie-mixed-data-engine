# AI-Assisted Engineering & Debugging Log — Compact A-MUNTIE Migration

Full audit trail of the migration from the bloated legacy prototype to Compact A-MUNTIE, plus every real bug, warning, and methodological correction caught and verified in this session.

---

### Entry 1 — Full Backup & Clean Artifact Separation
- Created untouched backup: `backups/pre_compact_audit_20261226_154120/` (all legacy `.py` files, `README.md`, `requirements.txt`, `docs/`, `results/`, `figures/`).
- Moved ad-hoc `results/prototype_bundle.joblib` (`10.4 MB`) to `demo_artifacts/prototype_bundle.joblib` so `results/` holds only reproducible benchmark outputs.
- Removed stale 5-seed legacy CSV/PNG outputs from `results/` and `figures/` after backing them up, preventing accidental mixing of old and fresh 10-seed metrics.

---

### Entry 2 — Legacy 76 KB Monolith → Compact 347-Line Core
| Metric | Legacy `amuntie.py` (Backup) | Compact Blueprint `amuntie.py` | Final Upgraded `amuntie.py` |
|---|---:|---:|---:|
| Total lines | **1,821** | 311 | **347** (cap: `<= 360`) |
| File size | **76,450 B (76.5 KB)** | 14,905 B (14.9 KB) | **16,704 B (16.7 KB)** |
| Classes | Multiple (`SafeCategoricalEncoder`, `ConsensusEnsemble`, `KernelSpaceBlock`, `AMUNTIE`, etc.) | 1 (`AMUNTIE`) + 2 helpers (`clean`, `kernels`) | 1 (`AMUNTIE`) + 2 helpers (`clean`, `kernels`) |
| Dense `(n, n)` matrices | Yes (in dense consensus path `n <= 2500`) | None | None |
| `SpectralClustering` warnings | Potential disconnected graph | None | None (asserted in `tests.py`) |
| `n = 20,000` runtime | ~215 s ensemble alone (legacy 5-seed audit) | ~86 s (blueprint ref) | **23.01 s** (`fit + al50`, fresh subprocess) |
| `n = 20,000` memory | ~384 MB fit + ~184 MB ensemble (`tracemalloc`) | ~700 MB (`tracemalloc`) | **308.61 MB** `tracemalloc` / **517.04 MB** OS peak RSS |

---

### Entry 3 — Windows OpenMP/OpenBLAS Threading Hang Diagnosed
- **Symptom:** Running the initial 10-seed `tau` probe without thread pinning hung past 21 minutes inside repeated `KMeans`/`randomized_svd` calls on Python 3.14 / Windows 11.
- **Root cause:** Multi-threaded OpenMP/OpenBLAS contention on small-to-medium matrices.
- **Fix:** Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. Single NSL-KDD `fit` sped up `2.44 s → 1.89 s` and `cluster` sped up **`3.82 s → 1.50 s` (2.5× faster)**; the entire Phase 5 pipeline (`tests.py`, 10-seed `run.py`, 10-seed `nsl.py` on NSL-KDD + `credit-g`, and `scale_audit.py`) completed cleanly in **4m 35s**.

---

### Entry 4 — Zero-Label Temperature (`tau=0.15` vs `tau=0.5` vs `uniform`)
Measured before locking default in `amuntie.py` (10 seeds each):
- **Synthetic (`data.py`):** `tau=0.15` = **97.40 ± 0.85** vs. `tau=0.5` = `95.88 ± 2.03` vs. `uniform` = `95.71 ± 1.48`
- **Real NSL-KDD (4-class):** `tau=0.15` = **51.11 ± 1.52** vs. `tau=0.5` = `50.64 ± 1.68` vs. `uniform` = `50.76 ± 1.39`
- **Decision:** Locked `tau=0.15` as the single clean default with zero extra parameters.

---

### Entry 5 — Breaking the `n = 20,000` Runtime Wall (50.3 s → 15.4–23.0 s)
- **First pass** (`_proj` <= 32 dims + `MiniBatchKMeans` for `n > 3000` + `float32`): `n=20,000` dropped from blueprint ~86 s to `50.31 s` (`cluster = 0.47 s`, `query = 0.12 s`, `propagate = 2.95 s`, **`_learn_weights(20) = 12.93 s × 3 = 38.8 s`**).
- **Root cause:** `sklearn.utils.extmath.randomized_svd` defaults to `n_iter=7` power iterations when `k < 0.1 * min(shape)`, causing 420 full passes over `(20000, 958)`.
- **Fix:** Preallocated one reusable `float32` `X` buffer, set `n_iter=2`, and added convergence early stopping (`max|E - E_prev| < 1e-4`).
- **After:** Single-process warm `n=20,000` dropped to **`15.39 s`** (`fit=3.67s`, `al50=11.71s`); isolated cold subprocess in `scale_audit.py` measured **`23.01 s`** (`tracemalloc = 308.61 MB`, `OS peak RSS = 517.04 MB`).

---

### Entry 6 — Caught & Fixed `_learn_weights(n_iter=0)` Uninitialized Buffer Bug
- **Symptom:** First `run.py` attempt emitted `ConvergenceWarning: Number of distinct clusters (1) found smaller than n_clusters (300)` and `RuntimeWarning: Mean of empty slice` during `ours_uniform_0`.
- **Root cause:** `run.py` invoked `mu._learn_weights(n_iter=0)` to compute the uniform-weight ablation. With `X = np.empty(...)` filled only *inside* `for _ in range(n_iter):`, `n_iter=0` left `X` uninitialized (all zeros/garbage).
- **Fix:** Extracted a 5-line nested `_fill()` closure inside `_learn_weights()` called inside the loop AND once right after the loop (so `self.X` always reflects the exact final `w`, including `n_iter=0` and early stopping).
- **After:** Zero `ConvergenceWarning`s from `AMUNTIE` and zero `RuntimeWarning`s across the entire 10-seed `run.py` and `nsl.py` runs.

---

### Entry 7 — Perturbation Faithfulness Baseline (`mode/median` vs. `<MISSING>`)
- **Initial test:** Masking top-3 attributed columns to `None`/`np.nan` gave `top3_drop = 0.4289` vs. `random3_drop = 0.5235` (inverted!) because injecting `<MISSING>` introduces an artificial out-of-distribution spike even on columns that are rarely missing.
- **Fix:** Switched perturbation reference to the **training mode (categorical) / median (numeric)** — standard attribution baseline.
- **After:**
  - `tests.py` (30 rows): `top3_drop = 0.5254` vs. `random3_drop = 0.3793` (**PASS**, +38.5%)
  - `scale_audit.py` (60 rows): `top3_drop = 0.6103` vs. `random3_drop = 0.2524` (**2.42× larger drop**)
  - Both `mode/median` and `<MISSING>` numbers are logged honestly in `results/explanations_sample.json`.

---

### Entry 8 — Clean `<RARE>` vs. `<OOV>` Drift Reporting
- **Issue:** Counting training-rare values (below 1% freq) together with unseen values inflates reported `oov_rate` on clean control batches.
- **Fix:** `_drift_stats()` now separates `rare_rate` (values seen in `self.train` but bucketed to `<RARE>`) from `oov_rate` (values genuinely absent from `self.train`) and `missing_rate`, while `drift(..., return_details=True)` exposes exact thresholds and deltas.
- **Verified (10 seeds, real NSL-KDD):** Control `oov_rate = 0.004` (`rare = 0.178`, `10/10 none`), Spike `oov_rate = 0.204` (`10/10 missing_or_oov_spike`), Real `KDDTest+` `js = 0.085 > 0.059` (`10/10 distribution_shift`).

---

### Entry 9 — Remaining Non-AMUNTIE Warning Logged Honestly
- `nsl.py` logged `ConvergenceWarning: lbfgs failed to converge after 1000 iteration(s)` inside the **`LogisticRegression` baseline** on NSL-KDD (heavy-tailed un-normalized `src_bytes`/`dst_bytes` after `RobustScaler`). Left unchanged to match the blueprint baseline definition; documented transparently in `REPORT_DATA_SUMMARY.md`.
