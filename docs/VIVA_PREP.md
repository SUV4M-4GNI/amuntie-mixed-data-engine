# Viva Preparation Guide — Compact A-MUNTIE

Grounded strictly in verified 10-seed benchmark files (`results/`) and code inspection (`AUDIT.md`).

---

## 1. 30-Second Pitch

> "Real business and security tables mix categories, heavy-tailed numbers, missing cells, and unseen values — yet labels are expensive. **Compact A-MUNTIE** is a 347-line, CPU-only extension of UNTIE (Zhu, Cao, & Yin, 2020) that learns weighted intra- and inter-column couplings across mixed types, groups rows with zero labels using 4-view consensus clustering, picks representative rows for a 5% labelling budget, propagates labels over a sparse 15-NN graph, flags distribution shift separately from missing/OOV spikes, and explains predictions by source column — all inside a 4-tab Streamlit dashboard."

---

## 2. Original UNTIE vs. Compact A-MUNTIE (5-Row Comparison)

| Dimension | Original UNTIE (Zhu, Cao, & Yin, 2020) | Compact A-MUNTIE (Ours) |
|---|---|---|
| **Data types & rare values** | Categorical tables only | Mixed categorical + numeric (binned couplings, raw block, 32-landmark RBF), `max_card=15`, explicit `<MISSING>`, `<RARE>`, `<OOV>` |
| **Interactions & kernels** | Intra/inter couplings, 14 kernels (§6.1.4) | Adds top-3 NMI column pairs (`a&b`), uses 5 scale-adaptive kernels, equal weight budget per source column group |
| **Weight learning** | Alternating kernel k-means weight updates (Eq. 8–13) | Preallocated `float32` buffer, `randomized_svd(n_iter=2)`, KL-regularized softmax (`tau=0.15`), early stopping |
| **Downstream workflow** | Unsupervised representation learning only | 4-view consensus clustering, typical-row-first `query()` + uncertainty fallback, 2-round `active_learn()`, sparse CSR 15-NN propagation |
| **Production diagnostics** | None | Leakage-free bootstrap `drift()` (separating `missing_rate`, `rare_rate`, `oov_rate`), deduplicated `explain()`, 4-tab Streamlit UI |

---

## 3. 4-Minute Live Demo Script (Built-In Datasets Only)

Start cleanly before the viva:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m streamlit run app.py
```

*(On Windows PowerShell: `$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python -m streamlit run app.py`.)*

| Time | Tab & Built-In Dataset | Exact Actions | Talking Point |
|---|---|---|---|
| **0:00 – 1:00** | **Tab 1** — `Synthetic Mixed Orders (900 rows)` | Leave target column `target_class` held aside for scoring, `k = 4`, click **Run A-MUNTIE Engine**. Show KPI cards, segment profiles, and size bar chart. | "Zero labels used during encoding, pair discovery, weighting, or 4-view consensus clustering. Notice the 3 top NMI interaction pairs and fast CPU runtime." |
| **1:00 – 2:00** | **Tab 2** — Labeling Queue | Review the queued rows returned by `m.query(budget)`. Click **Simulate Analyst Labels** (or show the manual-label expander). | "Rather than sampling random rows, `query()` picks the most typical row from each sub-cluster (with uncertainty fallback). In our dashboard demo this runs 1-round `query → add_labels → propagate`." |
| **2:00 – 2:50** | **Tab 3** — Live Row Scoring | Pick row `0`, clear one categorical cell (blank → `<MISSING>`), type `never_seen_svc` in `service` (`<OOV>`), click **Score & Explain This Row**. | "No crash and no silent drop: finite embedding, millisecond-scale single-row scoring, explicit warning badges, and top-3 deduplicated feature contributions." |
| **2:50 – 3:40** | **Tab 4** — Drift Watchdog | Run **Clean holdout batch** (`none`), then **Simulate Missing / OOV spike** (`missing_or_oov_spike`), then **Simulate Distribution Shift** (`distribution_shift`). Scroll to the verified 10-seed tables and PNGs. | "The watchdog separates pipeline issues (`missing`/`<OOV>` spikes) from real in-vocabulary distribution shift, using training-only bootstrap thresholds — and here are the honest 10-seed benchmarks including German Credit where baselines win." |
| **3:40 – 4:00** | **Optional follow-up** | Switch Tab 1 to `German Credit (credit-g, 1,000 rows)` or `NSL-KDD Sample (4-class, 1,200 train + 400 test)` — or note that users can upload any custom CSV via Tab 1/Tab 4. | **Be upfront if running NSL-KDD live:** see Q4 below on why the app's pooled split differs from the official shifted `nsl.py` benchmark! |

---

## 4. Honest Examiner Q&A

### Q1. Why can simple One-Hot + KMeans win?
- On **German Credit (`credit-g`)**, `onehot_kmeans_0` beats `ours_0` by **+7.50 pp** (`57.82 ± 0.90%` vs. `50.32 ± 1.66%`, 10/0, `p_holm = 0.01367` in [wilcoxon_real_stats.json](../results/wilcoxon_real_stats.json)).
- Why? `credit-g` is a small (`750` train rows), clean (0 missing), binary dataset where linear additive separation works well (`logreg_test = 59.32 ± 3.78%` beats `tworound_test = 51.53 ± 4.73%`, `p_holm = 0.02344`). Adding quantile binning, 5-kernel expansions, and NMI pair blocks spreads signal across many features and introduces variance that simple one-hot Euclidean geometry avoids.
- Likewise, on `credit-g`, active learning **lost to random labelling** (`diverse_test − random_test = −1.13 pp`, `tworound_test − random_test = −1.84 pp`, `tworound_train − random_train = −3.02 pp`).

### Q2. Where do we do better, and what is the evidence?
- **Synthetic 4-class mixed parity ([metrics_synth_10seed.csv](../results/metrics_synth_10seed.csv), [wilcoxon_stats.json](../results/wilcoxon_stats.json)):**
  - `ours_0` (`97.48 ± 0.70%`) beats `onehot_kmeans_0` (`95.00 ± 1.45%`, **+2.47 pp**, 10/0/0, `p_holm = 0.01367`) and uniform weights `ours_uniform_0` (`94.01 ± 3.73%`, **+3.46 pp**, 9/0/1, `p_holm = 0.01562`). It slightly edges `quantile_kmeans_0` (`97.07 ± 0.92%`, +0.41 pp, `p = 0.13086`, **not significant**).
  - At 5% labels, `diverse_test` (`98.20 ± 1.29%`) beats `random_test` (`89.60 ± 4.96%`, **+8.60 pp**, 10/0/0, `p_holm = 0.01367`); `tworound_test` (`97.77 ± 1.53%`) beats `forest_test` (`95.64 ± 2.37%`, +2.13 pp, `p_holm = 0.01953`) and `logreg_test` (`94.67 ± 2.15%`, +3.10 pp, `p_holm = 0.01562`).
- **Real NSL-KDD 4-class shifted split ([results_nsl_10seed.csv](../results/results_nsl_10seed.csv), [wilcoxon_real_stats.json](../results/wilcoxon_real_stats.json)):**
  - `ours_0` (`51.36 ± 1.21%`) beats `onehot_kmeans_0` (`21.97 ± 1.37%`, **+29.38 pp**, 10/0/0, `p_holm = 0.01367`) because heavy-tailed byte counts collapse standard IQR-scaled KMeans.
  - Most of that gain comes from handling numeric skew: `quantile_kmeans_0` reaches `50.45 ± 1.85%`, leaving A-MUNTIE ahead by only `+0.91 pp` (`p = 0.16016`, **not significant**).
  - On 5% active labels, unlabeled train propagation jumps sharply (`diverse_train = 77.47%`, `tworound_train = 71.23%` vs. `random_train = 66.05%`), while held-out shifted test `tworound_test` (`53.05 ± 3.14%`) ties `forest_test` (`52.89 ± 2.40%`, `p = 1.00000`), is not significantly better than `random_test` (`50.82 ± 4.14%`, `p = 0.13086`), and trails `logreg_test` (`56.21 ± 3.67%`, `p_holm = 0.03516`).
- **Operational capabilities & speed ([scalability.csv](../results/scalability.csv), [drift_results.json](../results/drift_results.json), [explanations_sample.json](../results/explanations_sample.json)):**
  - Handles `<MISSING>` and `<OOV>` gracefully (`0%` → `30%` corruption: `97.77%` → `89.62%`).
  - `n = 20,000` synthetic `fit + active_learn(50)` runs in **23.01 s** using **308.61 MB** traced peak memory (`tracemalloc`), **364.19 MB** RSS after run, and **517.04 MB** OS peak RSS (`peak_wset`).
  - Real NSL-KDD drift: `10/10` clean controls `none` (`oov=0.0035`), `10/10` spikes `missing_or_oov_spike`, `10/10` real `KDDTest+` `distribution_shift` (`js=0.0854 > 0.0595`).
  - Explanation faithfulness (60 rows, mode/median masking): top-3 confidence drop `0.6103` vs. random-3 `0.2524`.

### Q3. What did you distil or remove, and what did that cost?
- **14 UNTIE kernels → 5 kernels (linear, degree-2 poly, 3 RBFs):** Lower memory and CPU time, at the potential cost of missing niche kernel geometries.
- **Exact SVD / full k-means → `randomized_svd(n_iter=2)`, `<=32`-dim projection (`_proj()`), and `MiniBatchKMeans` for `n > 3000`:** Keeps `n = 20,000` at 23.01 s / 308.61 MB traced / 517.04 MB OS peak RSS, at the cost of slight approximation noise and stochasticity.
- **Dense `(n, n)` graph/co-association → sparse 15-NN CSR graph + 4-view Hungarian consensus:** Avoids quadratic memory over all rows, at the cost of restricting label propagation to local 15-NN neighborhoods.
- **Per-column capping (`max_card=15`) & top-3 NMI pairs:** Bounds dimensionality on high-cardinality columns, at the cost of collapsing rare values into `<RARE>` and potentially missing weaker 3-way+ interactions.
- **No heavy deep-learning dependencies:** Runs everywhere on CPU with 8 lightweight packages, but cannot match deep representation learners on massive image/text datasets.

### Q4. Why does `app.py` show `70.44%` Macro-F1 on NSL-KDD while `README.md` / `real_benchmarks.png` reports `53.05%`?
- **Different train/test splits — good catch to volunteer proactively.**
- **`nsl.py` (official benchmark, `53.05 ± 3.14%`):** Trains strictly on `data/KDDTrain+.txt` (`1,600` rows, `R2L+U2R = 0.83%`) and tests strictly on `data/KDDTest+.txt` (`600` rows, `R2L+U2R = 13.10%` — a **15.8× class shift** plus unseen attack patterns).
- **`app.py` (interactive demo, `70.44%` in our `AppTest` smoke check):** Concatenates `1,200` rows from `KDDTrain+` and `400` rows from `KDDTest+` before doing a random 80/20 split (`app.py:118-126, 150-156`), mixing `KDDTest+` rows into training and creating a much easier i.i.d. split. **Always cite `53.05 ± 3.14%` from `nsl.py` as the real benchmark result.**

### Q5. What implementation bugs or limits did your own audit catch?
1. **`drift()` requires `len(batch) < len(train)`:** `amuntie.py` resamples `size = min(len(batch), len(self.train))` without replacement. If `len(batch) >= len(self.train)`, every bootstrap sample is the entire training set, collapsing `js_threshold` to `0.03` and triggering false alarms on i.i.d. data (reproduced in `AUDIT.md`).
2. **Pairwise penalty in `_learn_weights()` is `O(budget²)`:** `np.triu_indices(len(idx), 1)` is tiny at 5% budget, but quadratic if someone labels nearly all `n` rows.
3. **Subtle drift floor:** 10% shifted synthetic rows were missed (`0/10`); detection jumped to `9/10` at 20%.
4. **Terminology & minor app polish:** `jensenshannon` returns JS **distance** (`√JSD`), though `app.py` labels it "JS Divergence"; Tab 2 runs 1-round propagation instead of 2-round `active_learn()` and re-runs `m.query(budget)` on each rerun.
5. **Statistical scope:** Holm-Bonferroni corrects within each dataset (`m = 7`), not globally across all 21 pairs.
6. **Portability:** `scale_audit.py` uses `peak_wset` (Windows-only in `psutil`), and `demo_artifacts/compact_prototype.joblib` stores `train` with pandas 3.x `StringDtype`.
