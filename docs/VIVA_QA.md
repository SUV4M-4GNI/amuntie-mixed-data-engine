# Viva & Supervisor Q&A Guide — Compact A-MUNTIE

Concise answers grounded directly in our verified 10-seed results and `AMUNTIE_Compact_Blueprint.pdf`.

---

**Q1. What is a coupling?**  
A statistical relation between feature values: **intra coupling** measures how often a value occurs (smoothed frequency, Eq. 1), and **inter coupling** measures how likely a value is given values in unrelated columns (smoothed conditional probability, Eq. 3–4).

**Q2. Why use several kernels per coupling?**  
Each kernel emphasizes a different geometry of the coupling matrix (linear, degree-2 polynomial, and three Gaussian RBF widths scaled by the median squared distance). Weight learning automatically emphasizes the informative kernels and suppresses uninformative ones.

**Q3. Why is the entropy / KL term necessary in weight learning?**  
In the original UNTIE objective `Tr(S(I − HHᵀ))`, unconstrained non-negative weights collapse trivially to all zeros (`ω = 0`). Adding a KL-to-uniform entropy term with softmax updates summing to 1 prevents collapse and gives closed-form updates.

**Q4. Why lock `tau = 0.15` instead of `tau = 0.5` or uniform weights?**  
Across 10 seeds, `tau = 0.15` beat both `tau = 0.5` and uniform weights on synthetic data (`97.40` vs `95.88` / `95.71`) and real NSL-KDD (`51.11` vs `50.64` / `50.76`). In the full 10-seed run, `ours_0` significantly beat `ours_uniform_0` on synthetic (`+3.46 pp`, `p = 0.00391`).

**Q5. What changes when active labels arrive?**  
For every kernel block, pairwise squared feature gaps are computed over same-label (`ml`) and different-label (`cl`) pairs among **only** the queried rows. A penalty `0.6 * (ml - cl) / (ml + cl)` penalizes features that split the same class and rewards features that separate different classes, followed by sparse 15-kNN label propagation.

**Q6. Why not query only the most uncertain rows?**  
Pure uncertainty sampling bunches queries around one confusing boundary and can miss entire classes. Representative querying picks the most typical point of each sub-cluster (`query()`), covering every region of the embedding (`+8.60 pp` over random on synthetic, `10/10` wins, `p = 0.00195`).

**Q7. How did you avoid data leakage?**  
All vocabularies, medians/IQRs, bin edges, top NMI pairs, landmarks, SVD projection `_vt`, weights, and drift thresholds are fitted strictly on `X_train`. The oracle is called only on queried training indices (verified in `tests.py`), transductive scoring excludes labeled indices, and `y_test` is used strictly for final scoring.

**Q8. How did you shrink `amuntie.py` from 1,821 lines to 347 lines?**  
We removed redundant helper classes (`SafeCategoricalEncoder`, `ConsensusEnsemble`, `KernelSpaceBlock`), `HDBSCAN`, `SpectralClustering`, and the dense `(n, n)` co-association matrix, keeping one lean `AMUNTIE` class plus 2 tiny helpers (`clean`, `kernels`) and moving all benchmarking/plotting into `tests.py`, `run.py`, `nsl.py`, and `scale_audit.py`.

**Q9. How does it run `n = 20,000` in 23 seconds on a CPU laptop?**  
Three clean choices: (1) a `float32` preallocated buffer in `_learn_weights()` with `randomized_svd(..., n_iter=2)` and early stopping, (2) a low-rank `_proj()` reducing `X` to `<= 32` dims, and (3) `MiniBatchKMeans` for `n > 3000`. In an isolated subprocess, `n = 20,000` took **`23.01 s`**, **`308.61 MB`** peak `tracemalloc`, and **`517.04 MB`** true OS peak RSS (`peak_wset`).

**Q10. Why report OS peak RSS alongside `tracemalloc`?**  
`tracemalloc` tracks only Python heap allocations and misses native C/BLAS/OpenMP buffers used by NumPy and scikit-learn. Reporting OS peak RSS (`psutil` `peak_wset`) gives the true memory footprint seen by the operating system.

**Q11. Did A-MUNTIE beat every baseline on every dataset?**  
No — and we report this honestly:
- On **Synthetic (10 seeds):** `ours_0` (`97.48%`) beat `B1` (`95.00%`, `p=0.00195`), beat `uniform` (`94.01%`, `p=0.00391`), and slightly edged `B2 Quantile` (`97.07%`, `p=0.13086`).
- On **Real NSL-KDD 4-class attack families:** `ours_0` (`51.36%`) crushed `B1` (`21.97%`, `+29.38 pp`, `p=0.00195`) and edged `B2` (`50.45%`, `p=0.16016`), while at 5% labels `tworound_test` (`53.05%`) tied `RandomForest` (`52.89%`) and trailed `LogisticRegression` (`56.21%`, `p=0.00586`).
- On **Real German Credit (`credit-g`):** `B1` (`57.82%`) beat `ours_0` (`50.32%`, `p=0.00195`) and `LogisticRegression` (`59.32%`) beat `tworound_test` (`51.53%`, `p=0.00391`).

**Q12. Why did you add `QuantileTransformer + KMeans` (Baseline B2)?**  
On NSL-KDD, raw byte counts have extreme skew, so `OHE + RobustScaler + KMeans` collapses to `21.97%`. Adding `QuantileTransformer` tests how much of A-MUNTIE's `+29.38 pp` gain comes from handling skew (`B2` jumps to `50.45%`) vs. coupling learning (`ours_0` reaches `51.36%`, `+0.91 pp` over `B2`, `7/0/3`). That is much more scientifically rigorous than comparing only against `B1`.

**Q13. Why expand from 5 seeds to 10 seeds?**  
With 5 seeds, the smallest possible two-sided Wilcoxon `p`-value is `0.0625` (can never cross `α = 0.05`). With **10 seeds**, the minimum possible exact `p`-value drops to **`0.00195`**, enabling real statistical significance testing with Holm-Bonferroni correction.

**Q14. How did you fix the inflated `<OOV>` rate on clean drift control batches?**  
Normal rare training values (below 1% frequency) were being lumped with truly unseen values into `<OOV>`. Separating `rare_rate` (seen in train, bucketed `<RARE>`) from `oov_rate` (genuinely unseen in train) dropped clean control `oov_rate` to **`0.004`** on real NSL-KDD (`10/10` controls classified `none`, `10/10` spikes classified `missing_or_oov_spike`, `10/10` real `KDDTest+` classified `distribution_shift`).

**Q15. How did you verify that `explain()` is faithful and non-redundant?**  
`explain()` aggregates attribution energy by unique source column / column pair / `#num` (zero duplicate entries, asserted in `tests.py`). Across 60 held-out rows, masking the top-3 attributed columns to their **training mode/median** dropped predicted confidence by **`0.6103`** vs. **`0.2524`** for random-3 columns (**2.42× larger drop**).

**Q16. What real bugs did you catch and fix during this final audit?**  
Three key ones: (1) Windows OpenMP/OpenBLAS multi-thread hangs (fixed via `OMP/OPENBLAS/MKL_NUM_THREADS=1`), (2) uninitialized `np.empty` buffer in `_learn_weights(n_iter=0)` for the uniform ablation (fixed with `_fill()`), and (3) `<MISSING>` OOD confound during perturbation faithfulness testing (switched reference to mode/median while reporting both honestly).
