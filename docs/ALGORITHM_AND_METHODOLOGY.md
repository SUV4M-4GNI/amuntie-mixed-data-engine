# Algorithm and Methodology — Compact A-MUNTIE

**Project Title:** Compact A-MUNTIE: CPU-Only, Memory-Bounded Mixed-Data Coupling Learning, Active Selection & Drift Diagnostics  
**Base Paper:** Zhu, Cao, & Yin, *"Unsupervised Heterogeneous Coupling Learning for Categorical Representation"*, IEEE TPAMI (2020), arXiv:2007.10720  
**Core Implementation:** [amuntie.py](../amuntie.py) (347 lines, single `AMUNTIE` class + 2 tiny module helpers `clean`, `kernels`)

---

## 1. End-to-End Pipeline

```mermaid
flowchart TD
    A["Raw Mixed DataFrame (train only)"] --> B["clean() + vocab cap (15 + MISSING/RARE/OOV)"]
    A --> C["Numeric median/IQR scaling + 5 quantile bins"]
    B --> D["Top-3 NMI column-pair composite columns"]
    C --> D
    D --> E["Intra (frequency) + Inter (conditional prob) couplings"]
    E --> F["5 kernels per coupling + numeric raw & 32-landmark RBF"]
    F --> G["Alternating randomized SVD (n_iter=2) + KL-regularized softmax (tau=0.15)"]
    G --> H["Low-rank projection _proj() (<=32 dims when d > 48)"]
    H --> I["4-view consensus clustering (KMeans / MiniBatchKMeans + Ward on <=300 centers)"]
    I --> J["2-round representative active learning (oracle sees queried train idx only)"]
    J --> K["Sparse CSR 15-kNN label propagation + out-of-sample kNN predict()"]
    H --> L["Leakage-free bootstrap drift() separating RARE vs OOV"]
    H --> M["Deduplicated group-level explain() (unique source col / pair / #num)"]
```

---

## 2. Mapping from UNTIE (2020) to Compact A-MUNTIE

| UNTIE (2020) Component | Compact A-MUNTIE Implementation | Engineering Reason |
|---|---|---|
| Intra coupling (Eq. 1) | Smoothed value frequency `(+1)/(n+nv)` | Guarantees safe non-zero entries for `<MISSING>`, `<RARE>`, `<OOV>` |
| Inter coupling (Eq. 3–4) | Smoothed `p(val \| other val)` across unrelated columns | Avoids division by zero and self/parent-child leakage |
| 14 kernels (§6.1.4) | 5 kernels: linear, degree-2 poly, 3 RBFs at `0.5/1.0/2.5 × med` | Compact and adaptive to data scale |
| Diagonal weights `α, β` (Eq. 8–13) | Closed-form softmax updates over `loss_i = 1 - ||Hᵀf_i||² + pen_i` | Removes `ω = 0` trivial minimum via entropy / KL-to-uniform regularization |
| Categorical only | Numeric columns binned for couplings + robust-scaled raw + 32-landmark RBF | Native mixed-type tabular support |
| No higher-order pairs | Top `n_pairs = 3` pairs by NMI joined as `a&b` | Captures multi-way interactions (e.g., 3-way flag parity) |
| All couplings compete | Equal total weight budget per source column group (`self.group`) | Stops redundant blocks from one column drowning others |
| No active / drift / explain | 2-round representative `query()`, bootstrap `drift()`, grouped `explain()` | Practical semi-supervised workflow on commodity CPUs |

---

## 3. Compact Optimization & Scalability Choices

1. **Why `tau = 0.15` (locked default):** Verified against `tau = 0.5` and uniform weights over 10 seeds before locking:
   - Synthetic (`data.py`): `tau=0.15` **97.40 ± 0.85%** vs. `tau=0.5` `95.88 ± 2.03%` vs. `uniform` `95.71 ± 1.48%`
   - Real NSL-KDD (4-class): `tau=0.15` **51.11 ± 1.52%** vs. `tau=0.5` `50.64 ± 1.68%` vs. `uniform` `50.76 ± 1.39%`
2. **Preallocated `float32` Buffer + `n_iter=2` SVD + Early Stop:** `_learn_weights()` reuses a single `float32` matrix `X`, uses `randomized_svd(X, k, n_iter=2)` (avoiding sklearn's default `n_iter=7`), and stops early when `max|E - E_prev| < 1e-4`. An internal `_fill()` helper ensures exact final weights in `self.X` even when `n_iter=0` (uniform ablation).
3. **Low-Rank Projection (`_proj`) + Regime Switch (`n > 3000`):** Fitted strictly on `self.X` (already zero-mean), `_proj()` projects to `<= 32` components when `X.shape[1] > 48`. Clustering, querying, and `_pick_k()` switch from `KMeans` to `MiniBatchKMeans(batch_size=1024)` when `n > 3000`. `propagate()` and `predict()` run `NearestNeighbors` in `self.Xp`.
4. **Zero Dense `(n, n)` Matrices:** Label propagation uses `scipy.sparse.csr_matrix` over a symmetrized 15-NN graph. Consensus clustering uses Hungarian-aligned 4-view voting (no `(n, n)` co-association matrix) and omits `SpectralClustering` (zero disconnected-graph warnings).
5. **Clean `<RARE>` vs. `<OOV>` Drift Reporting:** `_drift_stats()` uses only training data references to compute in-vocab Jensen-Shannon distance (`js`), combined `(<MISSING>+<RARE>+<OOV>)` delta (`unseen_delta`), and separates true `oov_rate` (values never seen in training) from `rare_rate` (values seen in training but bucketed to `<RARE>`) and `missing_rate`. Setting `return_details=True` returns all exact diagnostics.
6. **Zero Data Leakage:** Encoders, medians/IQRs, bin edges, top NMI pairs, landmarks, scalers, SVD projection `_vt`, weights, and drift thresholds are fitted strictly on `X_train`. The active-learning oracle is called only on selected training indices. `y_test` is used solely for final scoring.
