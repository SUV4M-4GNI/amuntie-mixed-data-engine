"""10-seed synthetic benchmark, ablations, Wilcoxon stats, robustness & charts."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import QuantileTransformer
from amuntie import AMUNTIE
from data import make_data

SEEDS = (42, 7, 123, 2024, 99, 101, 202, 303, 404, 505)

def f1(y, p):
    return 100.0 * f1_score(y, p, average="macro", zero_division=0)

def matched_f1(y, p):
    """Cluster ids are arbitrary: match them to classes via Hungarian algorithm."""
    y, p = np.asarray(y, int), np.asarray(p, int)
    n_c = int(max(y.max(), p.max())) + 1
    t = np.zeros((n_c, n_c))
    np.add.at(t, (p, y), 1)
    m = dict(zip(*linear_sum_assignment(-t)))
    return f1(y, [m[v] for v in p])

def onehot(tr, te, quantile=False):
    """One-hot + scaled numbers, fitted strictly on train."""
    num = list(tr.select_dtypes("number").columns)
    med = tr[num].median().fillna(0)
    tr_n = tr[num].fillna(med)
    te_n = te[num].fillna(med)
    if num and quantile:
        qt = QuantileTransformer(n_quantiles=min(200, len(tr)),
                                 output_distribution="normal", random_state=42)
        tr_s = pd.DataFrame(qt.fit_transform(tr_n), columns=num, index=tr.index)
        te_s = pd.DataFrame(qt.transform(te_n), columns=num, index=te.index)
    elif num:
        iqr = (tr[num].quantile(0.75) - tr[num].quantile(0.25)).replace(0, 1).fillna(1)
        tr_s = (tr_n - med) / iqr
        te_s = (te_n - med) / iqr
    else:
        tr_s, te_s = tr_n, te_n
    enc = lambda d, s: pd.get_dummies(d.assign(**{c: s[c] for c in num}), dtype=float)
    a = enc(tr, tr_s)
    b = enc(te, te_s).reindex(columns=a.columns, fill_value=0.0)
    return a.to_numpy(float), b.to_numpy(float)

def evaluate(tr, ytr, te, yte, k, seed, share=0.05):
    budget = max(8, int(share * len(tr)))
    ytr, yte = np.asarray(ytr, int), np.asarray(yte, int)
    A, B = onehot(tr, te, quantile=False)
    AQ, _ = onehot(tr, te, quantile=True)
    r = {
        "onehot_kmeans_0": matched_f1(ytr, KMeans(k, n_init=10, random_state=seed).fit_predict(A)),
        "quantile_kmeans_0": matched_f1(ytr, KMeans(k, n_init=10, random_state=seed).fit_predict(AQ)),
    }
    mu = AMUNTIE(k=k, seed=seed).fit(tr)
    mu._learn_weights(n_iter=0)
    r["ours_uniform_0"] = matched_f1(ytr, mu.cluster())

    for mode in ("random", "diverse", "tworound"):
        m = AMUNTIE(k=k, seed=seed).fit(tr)
        labels = m.cluster()
        if mode == "random":
            r["ours_0"] = matched_f1(ytr, labels)
        if mode == "tworound":
            idx = m.active_learn(lambda i: ytr[i], budget)
        else:
            idx = (m.query(budget) if mode == "diverse" else
                   np.random.default_rng(seed).choice(len(tr), budget, replace=False))
            m.add_labels(idx, ytr[idx])
            m.propagate(idx, ytr[idx])
        unlabeled = np.setdiff1d(np.arange(len(tr)), idx)
        r[mode + "_train"] = f1(ytr[unlabeled], m.classes[m.prob.argmax(1)][unlabeled])
        r[mode + "_test"] = f1(yte, m.predict(te))
    for name, clf in (("forest_test", RandomForestClassifier(random_state=seed)),
                      ("logreg_test", LogisticRegression(max_iter=1000))):
        r[name] = f1(yte, clf.fit(A[idx], ytr[idx]).predict(B))
    return r, m

def wilcoxon_report(df, pairs):
    """Exact two-sided Wilcoxon signed-rank + Holm-Bonferroni adjustment."""
    raw = []
    for a, b in pairs:
        diff = df[a].to_numpy(float) - df[b].to_numpy(float)
        wins = int((diff > 1e-9).sum())
        losses = int((diff < -1e-9).sum())
        ties = len(diff) - wins - losses
        if np.allclose(diff, 0):
            p = 1.0
        else:
            p = float(wilcoxon(diff, alternative="two-sided", method="exact").pvalue)
        raw.append({
            "a": a, "b": b, "mean_diff_pp": round(float(diff.mean()), 3),
            "wins": wins, "ties": ties, "losses": losses, "p_exact": p,
        })
    order = np.argsort([x["p_exact"] for x in raw])
    m = len(raw)
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * raw[i]["p_exact"]))
        adj[i] = val
        prev = val
    for i, x in enumerate(raw):
        x["p_holm"] = round(float(adj[i]), 6)
        x["p_exact"] = round(float(x["p_exact"]), 6)
    return raw

def spoil(df, rate, seed=7):
    """Add missing values and unseen categories to test rows (labels untouched)."""
    r, out = np.random.default_rng(seed), df.copy()
    out.loc[r.random(len(df)) < rate, "protocol"] = None
    out.loc[r.random(len(df)) < rate / 2, "service"] = "never_seen"
    out.loc[r.random(len(df)) < rate / 3, "bytes"] = np.nan
    return out

def main():
    rows, curve = [], []
    rates = (0.0, 0.1, 0.2, 0.3)
    for seed in SEEDS:
        df, y = make_data(900, seed)
        tr, te = df[:700].reset_index(drop=True), df[700:].reset_index(drop=True)
        r, m = evaluate(tr, y[:700], te, y[700:], 4, seed)
        rows.append(r)
        curve.append([f1(y[700:], m.predict(spoil(te, q))) for q in rates])
        print(f"[synth] seed={seed} ours_0={r['ours_0']:.1f} tworound={r['tworound_test']:.1f} "
              f"rf={r['forest_test']:.1f} b2={r['quantile_kmeans_0']:.1f}", flush=True)

    out = pd.DataFrame(rows, index=SEEDS)
    out.index.name = "seed"
    out.to_csv("results/metrics_synth_10seed.csv")
    summary = out.agg(["mean", "std"]).T.round(2)
    print("\n=== Synthetic 10-Seed Macro-F1 (%) ===")
    print(summary)

    pairs = [
        ("ours_0", "onehot_kmeans_0"),
        ("ours_0", "quantile_kmeans_0"),
        ("ours_0", "ours_uniform_0"),
        ("diverse_test", "random_test"),
        ("tworound_test", "random_test"),
        ("tworound_test", "forest_test"),
        ("tworound_test", "logreg_test"),
    ]
    stats = wilcoxon_report(out, pairs)
    with open("results/wilcoxon_stats.json", "w") as fh:
        json.dump({"n_seeds": len(SEEDS), "min_two_sided_p": round(2 / (2 ** len(SEEDS)), 6),
                   "comparisons": stats}, fh, indent=2)
    print("\n=== Exact Wilcoxon Signed-Rank (Holm-Bonferroni) ===")
    for s in stats:
        print(f"  {s['a']} vs {s['b']}: {s['mean_diff_pp']:+.2f} pp (W/T/L {s['wins']}/{s['ties']}/{s['losses']}) "
              f"p={s['p_exact']:.5f} p_holm={s['p_holm']:.5f}")

    # Missing + OOV robustness curve
    cdf = pd.DataFrame(curve, index=SEEDS, columns=[f"{int(q*100)}%" for q in rates])
    cdf.index.name = "seed"
    cdf.to_csv("results/missing_oov_robustness.csv")
    cmean, cstd = cdf.mean(), cdf.std()
    print("\nF1 at 0/10/20/30% missing+unseen:", np.round(cmean.to_numpy(), 2), "±", np.round(cstd.to_numpy(), 2))

    # Last-seed confusion matrix
    cm = confusion_matrix(y[700:], m.predict(te))
    pd.DataFrame(cm, index=[f"true_{i}" for i in range(4)],
                 columns=[f"pred_{i}" for i in range(4)]).to_csv("results/confusion_matrix.csv")
    print("confusion matrix (last seed=505):\n", cm)

    # Figures
    fig, ax = plt.subplots(figsize=(9, 5.2))
    order_s = summary.sort_values("mean")
    ax.barh(order_s.index, order_s["mean"], xerr=order_s["std"], capsize=3, color="#2b6cb0")
    ax.set_xlabel("Macro-F1 (%)")
    ax.set_title("Synthetic Mixed-Data Benchmark (10 Seeds, Mean ± SD)")
    ax.set_xlim(0, 105)
    for i, (idx_name, row_s) in enumerate(order_s.iterrows()):
        ax.text(min(101, row_s["mean"] + row_s["std"] + 1), i, f"{row_s['mean']:.1f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig("figures/synth_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    xs = [int(q * 100) for q in rates]
    ax.errorbar(xs, cmean.to_numpy(), yerr=cstd.to_numpy(), marker="o", capsize=4, lw=2, color="#2f855a")
    ax.set_xlabel("Injected Missing + Unseen Corruption Rate (%)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("Synthetic Robustness to Missing & Unseen Values (10 Seeds)")
    ax.set_ylim(max(0, cmean.min() - 15), 102)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/oov_missing_robustness.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, shrink=0.8)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xlabel("Predicted Class"); ax.set_ylabel("True Class")
    ax.set_title("Synthetic Confusion Matrix (Two-Round AL, Seed 505)")
    plt.tight_layout()
    plt.savefig("figures/confusion_matrix.png", dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    main()
