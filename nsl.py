"""10-seed real benchmarks: NSL-KDD (4-class attack families) + German Credit (credit-g)."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from run import SEEDS, evaluate, wilcoxon_report

# Column indices in the 43-column NSL-KDD files
COLS = {0: "duration", 1: "protocol_type", 2: "service", 3: "flag", 4: "src_bytes",
        5: "dst_bytes", 7: "wrong_fragment", 9: "hot", 11: "logged_in", 22: "count",
        23: "srv_count", 24: "serror_rate", 26: "rerror_rate", 28: "same_srv_rate",
        29: "diff_srv_rate", 31: "dst_host_count", 32: "dst_host_srv_count",
        33: "dst_host_same_srv_rate", 37: "dst_host_serror_rate"}
DOS = "back land neptune pod smurf teardrop mailbomb apache2 processtable udpstorm".split()
PROBE = "ipsweep nmap portsweep satan mscan saint".split()
NSL_CLASSES = ["Normal", "DoS", "Probe", "R2L+U2R"]

def load(path):
    """Load NSL-KDD as 4-class attack families: Normal(0), DoS(1), Probe(2), R2L+U2R(3)."""
    raw = pd.read_csv(path, header=None)
    y = np.array([0 if a == "normal" else 1 if a in DOS else 2 if a in PROBE else 3
                  for a in raw[41]], dtype=int)
    return raw[list(COLS)].rename(columns=COLS), y

def load_business(cache="data/credit_g.csv"):
    """Load cached OpenML German Credit (credit-g); fetch once if missing."""
    if not os.path.exists(cache):
        try:
            d = fetch_openml("credit-g", version=1, as_frame=True, data_home="data/openml_cache")
            d.frame.to_csv(cache, index=False)
        except Exception as exc:
            print(f"[business] SKIP: failed to load/download credit-g: {exc}", flush=True)
            return None, None
    df = pd.read_csv(cache)
    y = (df["class"].astype(str).str.strip().str.lower() == "good").astype(int).to_numpy()
    return df.drop(columns=["class"]), y

def main():
    pairs = [
        ("ours_0", "onehot_kmeans_0"),
        ("ours_0", "quantile_kmeans_0"),
        ("ours_0", "ours_uniform_0"),
        ("diverse_test", "random_test"),
        ("tworound_test", "random_test"),
        ("tworound_test", "forest_test"),
        ("tworound_test", "logreg_test"),
    ]
    real_stats = {}

    # 1. Real NSL-KDD (4-class attack families: Normal, DoS, Probe, R2L+U2R)
    (Xtr, ytr), (Xte, yte) = load("data/KDDTrain+.txt"), load("data/KDDTest+.txt")
    rows = []
    for seed in SEEDS:
        a, _, ya, _ = train_test_split(Xtr, ytr, train_size=1600, stratify=ytr, random_state=seed)
        b, _, yb, _ = train_test_split(Xte, yte, train_size=600, stratify=yte, random_state=seed)
        r, _ = evaluate(a.reset_index(drop=True), ya, b.reset_index(drop=True), yb, 4, seed)
        rows.append(r)
        print(f"[NSL-KDD 4-class] seed={seed} ours_0={r['ours_0']:.1f} b1={r['onehot_kmeans_0']:.1f} "
              f"b2={r['quantile_kmeans_0']:.1f} tworound={r['tworound_test']:.1f} rf={r['forest_test']:.1f}", flush=True)
    out_nsl = pd.DataFrame(rows, index=SEEDS)
    out_nsl.index.name = "seed"
    out_nsl.to_csv("results/results_nsl_10seed.csv")
    sum_nsl = out_nsl.agg(["mean", "std"]).T.round(2)
    print("\n=== Real NSL-KDD 4-Class Attack Families (Normal, DoS, Probe, R2L+U2R) — 10 Seeds ===")
    print(sum_nsl)
    real_stats["nsl_kdd_4class"] = wilcoxon_report(out_nsl, pairs)

    # 2. Real Business Tabular Dataset: German Credit (credit-g, 2 classes)
    Xb, yb = load_business()
    sum_biz = None
    if Xb is not None:
        brows = []
        for seed in SEEDS:
            tr, te, y_tr, y_te = train_test_split(Xb, yb, train_size=750, stratify=yb, random_state=seed)
            r, _ = evaluate(tr.reset_index(drop=True), y_tr, te.reset_index(drop=True), y_te, 2, seed)
            brows.append(r)
            print(f"[credit-g] seed={seed} ours_0={r['ours_0']:.1f} b1={r['onehot_kmeans_0']:.1f} "
                  f"b2={r['quantile_kmeans_0']:.1f} tworound={r['tworound_test']:.1f} rf={r['forest_test']:.1f}", flush=True)
        out_biz = pd.DataFrame(brows, index=SEEDS)
        out_biz.index.name = "seed"
        out_biz.to_csv("results/results_business_10seed.csv")
        sum_biz = out_biz.agg(["mean", "std"]).T.round(2)
        print("\n=== Real Business Dataset: German Credit (credit-g, 2 Classes) — 10 Seeds ===")
        print(sum_biz)
        real_stats["german_credit_g"] = wilcoxon_report(out_biz, pairs)

    with open("results/wilcoxon_real_stats.json", "w") as fh:
        json.dump({"n_seeds": len(SEEDS), "min_two_sided_p": round(2 / (2 ** len(SEEDS)), 6),
                   "datasets": real_stats}, fh, indent=2)

    for ds_name, comps in real_stats.items():
        print(f"\n=== Wilcoxon ({ds_name}) ===")
        for s in comps:
            print(f"  {s['a']} vs {s['b']}: {s['mean_diff_pp']:+.2f} pp (W/T/L {s['wins']}/{s['ties']}/{s['losses']}) "
                  f"p={s['p_exact']:.5f} p_holm={s['p_holm']:.5f}")

    # Combined 2-panel figure
    ncols = 2 if sum_biz is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.8 * ncols, 5.2), sharey=False)
    if ncols == 1:
        axes = [axes]
    for ax, (title, smry, color) in zip(axes, [
        ("Real NSL-KDD: 4-Class Attack Families\n(Normal, DoS, Probe, R2L+U2R) — 10 Seeds", sum_nsl, "#c05621"),
        ("Real Business Data: German Credit (credit-g)\n(Binary Credit Risk) — 10 Seeds", sum_biz, "#2b6cb0"),
    ]):
        if smry is None:
            continue
        ord_s = smry.sort_values("mean")
        ax.barh(ord_s.index, ord_s["mean"], xerr=ord_s["std"], capsize=3, color=color)
        ax.set_xlabel("Macro-F1 (%)")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 100)
        for i, (_, rs) in enumerate(ord_s.iterrows()):
            ax.text(min(96, rs["mean"] + rs["std"] + 1), i, f"{rs['mean']:.1f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig("figures/real_benchmarks.png", dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    main()
