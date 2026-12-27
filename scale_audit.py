"""Scalability (OS RSS + tracemalloc), cardinality quality, real/subtle drift, faithfulness & prototype check."""
import json, os, subprocess, sys, time, tracemalloc
import joblib, numpy as np, pandas as pd, psutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from amuntie import AMUNTIE
from data import make_data
from nsl import load as load_nsl
from run import SEEDS, matched_f1

def _rss_mb():
    mi = psutil.Process().memory_info()
    rss = mi.rss / (1024 ** 2)
    peak = getattr(mi, "peak_wset", mi.rss) / (1024 ** 2)
    return rss, peak

def _scale_worker(n):
    df, y = make_data(n, 42)
    rss0, _ = _rss_mb()
    tracemalloc.start()
    t0 = time.perf_counter()
    m = AMUNTIE(k=4, seed=42).fit(df)
    t1 = time.perf_counter()
    m.active_learn(lambda i: y[i], 50)
    t2 = time.perf_counter()
    _, peak_tm = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss1, peak_rss = _rss_mb()
    regime = "minibatch_kmeans+svd32" if n > 3000 else "full_kmeans+svd32"
    print(json.dumps({
        "n": n, "regime": regime, "feat_dim": int(m.X.shape[1]), "proj_dim": int(m.Xp.shape[1]),
        "fit_s": round(t1 - t0, 3), "al50_s": round(t2 - t1, 3), "total_s": round(t2 - t0, 3),
        "peak_tracemalloc_mb": round(peak_tm / (1024 ** 2), 2),
        "rss_before_mb": round(rss0, 2), "rss_after_mb": round(rss1, 2),
        "os_peak_rss_mb": round(peak_rss, 2),
    }))

def run_scalability():
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    rows = []
    for n in (1000, 5000, 10000, 20000):
        out = subprocess.check_output([sys.executable, __file__, "--worker", str(n)], env=env, text=True)
        row = json.loads(out.strip().splitlines()[-1])
        rows.append(row)
        print(f"[scale] n={row['n']:5d} ({row['regime']}) total={row['total_s']:.2f}s "
              f"tm={row['peak_tracemalloc_mb']:.1f}MB os_peak_rss={row['os_peak_rss_mb']:.1f}MB", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/scalability.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot(df["n"], df["fit_s"], marker="o", label="fit()")
    ax1.plot(df["n"], df["al50_s"], marker="s", label="active_learn(50)")
    ax1.plot(df["n"], df["total_s"], marker="^", lw=2, label="total")
    ax1.axvline(3000, ls="--", color="gray", lw=1, label="regime switch (n=3000)")
    ax1.set_xlabel("Rows (n)"); ax1.set_ylabel("Wall-Clock Time (s)")
    ax1.set_title("Scalability: CPU Runtime (Single Thread)")
    ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

    ax2.plot(df["n"], df["peak_tracemalloc_mb"], marker="o", label="tracemalloc peak (MB)")
    ax2.plot(df["n"], df["os_peak_rss_mb"], marker="s", label="OS peak RSS / peak_wset (MB)")
    ax2.axvline(3000, ls="--", color="gray", lw=1, label="regime switch (n=3000)")
    ax2.set_xlabel("Rows (n)"); ax2.set_ylabel("Memory (MB)")
    ax2.set_title("Scalability: Traced Python vs. True OS RSS")
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/scalability_runtime_ram.png", dpi=150)
    plt.close(fig)

def run_cardinality():
    rows = []
    for n_mv in (15, 50, 100):
        rng = np.random.default_rng(42)
        base, y = make_data(1200, 42)
        base["high_card"] = [f"cat_{rng.integers(0, n_mv)}" for _ in range(len(base))]
        for label, cap in (("uncapped", n_mv), ("capped_15", 15)):
            tracemalloc.start()
            t0 = time.perf_counter()
            m = AMUNTIE(k=4, max_card=cap, seed=42).fit(base)
            t1 = time.perf_counter()
            pred = m.cluster()
            _, peak_tm = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rss, _ = _rss_mb()
            rows.append({
                "n_mv": n_mv, "mode": label, "max_card": cap, "feat_dim": int(m.X.shape[1]),
                "fit_s": round(t1 - t0, 3), "peak_tracemalloc_mb": round(peak_tm / (1024 ** 2), 2),
                "rss_mb": round(rss, 2),
                "macro_f1_0label": round(matched_f1(y, pred), 2),
                "ari_0label": round(float(adjusted_rand_score(y, pred)), 4),
            })
            print(f"[card] n_mv={n_mv:3d} {label:9s} dim={rows[-1]['feat_dim']:4d} "
                  f"fit={rows[-1]['fit_s']:.2f}s tm={rows[-1]['peak_tracemalloc_mb']:.1f}MB "
                  f"F1={rows[-1]['macro_f1_0label']:.1f} ARI={rows[-1]['ari_0label']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/cardinality_audit.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for mode, grp in df.groupby("mode"):
        ax1.plot(grp["n_mv"], grp["fit_s"], marker="o", label=mode)
        ax2.plot(grp["n_mv"], grp["macro_f1_0label"], marker="s", label=mode)
    ax1.set_xlabel("Unique Values (n_mv)"); ax1.set_ylabel("fit() Time (s)")
    ax1.set_title("Cardinality Capping: Fit Time (n=1,200)")
    ax1.legend(); ax1.grid(alpha=0.3)
    ax2.set_xlabel("Unique Values (n_mv)"); ax2.set_ylabel("0-Label Macro-F1 (%)")
    ax2.set_title("Cardinality Capping: Clustering Quality")
    ax2.set_ylim(0, 105); ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/cardinality_speed.png", dpi=150)
    plt.close(fig)

def run_drift():
    # (a) Real NSL-KDD drift across 10 seeds
    (Xtr, ytr), (Xte, yte) = load_nsl("data/KDDTrain+.txt"), load_nsl("data/KDDTest+.txt")
    nsl_res = {"control": [], "missing_oov_spike": [], "real_kddtest_shift": []}
    for seed in SEEDS:
        tr, ctrl, _, _ = train_test_split(Xtr, ytr, train_size=1400, test_size=400,
                                          stratify=ytr, random_state=seed)
        te_s, _, _, _ = train_test_split(Xte, yte, train_size=400, stratify=yte, random_state=seed)
        tr, ctrl, te_s = tr.reset_index(drop=True), ctrl.reset_index(drop=True), te_s.reset_index(drop=True)
        bad = ctrl.copy()
        bad.loc[:100, "protocol_type"] = None
        bad.loc[:80, "service"] = "zero_day_svc"
        bad.loc[:40, "src_bytes"] = np.nan
        m = AMUNTIE(k=4, seed=seed).fit(tr)
        nsl_res["control"].append(m.drift(ctrl, return_details=True))
        nsl_res["missing_oov_spike"].append(m.drift(bad, return_details=True))
        nsl_res["real_kddtest_shift"].append(m.drift(te_s, return_details=True))

    # (b) Gradual/subtle synthetic shift sensitivity (0, 10, 20, 30% shifted rows)
    levels = (0.0, 0.1, 0.2, 0.3, 1.0)
    subtle = {f"{int(p*100)}%": [] for p in levels}
    for seed in SEEDS:
        df, y = make_data(900, seed)
        tr, te = df[:650].reset_index(drop=True), df[650:].reset_index(drop=True)
        m = AMUNTIE(k=4, seed=seed).fit(tr)
        rng = np.random.default_rng(seed)
        for p in levels:
            b = te.copy()
            n_s = int(round(p * len(b)))
            if n_s > 0:
                idx = rng.choice(len(b), n_s, replace=False)
                b.loc[idx, "protocol"] = "icmp"
                b.loc[idx, "flag_a"] = "A1"
                b.loc[idx, "bytes"] = b.loc[idx, "bytes"] * 6 + 3000
            subtle[f"{int(p*100)}%"].append(m.drift(b, return_details=True))

    def _agg(items):
        counts = pd.Series([x["drift_type"] for x in items]).value_counts().to_dict()
        return {
            "counts": {k: int(v) for k, v in counts.items()},
            "mean_js": round(float(np.mean([x["js"] for x in items])), 4),
            "mean_js_thr": round(float(np.mean([x["js_threshold"] for x in items])), 4),
            "mean_unseen_delta": round(float(np.mean([x["unseen_delta"] for x in items])), 4),
            "mean_miss_rate": round(float(np.mean([x["missing_rate"] for x in items])), 4),
            "mean_rare_rate": round(float(np.mean([x["rare_rate"] for x in items])), 4),
            "mean_oov_rate": round(float(np.mean([x["oov_rate"] for x in items])), 4),
        }

    summary = {
        "n_seeds": len(SEEDS),
        "nsl_kdd_4class": {k: _agg(v) for k, v in nsl_res.items()},
        "synthetic_subtle_shift": {k: _agg(v) for k, v in subtle.items()},
    }
    with open("results/drift_results.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\n=== Drift Summary (10 seeds) ===")
    for grp, d in summary.items():
        if isinstance(d, dict):
            for k, v in d.items():
                print(f"  [{grp}] {k:20s}: {v['counts']} js={v['mean_js']:.3f}/{v['mean_js_thr']:.3f} "
                      f"un_d={v['mean_unseen_delta']:+.3f} rare={v['mean_rare_rate']:.3f} oov={v['mean_oov_rate']:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    cats = ["control", "missing_oov_spike", "real_kddtest_shift"]
    ax1.bar(cats, [summary["nsl_kdd_4class"][c]["mean_js"] for c in cats], label="mean JS", color="#2b6cb0")
    ax1.plot(cats, [summary["nsl_kdd_4class"][c]["mean_js_thr"] for c in cats], "r--o", label="JS threshold")
    ax1.set_ylabel("Jensen-Shannon Distance"); ax1.set_title("Real NSL-KDD Drift (10 Seeds)")
    ax1.tick_params(axis="x", labelsize=8); ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

    lv_lbls = list(subtle.keys())
    ax2.plot(lv_lbls, [summary["synthetic_subtle_shift"][k]["mean_js"] for k in lv_lbls],
             marker="o", lw=2, label="mean JS")
    ax2.plot(lv_lbls, [summary["synthetic_subtle_shift"][k]["mean_js_thr"] for k in lv_lbls],
             "r--", label="JS threshold")
    ax2.set_xlabel("Fraction of Shifted Rows"); ax2.set_ylabel("Jensen-Shannon Distance")
    ax2.set_title("Subtle / Gradual Shift Sensitivity (10 Seeds)")
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/drift_calibration.png", dpi=150)
    plt.close(fig)

def run_explanations_and_prototype():
    df, y = make_data(900, 42)
    tr, te = df[:700].reset_index(drop=True), df[700:].reset_index(drop=True)
    m = AMUNTIE(k=4, seed=42).fit(tr)
    m.active_learn(lambda i: y[:700][i], 35)

    # Save & reload live prototype in demo_artifacts/ (keeping results/ strictly clean)
    os.makedirs("demo_artifacts", exist_ok=True)
    proto_path = "demo_artifacts/compact_prototype.joblib"
    joblib.dump(m, proto_path)
    m_loaded = joblib.load(proto_path)

    oov_row = te.iloc[[0]].copy()
    oov_row["protocol"] = None
    oov_row["service"] = "never_seen_svc"
    oov_row["bytes"] = np.nan

    t0 = time.perf_counter()
    pred_oov = int(m_loaded.predict(oov_row)[0])
    exp_oov = m_loaded.explain(oov_row)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    exp_norm = m_loaded.explain(te.iloc[[0]])

    # Multi-row top-3 vs random-3 faithfulness (both mode/median baseline and <MISSING> injection)
    nn = NearestNeighbors(n_neighbors=15).fit(m_loaded.Xp)
    def _prob(dframe):
        d, nb = nn.kneighbors(m_loaded._proj(m_loaded.transform(dframe)))
        s = np.median(d) + 1e-12
        w = np.exp(-d ** 2 / (2 * s * s)) + 1e-12
        p = np.einsum("ij,ijc->ic", w, m_loaded.prob[nb])
        return p / (p.sum(1, keepdims=True) + 1e-12)

    modes = {c: tr[c].mode().iloc[0] for c in m_loaded.cat}
    meds = {c: float(tr[c].median()) for c in m_loaded.num}
    all_cols = list(tr.columns)
    rng = np.random.default_rng(42)
    td_mod, rd_mod, td_mis, rd_mis = [], [], [], []
    for r in range(60):
        row = te.iloc[[r]]
        p0 = _prob(row)[0]
        c0 = int(p0.argmax())
        top = m_loaded.explain(row, top=3)["top"]
        tc = sorted({c for lbl, _ in top for c in (
            m_loaded.num if lbl == "numeric columns" else [p.split("=", 1)[0] for p in lbl.split(" & ")])})[:3]
        if len(tc) < 3:
            tc += [c for c in all_cols if c not in tc][:3 - len(tc)]
        rc = list(rng.choice(all_cols, 3, replace=False))
        for kind, td, rd in (("mod", td_mod, rd_mod), ("mis", td_mis, rd_mis)):
            rt, rr = row.copy(), row.copy()
            for c in tc:
                rt[c] = (meds[c] if c in m_loaded.num else modes[c]) if kind == "mod" else (np.nan if c in m_loaded.num else None)
            for c in rc:
                rr[c] = (meds[c] if c in m_loaded.num else modes[c]) if kind == "mod" else (np.nan if c in m_loaded.num else None)
            td.append(float(p0[c0] - _prob(rt)[0, c0]))
            rd.append(float(p0[c0] - _prob(rr)[0, c0]))

    # Real NSL-KDD sample explanation
    Xtr, ytr = load_nsl("data/KDDTrain+.txt")
    Xte, _ = load_nsl("data/KDDTest+.txt")
    a, _, ya, _ = train_test_split(Xtr, ytr, train_size=1200, stratify=ytr, random_state=42)
    mn = AMUNTIE(k=4, seed=42).fit(a.reset_index(drop=True))
    mn.active_learn(lambda i: ya[i], 60)
    nsl_row = Xte.iloc[[0]].copy()
    nsl_exp = mn.explain(nsl_row)

    payload = {
        "synthetic_normal_row": exp_norm,
        "synthetic_oov_missing_row": {"pred": pred_oov, **exp_oov},
        "nsl_kdd_row0": nsl_exp,
        "faithfulness_60_rows": {
            "mode_median_masking": {"top3_mean_drop": round(float(np.mean(td_mod)), 4),
                                    "random3_mean_drop": round(float(np.mean(rd_mod)), 4)},
            "missing_token_injection": {"top3_mean_drop": round(float(np.mean(td_mis)), 4),
                                        "random3_mean_drop": round(float(np.mean(rd_mis)), 4),
                                        "note": "Injecting <MISSING> adds OOD shift confound; mode/median is the baseline reference."},
        },
        "prototype_check": {
            "path": proto_path,
            "size_mb": round(os.path.getsize(proto_path) / (1024 ** 2), 2),
            "live_1row_predict_plus_explain_ms": round(latency_ms, 2),
        },
    }
    with open("results/explanations_sample.json", "w") as fh:
        json.dump(payload, fh, indent=2)
    print("\n=== Explanations, Faithfulness & Prototype ===")
    print(json.dumps(payload, indent=2))

def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _scale_worker(int(sys.argv[2]))
        return
    run_scalability()
    run_cardinality()
    run_drift()
    run_explanations_and_prototype()

if __name__ == "__main__":
    main()
