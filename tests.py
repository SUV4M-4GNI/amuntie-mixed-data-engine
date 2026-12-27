"""Automated verification suite for Compact A-MUNTIE."""
import warnings
import numpy as np
from sklearn.neighbors import NearestNeighbors
from amuntie import AMUNTIE
from data import make_data

def _prob(m, df):
    k = min(15, len(m.Xp))
    d, nb = NearestNeighbors(n_neighbors=k).fit(m.Xp).kneighbors(m._proj(m.transform(df)))
    s = np.median(d) + 1e-12
    w = np.exp(-d ** 2 / (2 * s * s)) + 1e-12
    p = np.einsum("ij,ijc->ic", w, m.prob[nb])
    return p / (p.sum(1, keepdims=True) + 1e-12)

def _col_group(label):
    if label == "numeric columns":
        return "#num"
    return " & ".join(p.split("=", 1)[0] for p in label.split(" & "))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", UserWarning)

    df, y = make_data(900, 1)
    tr, te = df[:600].reset_index(drop=True), df[600:750].reset_index(drop=True)
    m = AMUNTIE(k=4).fit(tr)

    # 1. Missing and unseen values produce finite embeddings
    bad = te.copy()
    bad.loc[:30, "protocol"] = None
    bad.loc[:20, "service"] = "never_seen"
    bad.loc[:8, "bytes"] = np.nan
    assert np.isfinite(m.transform(bad)).all()
    print("PASS missing and unseen values")

    # 2. Active learning exact budget, zero repeats, zero test-label leakage
    queried = []
    def oracle(i):
        i = np.asarray(i)
        assert (i >= 0).all() and (i < len(tr)).all(), "oracle accessed out-of-train index"
        queried.extend(i.tolist())
        return y[:600][i]
    idx = m.active_learn(oracle, 30)
    assert len(idx) == 30 and len(set(idx)) == 30 and len(set(queried)) == 30
    print("PASS label budget, no repeats, zero test leakage")

    # 3. Prediction validity on corrupted unseen rows
    assert set(m.predict(bad)) <= set(y)
    print("PASS prediction on new rows")

    # 4. Calibrated drift separation + clean control false-positive & OOV check
    shift = te.assign(protocol="icmp", flag_a="A1", bytes=te.bytes * 6 + 3000)
    d_ctrl = m.drift(te, return_details=True)
    d_bad = m.drift(bad, return_details=True)
    d_shift = m.drift(shift, return_details=True)
    res = (d_ctrl["drift_type"], d_bad["drift_type"], d_shift["drift_type"])
    print("drift:", res, f"ctrl_oov={d_ctrl['oov_rate']:.3f} ctrl_rare={d_ctrl['rare_rate']:.3f} bad_oov={d_bad['oov_rate']:.3f}")
    assert res == ("none", "missing_or_oov_spike", "distribution_shift")
    assert d_ctrl["oov_rate"] < 0.05 and d_bad["oov_rate"] > d_ctrl["oov_rate"]
    print("PASS drift separation and clean control OOV check")

    # 5. Explanation deduplication + top-3 vs random-3 perturbation faithfulness
    exp = m.explain(bad.iloc[[0]])
    print("explain:", exp)
    assert len(exp["top"]) == 3
    src_keys = [_col_group(lbl) for lbl, _ in exp["top"]]
    assert len(set(src_keys)) == 3, f"duplicate sources in explain(): {src_keys}"

    rng = np.random.default_rng(0)
    all_cols = list(tr.columns)
    modes = {c: tr[c].mode().iloc[0] for c in m.cat}
    meds = {c: float(tr[c].median()) for c in m.num}
    top_drops, rnd_drops = [], []
    for r in range(min(30, len(te))):
        row = te.iloc[[r]]
        p0 = _prob(m, row)[0]
        c0 = int(p0.argmax())
        e = m.explain(row, top=3)["top"]
        top_cols = sorted({c for lbl, _ in e for c in (
            m.num if lbl == "numeric columns" else [p.split("=", 1)[0] for p in lbl.split(" & ")])})[:3]
        if len(top_cols) < 3:
            top_cols += [c for c in all_cols if c not in top_cols][:3 - len(top_cols)]
        rnd_cols = list(rng.choice(all_cols, 3, replace=False))
        r_top, r_rnd = row.copy(), row.copy()
        for c in top_cols:
            r_top[c] = meds[c] if c in m.num else modes[c]
        for c in rnd_cols:
            r_rnd[c] = meds[c] if c in m.num else modes[c]
        top_drops.append(p0[c0] - _prob(m, r_top)[0, c0])
        rnd_drops.append(p0[c0] - _prob(m, r_rnd)[0, c0])
    mt, mr = float(np.mean(top_drops)), float(np.mean(rnd_drops))
    print(f"faithfulness (mode/median masking): top3_drop={mt:.4f} vs random3_drop={mr:.4f}")
    assert mt > mr, f"expected top-3 drop ({mt:.4f}) > random-3 drop ({mr:.4f})"
    print("PASS explain deduplication and faithfulness")

    # 6. Zero spectral connectivity warnings
    spec_warn = [w for w in caught if "not fully connected" in str(w.message).lower()
                 or "spectral" in str(w.message).lower()]
    assert not spec_warn, f"unexpected spectral warnings: {spec_warn}"
    print("PASS zero spectral connectivity warnings")

print("ALL PASSED")
