"""Single-file Streamlit frontend dashboard for Compact A-MUNTIE."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import io
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score

from amuntie import AMUNTIE
from data import make_data
from nsl import NSL_CLASSES, load as load_nsl

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

st.set_page_config(
    page_title="A-MUNTIE | Smart Data Analyst Engine",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Clean slate / teal / navy visual theme ----------
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1360px; }
      .hero {
        background: linear-gradient(120deg, #0f2942 0%, #134e5e 65%, #1d6f7a 100%);
        color: #f8fafc; padding: 1.25rem 1.6rem; border-radius: 12px; margin-bottom: 1rem;
      }
      .hero h1 { margin: 0; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em; }
      .hero p { margin: 0.3rem 0 0 0; opacity: 0.9; font-size: 0.94rem; }
      .kpi-card {
        background: #f8fafc; border: 1px solid #e2e8f0; border-left: 4px solid #0d9488;
        border-radius: 8px; padding: 0.75rem 1rem; margin-bottom: 0.5rem;
      }
      .kpi-label { font-size: 0.76rem; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }
      .kpi-value { font-size: 1.45rem; font-weight: 700; color: #0f2942; line-height: 1.25; }
      .kpi-sub { font-size: 0.76rem; color: #64748b; }
      .status-ok { background: #ecfdf5; border: 1px solid #6ee7b7; border-left: 5px solid #059669; padding: 0.9rem 1.1rem; border-radius: 8px; color: #065f46; }
      .status-warn { background: #fffbeb; border: 1px solid #fcd34d; border-left: 5px solid #d97706; padding: 0.9rem 1.1rem; border-radius: 8px; color: #92400e; }
      .status-alert { background: #fef2f2; border: 1px solid #fca5a5; border-left: 5px solid #dc2626; padding: 0.9rem 1.1rem; border-radius: 8px; color: #991b1b; }
      .badge-warn {
        display: inline-block; background: #fef3c7; color: #92400e; border: 1px solid #fcd34d;
        border-radius: 999px; padding: 0.18rem 0.65rem; font-size: 0.8rem; margin: 0.15rem 0.25rem 0.15rem 0;
      }
      .badge-ok {
        display: inline-block; background: #d1fae5; color: #065f46; border: 1px solid #6ee7b7;
        border-radius: 999px; padding: 0.18rem 0.65rem; font-size: 0.8rem; margin: 0.15rem 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi(col, label, value, sub=""):
    col.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def matched_f1(y_true, y_pred):
    yt, yp = np.asarray(y_true, int), np.asarray(y_pred, int)
    n_c = int(max(yt.max(), yp.max())) + 1
    t = np.zeros((n_c, n_c))
    np.add.at(t, (yp, yt), 1)
    m = dict(zip(*linear_sum_assignment(-t)))
    return 100.0 * f1_score(yt, [m[v] for v in yp], average="macro", zero_division=0)


def load_sample(choice):
    if choice == "Synthetic Mixed Orders (900 rows)":
        df, y = make_data(900, 42)
        out = df.copy()
        out["target_class"] = [f"Segment_{i}" for i in y]
        return out, "target_class"
    if choice == "German Credit (credit-g, 1,000 rows)":
        p = DATA_DIR / "credit_g.csv"
        if not p.exists():
            return None, None
        return pd.read_csv(p), "class"
    if choice == "NSL-KDD Sample (4-class, 1,200 train + 400 test)":
        p_tr, p_te = DATA_DIR / "KDDTrain+.txt", DATA_DIR / "KDDTest+.txt"
        if not (p_tr.exists() and p_te.exists()):
            return None, None
        Xtr, ytr = load_nsl(str(p_tr))
        Xte, yte = load_nsl(str(p_te))
        a = Xtr.sample(n=1200, random_state=42).reset_index(drop=True)
        ya = ytr[Xtr.sample(n=1200, random_state=42).index]
        b = Xte.sample(n=400, random_state=42).reset_index(drop=True)
        yb = yte[Xte.sample(n=400, random_state=42).index]
        full = pd.concat([a, b], ignore_index=True)
        full["attack_family"] = [NSL_CLASSES[i] for i in np.r_[ya, yb]]
        return full, "attack_family"
    return None, None


def encode_labels(series):
    vals = series.astype(str).to_numpy()
    classes = sorted(pd.unique(vals).tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    return np.array([c2i[v] for v in vals], dtype=int), classes


def build_profile_table(df_x, labels, model):
    rows = []
    n_total = len(df_x)
    for c in sorted(np.unique(labels)):
        mask = labels == c
        sub = df_x.loc[mask]
        entry = {"Cluster": f"Group {int(c)}", "Count": int(mask.sum()),
                 "Share (%)": round(100.0 * mask.sum() / max(1, n_total), 1)}
        for col in model.num[:4]:
            vals = pd.to_numeric(sub[col], errors="coerce")
            entry[f"avg {col}"] = round(float(vals.mean()), 2) if vals.notna().any() else np.nan
        for col in model.cat[:3]:
            mode_s = sub[col].dropna().astype(str)
            entry[f"top {col}"] = mode_s.mode().iloc[0] if len(mode_s) else "<missing>"
        rows.append(entry)
    return pd.DataFrame(rows)


def run_engine(df_raw, target_col, k_mode, k_manual, max_card, holdout_frac=0.2):
    df_clean = df_raw.reset_index(drop=True)
    if target_col and target_col in df_clean.columns:
        y_all, class_names = encode_labels(df_clean[target_col])
        X_all = df_clean.drop(columns=[target_col])
    else:
        y_all, class_names = None, None
        X_all = df_clean.copy()

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X_all))
    n_tr = max(30, int(round((1.0 - holdout_frac) * len(X_all))))
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
    X_tr = X_all.iloc[tr_idx].reset_index(drop=True)
    X_te = X_all.iloc[te_idx].reset_index(drop=True) if len(te_idx) else X_tr.iloc[:50].copy()
    y_tr = y_all[tr_idx] if y_all is not None else None
    y_te = y_all[te_idx] if (y_all is not None and len(te_idx)) else None

    k_val = None if k_mode == "Auto-k (experimental)" else int(k_manual)
    t0 = time.perf_counter()
    model = AMUNTIE(k=k_val, max_card=int(max_card), seed=42).fit(X_tr)
    labels = model.cluster()
    elapsed = time.perf_counter() - t0

    zero_f1 = matched_f1(y_tr, labels) if y_tr is not None else None
    st.session_state.update({
        "model": model, "X_tr": X_tr, "X_te": X_te, "y_tr": y_tr, "y_te": y_te,
        "class_names": class_names, "target_col": target_col, "labels_0": labels,
        "fit_time_s": elapsed, "zero_f1": zero_f1,
        "al_idx": None, "al_y": None, "al_done": False, "al_metrics": None,
        "drift_res": None, "last_explain": None,
    })


# ---------- Header & Sidebar ----------
st.markdown(
    """
    <div class="hero">
      <h1>◆ A-MUNTIE — Smart Mixed-Data Analyst Engine</h1>
      <p>CPU-only, memory-bounded coupling learning • 0%-label auto-grouping • 5% representative active labeling • plain-English explanations • calibrated drift watchdog</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Engine Controls")
    st.caption("Powered by compact `amuntie.py` (347 lines, no GPU, zero dense n×n matrices).")
    if st.session_state.get("model") is not None:
        m_sb = st.session_state["model"]
        st.success(f"Model active: **{len(st.session_state['X_tr'])}** train rows • **{m_sb.k_}** groups")
        st.write(f"- Categorical cols: `{len(m_sb.cat)}`")
        st.write(f"- Numeric cols: `{len(m_sb.num)}`")
        st.write(f"- Pair interactions: `{len(m_sb.pairs)}`")
        st.write(f"- Projection dims: `{m_sb.Xp.shape[1]}`")
        st.write(f"- Labeled rows: `{len(st.session_state['al_idx']) if st.session_state.get('al_idx') is not None else 0}`")
    else:
        st.info("Load a sample or upload a CSV in **Tab 1**, then click **Run A-MUNTIE Engine**.")
    st.markdown("---")
    st.caption("All CSV uploads/downloads stay strictly in memory (zero temp files written).")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Upload & Auto-Group (0% Labels)",
    "2. Smart 5% Labeling Queue",
    "3. Live Row Scoring & Report Card",
    "4. Drift Watchdog & 10-Seed Proof",
])

# ================= TAB 1: UPLOAD & AUTO-GROUP =================
with tab1:
    c_src, c_cfg = st.columns([1.25, 1])
    with c_src:
        st.subheader("Data Source")
        mode = st.radio(
            "Choose input",
            ["Built-in Demo Dataset", "Upload Raw CSV"],
            horizontal=True,
            label_visibility="collapsed",
        )
        df_input, default_target = None, None
        if mode == "Built-in Demo Dataset":
            sample_name = st.selectbox(
                "Sample dataset",
                [
                    "Synthetic Mixed Orders (900 rows)",
                    "German Credit (credit-g, 1,000 rows)",
                    "NSL-KDD Sample (4-class, 1,200 train + 400 test)",
                ],
            )
            df_input, default_target = load_sample(sample_name)
            if df_input is None:
                st.error(f"Could not locate local dataset for **{sample_name}** inside `data/`.")
        else:
            up = st.file_uploader("Upload any mixed-type CSV", type=["csv"])
            if up is not None:
                df_input = pd.read_csv(io.BytesIO(up.getvalue()))
                default_target = None

    with c_cfg:
        st.subheader("Clustering Settings")
        opts = ["(None — truly unlabeled)"] + (list(df_input.columns) if df_input is not None else [])
        def_idx = opts.index(default_target) if (default_target in opts) else 0
        target_sel = st.selectbox("Exclude target/label column (held aside only for scoring)", opts, index=def_idx)
        target_col = None if target_sel == "(None — truly unlabeled)" else target_sel
        c_k1, c_k2 = st.columns(2)
        k_mode = c_k1.radio("Cluster count (k)", ["Manual k", "Auto-k (experimental)"], horizontal=False)
        k_manual = c_k2.slider("Manual k", 2, 8, 4 if (target_col in ("target_class", "attack_family")) else (2 if target_col == "class" else 4))
        max_card = st.slider("Rare-category cap (max_card per column)", 5, 40, 15)

    if df_input is not None:
        with st.expander(f"Preview raw input ({len(df_input):,} rows × {df_input.shape[1]} columns)", expanded=False):
            st.dataframe(df_input.head(8), width="stretch")

        if st.button("Run A-MUNTIE Engine", type="primary"):
            with st.spinner("Encoding mixed features, learning coupling weights, and consensus clustering..."):
                run_engine(df_input, target_col, k_mode, k_manual, max_card)

    if st.session_state.get("model") is not None:
        m = st.session_state["model"]
        X_tr = st.session_state["X_tr"]
        labels_0 = st.session_state["labels_0"]
        st.markdown("#### Auto-Grouping Results (0% Labels)")
        k1, k2, k3, k4 = st.columns(4)
        kpi(k1, "Training Rows", f"{len(X_tr):,}", f"{len(st.session_state['X_te']):,} held out for scoring/drift")
        kpi(k2, "Auto-Detected Columns", f"{len(m.cat)} Cat / {len(m.num)} Num", f"+{len(m.pairs)} top NMI pair interactions")
        kpi(k3, "Discovered Groups (k)", f"{m.k_}", f"0-label F1: {st.session_state['zero_f1']:.1f}%" if st.session_state["zero_f1"] is not None else "Unlabeled mode")
        kpi(k4, "Fit + Cluster Time", f"{st.session_state['fit_time_s']:.2f} s", f"Embed {m.X.shape[1]} → {m.Xp.shape[1]} dims")

        col_tbl, col_bar = st.columns([1.45, 1])
        with col_tbl:
            st.markdown("**Segment Profile Summary**")
            prof = build_profile_table(X_tr, labels_0, m)
            st.dataframe(prof, width="stretch", hide_index=True)
        with col_bar:
            st.markdown("**Segment Sizes**")
            vc = pd.Series(labels_0).value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(4.8, 2.9))
            ax.bar([f"Group {int(i)}" for i in vc.index], vc.values, color="#0d9488")
            ax.set_ylabel("Rows")
            ax.grid(axis="y", alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        grouped_df = X_tr.copy()
        grouped_df["amuntie_group"] = [f"Group_{int(c)}" for c in labels_0]
        csv_bytes = grouped_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Grouped CSV",
            data=csv_bytes,
            file_name="amuntie_grouped_segments.csv",
            mime="text/csv",
        )

# ================= TAB 2: ACTIVE LEARNING QUEUE =================
with tab2:
    if st.session_state.get("model") is None:
        st.info("Run the A-MUNTIE Engine in **Tab 1** first to unlock the active labeling queue.")
    else:
        m = st.session_state["model"]
        X_tr = st.session_state["X_tr"]
        X_te = st.session_state["X_te"]
        y_tr = st.session_state["y_tr"]
        y_te = st.session_state["y_te"]
        cnames = st.session_state["class_names"]

        st.subheader("Representative Active Labeling Queue")
        st.write(
            "Instead of asking you to label hundreds of random rows, A-MUNTIE selects the single most "
            "typical row from each sub-cluster so every region of your table is covered."
        )
        default_budget = max(8, min(40, int(round(0.05 * len(X_tr)))))
        budget = st.slider("Labeling budget (rows to review)", min_value=max(4, m.k_), max_value=min(80, len(X_tr) // 4), value=default_budget)
        q_idx = m.query(budget)
        st.session_state["current_q_idx"] = q_idx

        q_view = X_tr.iloc[q_idx].copy()
        q_view.insert(0, "row_idx", q_idx)
        q_view.insert(1, "auto_group", [f"Group {int(m.labels[i])}" for i in q_idx])
        if cnames is not None and y_tr is not None:
            q_view.insert(2, "demo_truth_hidden_from_model", [cnames[i] for i in y_tr[q_idx]])
        st.dataframe(q_view.head(20), width="stretch", hide_index=True)

        c_b1, c_b2 = st.columns(2)
        if y_tr is not None and cnames is not None:
            if c_b1.button("Simulate Analyst Labels (use held-aside demo truth)", type="primary"):
                with st.spinner("Refining coupling weights and propagating labels over sparse kNN graph..."):
                    y_q = y_tr[q_idx]
                    m.add_labels(q_idx, y_q)
                    pred_tr = m.propagate(q_idx, y_q)
                    unlab = np.setdiff1d(np.arange(len(X_tr)), q_idx)
                    tr_f1 = 100.0 * f1_score(y_tr[unlab], pred_tr[unlab], average="macro", zero_division=0)
                    te_f1 = 100.0 * f1_score(y_te, m.predict(X_te), average="macro", zero_division=0) if y_te is not None else None
                    st.session_state.update({
                        "al_idx": q_idx, "al_y": y_q, "al_done": True,
                        "al_metrics": {"unlab_f1": tr_f1, "test_f1": te_f1, "budget": len(q_idx)},
                    })

        with st.expander("Or label representative rows manually", expanded=(y_tr is None)):
            choices_lbl = cnames if cnames is not None else [f"Class_{i}" for i in range(m.k_)]
            manual_entries = {}
            max_manual = min(len(q_idx), 12)
            st.caption(f"Showing first {max_manual} representative rows for quick manual assignment (cluster defaults prefilled).")
            cols_grid = st.columns(3)
            for pos in range(max_manual):
                ri = int(q_idx[pos])
                def_c = int(m.labels[ri]) % len(choices_lbl)
                manual_entries[ri] = cols_grid[pos % 3].selectbox(
                    f"Row {ri} (Group {int(m.labels[ri])})", choices_lbl, index=def_c, key=f"man_lbl_{ri}"
                )
            if st.button("Apply Manual Labels & Propagate"):
                sel_idx = np.array(list(manual_entries.keys()), dtype=int)
                name_to_id = {n: i for i, n in enumerate(choices_lbl)}
                sel_y = np.array([name_to_id[manual_entries[i]] for i in sel_idx], dtype=int)
                if len(np.unique(sel_y)) < 2:
                    st.warning("Assign at least 2 distinct classes before propagating labels.")
                else:
                    m.add_labels(sel_idx, sel_y)
                    m.propagate(sel_idx, sel_y)
                    st.session_state.update({
                        "al_idx": sel_idx, "al_y": sel_y, "al_done": True,
                        "al_metrics": {"unlab_f1": None, "test_f1": None, "budget": len(sel_idx)},
                    })

        if st.session_state.get("al_done"):
            st.markdown("#### Propagation Complete")
            conf = m.prob.max(axis=1)
            pred_cls = m.classes[m.prob.argmax(axis=1)]
            mc1, mc2, mc3, mc4 = st.columns(4)
            kpi(mc1, "Human Labels Used", f"{st.session_state['al_metrics']['budget']}", f"{100*st.session_state['al_metrics']['budget']/len(X_tr):.1f}% of train rows")
            kpi(mc2, "Mean Confidence", f"{100*conf.mean():.1f}%", f"{100*(conf >= 0.7).mean():.1f}% rows ≥ 70% conf")
            zf1 = st.session_state.get("zero_f1")
            uf1 = st.session_state["al_metrics"]["unlab_f1"]
            tf1 = st.session_state["al_metrics"]["test_f1"]
            kpi(mc3, "0%-Label Train F1", f"{zf1:.1f}%" if zf1 is not None else "N/A", "Before human feedback")
            kpi(mc4, "Active-Labeled Test F1", f"{tf1:.1f}%" if tf1 is not None else (f"{uf1:.1f}% unlab" if uf1 is not None else "Applied"), "Held-out unseen rows" if tf1 is not None else "Propagated")

            dist_s = pd.Series(pred_cls).value_counts().sort_index()
            disp_labels = [cnames[int(i)] if (cnames is not None and int(i) < len(cnames)) else f"Class {int(i)}" for i in dist_s.index]
            fig, ax = plt.subplots(figsize=(6.2, 2.7))
            ax.bar(disp_labels, dist_s.values, color="#1d6f7a")
            ax.set_ylabel("Assigned Training Rows")
            ax.set_title("Updated Segment Distribution After Label Propagation")
            ax.grid(axis="y", alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

# ================= TAB 3: LIVE ROW SCORING & REPORT CARD =================
with tab3:
    if st.session_state.get("model") is None:
        st.info("Run the A-MUNTIE Engine in **Tab 1** first.")
    else:
        m = st.session_state["model"]
        X_te = st.session_state["X_te"]
        cnames = st.session_state["class_names"]
        st.subheader("Live Row Scoring & Manager's Report Card")
        st.write(
            "Inspect any unseen row — or leave a cell blank (`<MISSING>`) or type a brand-new unseen word (`<OOV>`) "
            "— to see A-MUNTIE's live prediction, latency, top 3 clues, and data-quality flags."
        )

        row_pos = st.number_input("Pick unseen test row index", min_value=0, max_value=max(0, len(X_te) - 1), value=0, step=1)
        base_row = X_te.iloc[[int(row_pos)]].copy().reset_index(drop=True)

        edited = {}
        with st.expander("Edit row fields interactively (test <MISSING> or <OOV>)", expanded=True):
            cols_list = list(base_row.columns)
            grid = st.columns(3)
            for idx_c, col in enumerate(cols_list):
                raw_v = base_row.at[0, col]
                s_val = "" if pd.isna(raw_v) else str(raw_v)
                new_s = grid[idx_c % 3].text_input(col, value=s_val, key=f"row_edit_{row_pos}_{col}")
                if new_s.strip() == "":
                    edited[col] = np.nan if col in m.num else None
                elif col in m.num:
                    try:
                        edited[col] = float(new_s)
                    except ValueError:
                        edited[col] = np.nan
                else:
                    edited[col] = new_s.strip()
        row_df = pd.DataFrame([edited])

        if st.button("Score & Explain This Row", type="primary"):
            t0 = time.perf_counter()
            pred_name = "Unlabeled (run Tab 2)"
            if st.session_state.get("al_done"):
                p_id = int(m.predict(row_df)[0])
                pred_name = cnames[p_id] if (cnames is not None and p_id < len(cnames)) else f"Class {p_id}"
            exp = m.explain(row_df, top=3)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            st.session_state["last_explain"] = {"pred": pred_name, "exp": exp, "lat_ms": lat_ms}

        if st.session_state.get("last_explain") is not None:
            le = st.session_state["last_explain"]
            exp = le["exp"]
            r1, r2, r3 = st.columns(3)
            kpi(r1, "Predicted Segment", str(le["pred"]), "Out-of-sample kNN vote")
            kpi(r2, "Live Latency", f"{le['lat_ms']:.1f} ms", "Single-row predict + explain")
            kpi(r3, "Data Quality Flags", f"{len(exp['flags'])}", "Missing / unseen / rare checks")

            if exp["flags"]:
                badges = "".join(f'<span class="badge-warn">⚠ {f}</span>' for f in exp["flags"])
                st.markdown(f"**Warnings:** {badges}", unsafe_allow_html=True)
            else:
                st.markdown('<span class="badge-ok">✓ Clean row — all values recognized from training distribution</span>', unsafe_allow_html=True)

            top_items = exp["top"]
            names = [t[0] for t in top_items][::-1]
            pcts = [float(t[1]) for t in top_items][::-1]
            fig, ax = plt.subplots(figsize=(7.5, 2.7))
            bars = ax.barh(names, pcts, color=["#64748b", "#0d9488", "#0f2942"][-len(names):])
            ax.set_xlabel("Share of Deviation Energy (%)")
            ax.set_title("Top 3 Contributing Clues (Deduplicated Source Columns)")
            ax.set_xlim(0, max(100, max(pcts, default=0) * 1.25))
            for b, v in zip(bars, pcts):
                ax.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

# ================= TAB 4: DRIFT WATCHDOG & PROOF =================
with tab4:
    st.subheader("Live Drift Watchdog")
    if st.session_state.get("model") is None:
        st.info("Run the A-MUNTIE Engine in **Tab 1** to test live drift detection on your dataset.")
    else:
        m = st.session_state["model"]
        X_te = st.session_state["X_te"]
        d_choice = st.radio(
            "Select incoming batch to inspect",
            ["Clean holdout batch", "Simulate Missing / OOV spike", "Simulate Distribution Shift", "Upload new CSV batch"],
            horizontal=True,
        )
        batch_df = None
        if d_choice == "Clean holdout batch":
            batch_df = X_te.copy()
        elif d_choice == "Simulate Missing / OOV spike":
            batch_df = X_te.copy()
            n_sp = max(1, int(0.35 * len(batch_df)))
            if m.cat:
                batch_df.loc[:n_sp // 2, m.cat[0]] = None
                batch_df.loc[:n_sp, m.cat[-1]] = "brand_new_unseen_token"
            if m.num:
                batch_df.loc[:n_sp // 3, m.num[0]] = np.nan
        elif d_choice == "Simulate Distribution Shift":
            batch_df = X_te.copy()
            if m.cat:
                mode_v = str(m.train[m.cat[0]].dropna().mode().iloc[0]) if m.train[m.cat[0]].notna().any() else "A1"
                alt_vals = [v for v in m.train[m.cat[0]].dropna().unique() if str(v) != mode_v]
                batch_df[m.cat[0]] = str(alt_vals[0]) if alt_vals else mode_v
            if m.num:
                col0 = m.num[0]
                s_num = pd.to_numeric(batch_df[col0], errors="coerce")
                batch_df[col0] = s_num * 6.0 + max(10.0, abs(float(s_num.median())) * 5.0 + 100.0)
        else:
            up_d = st.file_uploader("Upload new batch CSV", type=["csv"], key="drift_csv")
            if up_d is not None:
                batch_df = pd.read_csv(io.BytesIO(up_d.getvalue()))

        if batch_df is not None and st.button("Run Drift Check", type="primary"):
            with st.spinner("Bootstrapping training-only thresholds and comparing batch..."):
                st.session_state["drift_res"] = m.drift(batch_df, return_details=True)

        if st.session_state.get("drift_res") is not None:
            dr = st.session_state["drift_res"]
            dt = dr["drift_type"]
            if dt == "none":
                st.markdown('<div class="status-ok"><b>● HEALTHY — No Retrain Needed</b><br/>Batch matches training distribution within calibrated 99th-percentile bootstrap thresholds.</div>', unsafe_allow_html=True)
            elif dt == "missing_or_oov_spike":
                st.markdown('<div class="status-warn"><b>▲ MISSING / OOV SPIKE — Check Data Pipeline (No Retrain Yet)</b><br/>Unseen or missing token spike exceeded training threshold while in-vocab distribution stayed stable.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="status-alert"><b>■ DISTRIBUTION SHIFT — Retrain Recommended</b><br/>In-vocab Jensen-Shannon divergence exceeded calibrated training threshold.</div>', unsafe_allow_html=True)

            d1, d2, d3, d4 = st.columns(4)
            kpi(d1, "JS Divergence", f"{dr['js']:.4f}", f"Threshold: {dr['js_threshold']:.4f}")
            kpi(d2, "Unseen Delta", f"{dr['unseen_delta']:+.4f}", f"Threshold: {dr['unseen_delta_threshold']:.4f}")
            kpi(d3, "Missing / Rare Rate", f"{100*dr['missing_rate']:.1f}% / {100*dr['rare_rate']:.1f}%", "Separated from true OOV")
            kpi(d4, "True OOV Rate", f"{100*dr['oov_rate']:.1f}%", "Never seen in training")

    st.markdown("---")
    st.subheader("Verified 10-Seed Benchmarks Gallery")
    st.caption("Loaded directly from verified `results/` CSVs and `figures/` PNGs (no live recomputation).")

    csv_tabs = st.tabs(["Synthetic (10 seeds)", "NSL-KDD 4-Class", "German Credit (credit-g)", "Scalability & OS RSS", "Cardinality Capping"])
    csv_specs = [
        ("metrics_synth_10seed.csv", True),
        ("results_nsl_10seed.csv", True),
        ("results_business_10seed.csv", True),
        ("scalability.csv", False),
        ("cardinality_audit.csv", False),
    ]
    for c_tab, (fname, agg) in zip(csv_tabs, csv_specs):
        p = RESULTS_DIR / fname
        with c_tab:
            if p.exists():
                df_r = pd.read_csv(p, index_col=0 if agg else None)
                st.dataframe(df_r.agg(["mean", "std"]).T.round(2) if agg else df_r, width="stretch")
            else:
                st.warning(f"Missing `{fname}` in `results/`.")

    g1, g2 = st.columns(2)
    for col_box, img_name, caption in [
        (g1, "real_benchmarks.png", "Real NSL-KDD (4-Class Attack Families) & German Credit (credit-g)"),
        (g2, "scalability_runtime_ram.png", "CPU Runtime & True OS Peak RSS (n = 1,000 → 20,000)"),
    ]:
        p = FIGURES_DIR / img_name
        if p.exists():
            col_box.image(str(p), caption=caption, width="stretch")

    g3, g4 = st.columns(2)
    for col_box, img_name, caption in [
        (g3, "drift_calibration.png", "Real NSL-KDD Drift & Subtle Shift Sensitivity (10 Seeds)"),
        (g4, "cardinality_speed.png", "Cardinality Capping: Fit Time vs. 0-Label Macro-F1"),
    ]:
        p = FIGURES_DIR / img_name
        if p.exists():
            col_box.image(str(p), caption=caption, width="stretch")
