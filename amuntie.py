"""Compact A-MUNTIE: mixed-data coupling learning with active labelling."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, jensenshannon
from scipy.special import softmax
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd

SPECIAL = ["<MISSING>", "<RARE>", "<OOV>"]

def clean(col):
    s = col.astype("string").str.strip()
    return s.mask(s.isin(["", "nan", "None"])).fillna("<MISSING>").to_numpy(dtype=object)

def kernels(M):
    """Five kernels between the rows (values) of a coupling matrix M."""
    dot = M @ M.T
    d2 = cdist(M, M, "sqeuclidean")
    med = np.median(d2[d2 > 1e-12]) if (d2 > 1e-12).any() else 1.0
    return ([dot, (dot / (np.abs(dot).max() + 1e-12) + 1) ** 2]
            + [np.exp(-d2 / (2 * w * med)) for w in (0.5, 1.0, 2.5)])

class AMUNTIE:
    def __init__(self, k=None, max_card=15, n_bins=5, n_pairs=3, tau=0.15, seed=42):
        self.k, self.max_card, self.n_bins = k, max_card, n_bins
        self.n_pairs, self.tau, self.seed = n_pairs, tau, seed

    # ---------- 1. encoding ----------
    def _tokens(self, df):
        """Every column (numeric ones binned) as an array of strings."""
        out = {c: clean(df[c]) for c in self.cat}
        for c in self.num:
            x = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
            b = np.searchsorted(self.edges[c], x, side="right")
            out[c] = np.where(np.isfinite(x), np.char.add("bin", b.astype(str)), "<MISSING>").astype(object)
        for a, b in self.pairs:                        # higher-order columns
            out[f"{a}&{b}"] = out[a] + "|" + out[b]
        return out

    def _codes(self, tokens, train=False):
        codes = {}
        for c, t in tokens.items():
            vocab = self.vocab[c]
            unseen = vocab["<RARE>" if train else "<OOV>"]
            codes[c] = np.array([vocab.get(v, unseen) for v in t])
        return codes

    def _numeric(self, df):
        x = df[self.num].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        x = np.where(np.isfinite(x), x, self.median)
        return np.clip((x - self.median) / self.iqr, -10, 10)

    def _add_vocab(self, name, t):
        counts = pd.Series(t).value_counts()
        keep = [v for v, n in counts.items() if v not in SPECIAL and n >= 0.01 * len(t)]
        self.vocab[name] = {v: i for i, v in enumerate(keep[: self.max_card] + SPECIAL)}

    # ---------- 2. couplings and kernels ----------
    def _build(self, df):
        self.cat = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])
                    or pd.api.types.is_bool_dtype(df[c])]
        self.num = [c for c in df.columns if c not in self.cat]
        raw = df[self.num].apply(pd.to_numeric, errors="coerce")
        self.median = raw.median().fillna(0).to_numpy(float)
        iqr = (raw.quantile(0.75) - raw.quantile(0.25)).to_numpy(float)
        self.iqr = np.where(iqr > 1e-9, iqr, 1.0)
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = {c: np.unique(raw[c].dropna().quantile(qs)) for c in self.num}
        self.pairs, self.vocab = [], {}
        tok = self._tokens(df)
        for c, t in tok.items():
            self._add_vocab(c, t)
        base = list(tok)
        code = self._codes(tok, train=True)
        scored = sorted(((normalized_mutual_info_score(code[a], code[b]), a, b)
                         for i, a in enumerate(base) for b in base[i + 1:]), reverse=True)
        self.pairs = [(a, b) for _, a, b in scored[: self.n_pairs]]
        tok = self._tokens(df)
        for a, b in self.pairs:
            self._add_vocab(f"{a}&{b}", tok[f"{a}&{b}"])
        code = self._codes(tok, train=True)
        onehot = {c: np.eye(len(self.vocab[c]))[code[c]] for c in tok}

        self.blocks = []                               # (source, kernel table, label names)
        for c in tok:
            nv = len(self.vocab[c])
            freq = ((onehot[c].sum(0) + 1) / (len(df) + nv))[:, None]        # intra
            parts = set(c.split("&"))
            inter = np.hstack([(onehot[c].T @ onehot[p] + 1) / (onehot[p].sum(0) + nv)
                               for p in tok if not parts & set(p.split("&"))] or [freq])
            names = [f"{c}={v}" for v in self.vocab[c]]
            for M in (freq, inter):
                self.blocks += [(c, K, names) for K in kernels(M)]
        if self.num:
            x = self._numeric(df)
            m = min(32, len(np.unique(x, axis=0)))
            land = self._km(len(x), m, n_init=3).fit(x).cluster_centers_
            d2 = cdist(x, land, "sqeuclidean")
            self.land, self.med_num = land, np.median(d2[d2 > 1e-12]) + 1e-12
            self.blocks.append(("#raw", None, self.num))
            self.blocks += [("#rbf", w, [f"numeric_region_{i}" for i in range(m)])
                            for w in (0.5, 1.0, 2.5)]
        return code

    def _raw_blocks(self, df, code):
        x = self._numeric(df) if self.num else None
        for src, K, _ in self.blocks:
            if src == "#raw":
                yield x
            elif src == "#rbf":
                yield np.exp(-cdist(x, self.land, "sqeuclidean") / (2 * K * self.med_num))
            else:
                yield K[code[src]]

    # ---------- 3. heterogeneity (weight) learning ----------
    def _learn_weights(self, idx=None, y=None, n_iter=20):
        F, k = self.F, self.k_
        penalty = [0.0] * len(F)
        if idx is not None:
            i, j = np.triu_indices(len(idx), 1)
            same = np.asarray(y)[i] == np.asarray(y)[j]
            idx = np.asarray(idx)
            if same.any() and (~same).any():
                for p, f in enumerate(F):
                    d = (f[idx[i]] - f[idx[j]]) ** 2
                    ml, cl = d[same].mean(0), d[~same].mean(0)
                    penalty[p] = 0.6 * (ml - cl) / (ml + cl + 1e-12)
        size = np.array([(self.group == g).sum() for g in self.group])
        w = [np.full(f.shape[1], 1 / (len(np.unique(self.group)) * s * f.shape[1]))
             for f, s in zip(F, size)]
        cols = [f.shape[1] for f in F]
        X = np.empty((self.n, sum(cols)), dtype=np.float32)
        def _fill():
            at = 0
            for f, a, nc in zip(F, w, cols):
                np.multiply(f, np.sqrt(a).astype(np.float32), out=X[:, at:at + nc])
                at += nc
        prev = None
        for _ in range(n_iter):
            _fill()
            H = randomized_svd(X, k, n_iter=2, random_state=self.seed)[0]
            alpha, E = [], []
            for f, pen in zip(F, penalty):
                loss = 1 - ((H.T @ f) ** 2).sum(0) + pen
                a = softmax(-loss / self.tau)
                alpha.append(a)
                E.append(a @ loss + self.tau * np.sum(a * np.log(a * len(a) + 1e-15)))
            E, beta = np.array(E), np.zeros(len(F))
            for g in np.unique(self.group):
                m = self.group == g
                beta[m] = softmax(-E[m] / self.tau) / len(np.unique(self.group))
            w = [b * a for b, a in zip(beta, alpha)]
            if prev is not None and np.max(np.abs(E - prev)) < 1e-4:
                break
            prev = E
        _fill()
        self.w, self.X = w, X
        self._proj()

    def fit(self, df):
        code = self._build(df)
        raw = list(self._raw_blocks(df, code))
        self.stats = [(r.mean(0), r.std(0)) for r in raw]
        self.F = [self._scale(r, s, len(df)).astype(np.float32) for r, s in zip(raw, self.stats)]
        self.n = len(df)
        self.group = np.array(["#num" if b[0].startswith("#") else b[0] for b in self.blocks])
        size = np.array([(self.group == g).sum() for g in self.group])
        self.k_ = self.k or self._pick_k(np.hstack([f / np.sqrt(s) for f, s in zip(self.F, size)]))
        self._learn_weights()
        self.train = df.reset_index(drop=True)
        return self

    def _scale(self, r, stats, n):
        mean, std = stats
        return np.where(std > 1e-8, (r - mean) / (std * np.sqrt(n) + 1e-12), 0.0)

    def transform(self, df):
        code = self._codes(self._tokens(df))
        return np.hstack([self._scale(r, s, self.n).astype(np.float32) * np.sqrt(a).astype(np.float32)
                          for r, s, a in zip(self._raw_blocks(df, code), self.stats, self.w)])

    def _km(self, n, k, n_init=3, seed=None):
        rs = self.seed if seed is None else seed
        return (MiniBatchKMeans(k, n_init=n_init, batch_size=1024, random_state=rs)
                if n > 3000 else KMeans(k, n_init=n_init, random_state=rs))

    def _proj(self, X=None):
        if X is None:
            if self.X.shape[1] > 48:
                U, S, Vt = randomized_svd(self.X, 32, random_state=self.seed)
                self._vt, self.Xp = Vt.astype(np.float32), (U * S).astype(np.float32)
            else:
                self._vt, self.Xp = None, self.X
            return self.Xp
        return X @ self._vt.T if self._vt is not None else X

    def add_labels(self, idx, y):
        self._learn_weights(idx, y)

    def _pick_k(self, X):
        """Largest k whose clusters stay the same when k-means sees only 80% of rows.
        A suggestion only: pass k yourself when you know the number of classes."""
        rng, stab = np.random.default_rng(self.seed), {}
        for k in range(2, 9):
            full = self._km(len(X), k, n_init=5).fit_predict(X)
            agree = []
            for t in range(5):
                part = rng.choice(len(X), int(0.8 * len(X)), replace=False)
                again = self._km(len(part), k, n_init=3, seed=t).fit(X[part]).predict(X)
                agree.append(adjusted_rand_score(full, again))
            stab[k] = np.mean(agree)
        return max(k for k in stab if stab[k] >= max(stab.values()) - 0.01)

    # ---------- 4. consensus clustering ----------
    def cluster(self):
        X, k, rng = self.Xp, self.k_, np.random.default_rng(self.seed)
        sub = rng.choice(X.shape[1], max(2, int(0.7 * X.shape[1])), replace=False)
        small = self._km(len(X), min(300, len(X) // 2), n_init=1).fit(X)
        cents = small.cluster_centers_
        views = [self._km(len(X), k, n_init=10).fit_predict(X),
                 self._km(len(X), k, n_init=3, seed=self.seed + 1).fit_predict(X),
                 self._km(len(X), k, n_init=3, seed=self.seed + 2).fit_predict(X[:, sub]),
                 AgglomerativeClustering(k).fit_predict(cents)[small.labels_]]
        votes = np.zeros((len(X), k))
        for v in views:
            table = np.zeros((k, k))
            np.add.at(table, (v, views[0]), 1)
            r, c = linear_sum_assignment(-table)
            remap = np.empty(k, int)
            remap[r] = c
            votes[np.arange(len(X)), remap[v]] += 1
        p = votes / len(views)
        d = np.sort(cdist(X, np.array([X[views[0] == c].mean(0) for c in range(k)])), axis=1)
        self.labels = p.argmax(1)
        self.uncertainty = (1 - (p ** 2).sum(1)) + 0.5 * d[:, 0] / (d[:, 1] + 1e-12)
        return self.labels

    # ---------- 5. active learning ----------
    def query(self, budget, taken=()):
        """One query per sub-cluster: the most typical row (covers every region)."""
        km = self._km(len(self.Xp), budget, n_init=3).fit(self.Xp)
        dist = km.transform(self.Xp)
        dist[list(taken)] = np.inf
        chosen = []
        for c in range(budget):
            d = np.where(km.labels_ == c, dist[:, c], np.inf)
            d[chosen] = np.inf
            if np.isfinite(d).any():
                chosen.append(int(d.argmin()))
        spare = [i for i in np.argsort(-self.uncertainty) if i not in chosen and i not in taken]
        return np.array(chosen + spare[: budget - len(chosen)], dtype=int)

    def active_learn(self, oracle, budget):
        """Two rounds. oracle(indices) returns the labels of those rows only."""
        self.cluster()
        idx = self.query(budget // 2)
        y = np.asarray(oracle(idx))
        self.add_labels(idx, y)
        self.cluster()
        more = self.query(budget - len(idx), idx)
        idx, y = np.r_[idx, more], np.r_[y, oracle(more)]
        self.add_labels(idx, y)
        self.propagate(idx, y)
        return idx

    # ---------- 6. label propagation and prediction ----------
    def propagate(self, idx, y, k=15, a=0.25):
        n = len(self.Xp)
        k = min(k, n - 1)
        dist, nb = NearestNeighbors(n_neighbors=k + 1).fit(self.Xp).kneighbors(self.Xp)
        s = np.median(dist[:, 1:]) + 1e-12
        W = sparse.csr_matrix((np.exp(-dist[:, 1:].ravel() ** 2 / (2 * s * s)),
                               (np.repeat(np.arange(n), k), nb[:, 1:].ravel())), (n, n))
        W = (W + W.T) / 2
        P = sparse.diags(1 / (np.asarray(W.sum(1)).ravel() + 1e-12)) @ W
        self.classes = np.unique(y)
        Y = np.zeros((n, len(self.classes)))
        Y[idx, np.searchsorted(self.classes, y)] = 1
        F = Y.copy()
        for _ in range(50):
            F = (1 - a) * (P @ F) + a * Y
            F[idx] = Y[idx]
        self.prob = F
        return self.classes[F.argmax(1)]

    def predict(self, df):
        k = min(15, len(self.Xp))
        dist, nb = NearestNeighbors(n_neighbors=k).fit(self.Xp).kneighbors(self._proj(self.transform(df)))
        s = np.median(dist) + 1e-12
        w = np.exp(-dist ** 2 / (2 * s * s)) + 1e-12
        return self.classes[np.einsum("ij,ijc->ic", w, self.prob[nb]).argmax(1)]

    # ---------- 7. drift and explanation ----------
    def _drift_stats(self, df, ref=None):
        tok = self._tokens(df)
        ref = self._tokens(self.train) if ref is None else ref
        js, un, miss, rare, oov = [], [], [], [], []
        for c in self.cat + self.num:
            v = self.vocab[c]
            new, old = (np.bincount([v.get(t, v["<OOV>"]) for t in s], minlength=len(v))
                        for s in (tok[c], ref[c]))
            js.append(jensenshannon(new[:-3] + 1, old[:-3] + 1, base=2))
            bad = lambda h, n: (h[v["<MISSING>"]] + h[v["<RARE>"]] + h[v["<OOV>"]]) / n
            un.append(bad(new, len(df)) - bad(old, len(self.train)))
            miss.append(new[v["<MISSING>"]] / len(df))
            seen = set(ref[c])
            oov.append(np.mean([t != "<MISSING>" and t not in seen for t in tok[c]]))
            rare.append(np.mean([t != "<MISSING>" and t in seen and t not in v for t in tok[c]]))
        return float(np.mean(js)), float(np.max(un)), float(np.max(miss)), float(np.max(rare)), float(np.max(oov))

    def drift(self, batch, n_boot=30, return_details=False):
        """Thresholds come from resampling the training data only."""
        rng, ref = np.random.default_rng(self.seed), self._tokens(self.train)
        size = min(len(batch), len(self.train))
        boot = np.array([self._drift_stats(self.train.iloc[rng.choice(len(self.train), size, False)], ref)[:2]
                         for _ in range(n_boot)])
        js_t, un_t = np.percentile(boot, 99, axis=0) + [0.03, 0.05]
        js, un, miss, rare, oov = self._drift_stats(batch, ref)
        lbl = "distribution_shift" if js > js_t else "missing_or_oov_spike" if un > un_t else "none"
        return (lbl if not return_details else {
            "drift_type": lbl, "js": js, "js_threshold": float(js_t),
            "unseen_delta": un, "unseen_delta_threshold": float(un_t),
            "missing_rate": miss, "rare_rate": rare, "oov_rate": oov})

    def explain(self, df_row, top=3):
        """Columns that pull this row furthest from the average training row."""
        x = self.transform(df_row)[0]
        score = (x - self.X.mean(0)) ** 2
        totals, at = {}, 0
        for g, a in zip(self.group, self.w):
            totals[g] = totals.get(g, 0) + score[at:at + len(a)].sum()
            at += len(a)
        whole = sum(totals.values()) + 1e-12
        row = df_row.iloc[0]
        name = lambda g: "numeric columns" if g == "#num" else " & ".join(
            f"{c}={'<missing>' if pd.isna(row[c]) else row[c]}" for c in g.split("&"))
        best = sorted(totals, key=totals.get, reverse=True)[:top]
        tok = self._tokens(df_row)
        flags = [f"{c}: {'missing' if tok[c][0] == '<MISSING>' else 'unseen or rare'}"
                 for c in self.cat + self.num
                 if tok[c][0] == "<MISSING>" or tok[c][0] not in self.vocab[c]]
        return {"top": [(name(g), round(float(100 * totals[g] / whole), 1)) for g in best],
                "flags": flags}
