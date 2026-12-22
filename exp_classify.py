import json, os, time, pickle, numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef, roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from core import load, static_view, behav_view, net_view, MCDropoutMLP

DATA = os.environ.get("SRDMAF_DATA", "data/Final_Dataset_without_duplicate.csv")
N_GBM = int(os.environ.get("SRDMAF_N_GBM", 5))      # members of the GBM ensemble (reviewer point 4)
df, info = load(DATA)
Xs, Xb, Xn = static_view(df), behav_view(df), net_view(df)
views = {"static": Xs.values, "behaviour": Xb.values, "network": Xn.values}
views["fused"] = np.hstack([views["static"], views["behaviour"], views["network"]])
fams = sorted(df.Family.unique(), key=lambda f: (f != "Benign", f))  # Benign = class 0
fidx = {f: i for i, f in enumerate(fams)}
y = df.Family.map(fidx).values
C = len(fams)
md5 = df.md5.values
ransom_fams = sorted(df[df.Category == "Ransomware"].Family.unique())
info.update({"n_static": Xs.shape[1], "n_behaviour": Xb.shape[1], "n_network": Xn.shape[1], "n_classes": C,
             "families": fams, "ransomware_families": ransom_fams})
print(json.dumps({k: v for k, v in info.items() if k not in ("families",)}, indent=1))
macro = lambda a, b: f1_score(a, b, average="macro")

# ---------- Reviewer point 3: class counts at the unique-binary level (after conflict removal) ----------
rows_per_md5 = df.groupby("md5").size()
cnt = []
for level in ("Class", "Category", "Family"):
    g = df.groupby(level).agg(rows=("md5", "size"), unique_binaries=("md5", "nunique"))
    g["rows_per_binary_mean"] = g.rows / g.unique_binaries
    g["rows_per_binary_max"] = df.groupby(level).md5.apply(lambda s: s.value_counts().max())
    g = g.reset_index().rename(columns={level: "value"}); g.insert(0, "level", level); cnt.append(g)
cnt = pd.concat(cnt); cnt.to_csv("results_dataset_counts.csv", index=False)
print(cnt.to_string(index=False))
print("binaries with >1 row:", int((rows_per_md5 > 1).sum()), "of", len(rows_per_md5),
      "| max rows for one binary:", int(rows_per_md5.max()))


def split(kind, seed):
    idx = np.arange(len(df))
    if kind == "group":
        g = md5
        tr, rest = next(GroupShuffleSplit(1, test_size=0.30, random_state=seed).split(idx, y, g))
        va, te = next(GroupShuffleSplit(1, test_size=0.50, random_state=seed).split(rest, y[rest], g[rest]))
        return tr, rest[va], rest[te]
    tr, rest = next(StratifiedShuffleSplit(1, test_size=0.30, random_state=seed).split(idx, y))
    va, te = next(StratifiedShuffleSplit(1, test_size=0.50, random_state=seed).split(rest, y[rest]))
    return tr, rest[va], rest[te]


def metrics(yt, P):
    pred = P.argmax(1)
    bt, pm = (yt != 0).astype(int), 1 - P[:, 0]
    bp = (pm > 0.5).astype(int)
    rt = np.isin(yt, [fidx[f] for f in ransom_fams])
    return {"bin_acc": accuracy_score(bt, bp), "bin_prec": precision_score(bt, bp), "bin_rec": recall_score(bt, bp),
            "bin_f1": f1_score(bt, bp), "bin_mcc": matthews_corrcoef(bt, bp), "bin_auc": roc_auc_score(bt, pm),
            "fam_acc": accuracy_score(yt, pred), "fam_macroF1": macro(yt, pred),
            "ransom_fam_macroF1": f1_score(yt[rt], pred[rt], labels=[fidx[f] for f in ransom_fams], average="macro")}


def metrics_unique(yt, P, h):
    """Reviewer point 3: test metrics with every binary counted once (mean probability over its rows)."""
    d = pd.DataFrame(P); d["h"] = h; d["y"] = yt
    g = d.groupby("h")
    Pu = g[list(range(P.shape[1]))].mean().values
    yu = g["y"].first().values
    return {f"u_{k}": v for k, v in metrics(yu, Pu).items()} | {"n_test_rows": len(yt), "n_test_binaries": len(yu)}


def binary_weights(idx):
    """Weight 1/(rows of the binary in this partition): every training binary gets the same total weight."""
    c = pd.Series(md5[idx]).map(pd.Series(md5[idx]).value_counts()).values
    return 1.0 / c


def report(r):
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


results, val_results, store = [], [], {}
for kind in ["group", "leaky"]:
    for seed in range(5):
        tr, va, te = split(kind, seed)
        assert kind == "leaky" or not set(md5[tr]) & set(md5[te])
        uq = (lambda P: metrics_unique(y[te], P, md5[te])) if kind == "group" else (lambda P: {})
        out = {}
        for name, X in views.items():
            sc = StandardScaler().fit(X[tr])
            Xtr, Xva, Xte = sc.transform(X[tr]), sc.transform(X[va]), sc.transform(X[te])
            m = MCDropoutMLP(X.shape[1], C, seed=seed)
            t0 = time.time()
            m.fit(Xtr, y[tr], Xva, y[va], C, metric=macro)
            Pva, P = m.predict_proba(Xva), m.predict_proba(Xte)
            r = {"split": kind, "seed": seed, "model": f"MLP-{name}", **metrics(y[te], P), **uq(P), "train_s": time.time() - t0}
            results.append(r); report(r)
            # Validation-set metrics (model-selection partition, distinct from the test numbers above):
            # this is what decides, e.g., that A3 (network) is excluded from P3 for its low validation macro-F1.
            val_results.append({"split": kind, "seed": seed, "model": f"MLP-{name}", **metrics(y[va], Pva)})
            if kind == "group":
                out[name] = {"model": m, "scaler": sc, "Pva": Pva, "Pte": P,
                             "MCva": m.mc_proba(Xva, 50) if name == "fused" else None,
                             "MCte": m.mc_proba(Xte, 50) if name == "fused" else None}
            if kind == "group" and name == "fused":
                # Reviewer point 3: same agent, but every training binary weighted equally (1/rows per binary)
                mw = MCDropoutMLP(X.shape[1], C, seed=seed)
                mw.fit(Xtr, y[tr], Xva, y[va], C, metric=macro, sample_weight=binary_weights(tr))
                r = {"split": kind, "seed": seed, "model": "MLP-fused-binaryweighted", **metrics(y[te], mw.predict_proba(Xte)),
                     **uq(mw.predict_proba(Xte))}
                results.append(r); report(r)
                val_results.append({"split": kind, "seed": seed, "model": "MLP-fused-binaryweighted",
                                     **metrics(y[va], mw.predict_proba(Xva))})
        XF = views["fused"]
        hgb = HistGradientBoostingClassifier(max_iter=300, random_state=seed, class_weight="balanced")
        hgb.fit(XF[tr], y[tr])
        P = hgb.predict_proba(XF[te])
        r = {"split": kind, "seed": seed, "model": "HGB-fused", **metrics(y[te], P), **uq(P)}
        results.append(r); report(r)
        val_results.append({"split": kind, "seed": seed, "model": "HGB-fused", **metrics(y[va], hgb.predict_proba(XF[va]))})
        if kind == "group":
            hw = HistGradientBoostingClassifier(max_iter=300, random_state=seed, class_weight="balanced")
            hw.fit(XF[tr], y[tr], sample_weight=binary_weights(tr))
            P = hw.predict_proba(XF[te])
            r = {"split": kind, "seed": seed, "model": "HGB-fused-binaryweighted", **metrics(y[te], P), **uq(P)}
            results.append(r); report(r)
            val_results.append({"split": kind, "seed": seed, "model": "HGB-fused-binaryweighted",
                                 **metrics(y[va], hw.predict_proba(XF[va]))})
            # Reviewer point 4: GBM ensemble (bootstrap over training BINARIES) -> mean and variance for SRVL's P2
            rng = np.random.default_rng(1000 + seed)
            ub = np.unique(md5[tr])
            MCva, MCte = [], []
            for k in range(N_GBM):
                pick = pd.Series(rng.choice(ub, len(ub), replace=True)).value_counts()
                wts = pd.Series(md5[tr]).map(pick).fillna(0).values * binary_weights(tr)
                keep = wts > 0
                g = HistGradientBoostingClassifier(max_iter=300, random_state=seed * 100 + k, class_weight="balanced")
                g.fit(XF[tr][keep], y[tr][keep], sample_weight=wts[keep])
                Pv, Pt = np.zeros((len(va), C)), np.zeros((len(te), C))
                Pv[:, g.classes_] = g.predict_proba(XF[va]); Pt[:, g.classes_] = g.predict_proba(XF[te])
                MCva.append(Pv); MCte.append(Pt)
            MCva, MCte = np.stack(MCva), np.stack(MCte)
            r = {"split": kind, "seed": seed, "model": f"HGB-ensemble{N_GBM}-fused", **metrics(y[te], MCte.mean(0)), **uq(MCte.mean(0))}
            results.append(r); report(r)
            val_results.append({"split": kind, "seed": seed, "model": f"HGB-ensemble{N_GBM}-fused",
                                 **metrics(y[va], MCva.mean(0))})
            out["gbm"] = {"MCva": MCva, "MCte": MCte}
            store[seed] = {"tr": tr, "va": va, "te": te, "agents": out}

pd.DataFrame(results).to_csv("results_classification.csv", index=False)
pd.DataFrame(val_results).to_csv("results_classification_validation.csv", index=False)
with open("store.pkl", "wb") as f:
    pickle.dump({"store": store, "y": y, "fams": fams, "ransom_fams": ransom_fams, "info": info,
                 "md5": md5, "category": df.Category.values}, f)
