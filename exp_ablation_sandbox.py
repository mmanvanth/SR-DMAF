"""Reviewer checklist item 1: retrain the fused detector (A4) after removing the four sandbox-verdict
features (processes_malicious, processes_suspicious, files_malicious, files_suspicious) from the
behavioural view, to check how much detection relies on the sandbox's own verdict rather than other
telemetry. Same hash-grouped split, seeds and training settings as exp_classify.py, so the numbers are
directly comparable to results_classification.csv (MLP-fused, HGB-fused, group split).

Needs no stored state; retrains from the raw dataset. Writes results_ablation_sandbox.csv.
"""
import os, json, time, numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef, roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from core import load, static_view, behav_view, net_view, MCDropoutMLP

DATA = os.environ.get("SRDMAF_DATA", "data/Final_Dataset_without_duplicate.csv")
SANDBOX_COLS = ["processes_malicious", "processes_suspicious", "files_malicious", "files_suspicious"]
macro = lambda a, b: f1_score(a, b, average="macro")


def report(r):
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


df, info = load(DATA)
Xs, Xb, Xn = static_view(df), behav_view(df), net_view(df)
Xb_drop = Xb.drop(columns=SANDBOX_COLS)
fused_full = np.hstack([Xs.values, Xb.values, Xn.values])
fused_nosbx = np.hstack([Xs.values, Xb_drop.values, Xn.values])
fams = sorted(df.Family.unique(), key=lambda f: (f != "Benign", f))
fidx = {f: i for i, f in enumerate(fams)}
y = df.Family.map(fidx).values
C = len(fams)
md5 = df.md5.values
ransom_fams = sorted(df[df.Category == "Ransomware"].Family.unique())
print(json.dumps({"dropped_features": SANDBOX_COLS, "n_features_full": fused_full.shape[1],
                   "n_features_no_sandbox": fused_nosbx.shape[1]}, indent=1))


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
    d = pd.DataFrame(P); d["h"] = h; d["y"] = yt
    g = d.groupby("h")
    Pu = g[list(range(P.shape[1]))].mean().values
    yu = g["y"].first().values
    return {f"u_{k}": v for k, v in metrics(yu, Pu).items()} | {"n_test_rows": len(yt), "n_test_binaries": len(yu)}


def split(seed):
    idx = np.arange(len(df))
    tr, rest = next(GroupShuffleSplit(1, test_size=0.30, random_state=seed).split(idx, y, md5))
    va, te = next(GroupShuffleSplit(1, test_size=0.50, random_state=seed).split(rest, y[rest], md5[rest]))
    return tr, rest[va], rest[te]


results = []
for variant, X in [("fused (all features)", fused_full), ("fused minus 4 sandbox-verdict features", fused_nosbx)]:
    for seed in range(5):
        tr, va, te = split(seed)
        assert not set(md5[tr]) & set(md5[te])
        sc = StandardScaler().fit(X[tr])
        Xtr, Xva, Xte = sc.transform(X[tr]), sc.transform(X[va]), sc.transform(X[te])
        m = MCDropoutMLP(X.shape[1], C, seed=seed)
        t0 = time.time()
        m.fit(Xtr, y[tr], Xva, y[va], C, metric=macro)
        P = m.predict_proba(Xte)
        r = {"variant": variant, "model": "MLP", "seed": seed, **metrics(y[te], P),
             **metrics_unique(y[te], P, md5[te]), "train_s": time.time() - t0}
        results.append(r); report(r)
        hgb = HistGradientBoostingClassifier(max_iter=300, random_state=seed, class_weight="balanced")
        hgb.fit(X[tr], y[tr])
        Ph = hgb.predict_proba(X[te])
        r = {"variant": variant, "model": "HGB", "seed": seed, **metrics(y[te], Ph),
             **metrics_unique(y[te], Ph, md5[te])}
        results.append(r); report(r)

R = pd.DataFrame(results)
R.to_csv("results_ablation_sandbox.csv", index=False)
print("\n=== Mean over 5 seeds (hash-grouped split) ===")
print(R.groupby(["variant", "model"])[["bin_acc", "fam_macroF1", "u_bin_acc", "u_fam_macroF1"]].mean().round(4).to_string())
