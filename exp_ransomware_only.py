"""Reviewer checklist item 2: ransomware-only containment evaluation.

The main results (results_policies.csv) pool every test-set alert: actual ransomware, three other
malware categories (RAT, Stealer, Trojan) and benign files. This script restricts the malicious
population to actual ransomware families only, so that "containment" is reported specifically for
ransomware incidents, with benign files kept (for the benign-action rate and CFR, which need a
benign population). RAT/Stealer/Trojan test rows are dropped entirely -- they are not evaluated as
either the positive (ransomware) or the negative (benign) class here.

Containment's denominator is the number of ransomware alerts (not all malicious alerts). The
benign-action rate's denominator is the number of benign alerts kept. CFR's denominator is every
kept alert (ransomware + benign), matching the definition used in results_policies.csv /
results_reviewer_gbm_policies.csv.

Needs store.pkl (from exp_classify.py). Agents are not retrained. Writes results_ransomware_only.csv.
"""
import json, numpy as np, pandas as pd

src = open("exp_sensitivity.py").read()
exec(src[:src.index("BASE = dict(")])        # build(), topo_facts(), calibrate(), pillars(), reliability(), actions(), PREP, TAU_D, N_TOPO
BASE = dict(n_dc=4, n_db=8, n_gw=12, n_ws=36, replicas=1, w_lo=0.4, w_hi=0.95, db_dc=2, gw_db=2, ws_gw=(1, 2))
EG, ET1 = 0.95, 0.80
category = S["category"]
facts = topo_facts(BASE, 0.5)

rows = []
for seed, D in store.items():
    te = D["te"]
    cat_te = category[te]
    keep = (cat_te == "Ransomware") | (cat_te == "Benign")       # drop RAT/Stealer/Trojan test rows
    p, rel, cal, yt_full = PREP[seed]
    p_k = {k: v[keep] for k, v in p.items()}
    rel_k = rel[keep]
    yt = yt_full[keep]
    mal = yt != 0           # every malicious row left is ransomware, by construction of `keep`
    n_ransom, n_benign = int(mal.sum()), int((~mal).sum())
    rng = np.random.default_rng(100 + seed)
    ti = rng.integers(0, N_TOPO, len(yt_full))[keep]
    hi = rng.integers(0, facts[0]["n"], len(yt_full))[keep]
    R = np.array([facts[t]["R"][h] for t, h in zip(ti, hi)])
    casc = np.array([facts[t]["casc"][h] for t, h in zip(ti, hi)])
    for pol in ("B1", "B2", "B3", "SR-DMAF"):
        a = actions(pol, p_k, rel_k, R, cal)
        e = np.select([a == "T4", a == "G", a == "T1"], [1.0, EG, ET1], 0.0)
        act = np.isin(a, ["T4", "G", "T1"])
        cfr = np.where(a == "T4", casc, 0.0)
        rows.append({"seed": seed, "policy": pol, "n_ransomware_alerts": n_ransom, "n_benign_alerts": n_benign,
                     "containment_pct": 100 * e[mal].mean(), "deferred_ransomware_pct": 100 * (a[mal] == "defer").mean(),
                     "benign_action_pct": 100 * act[~mal].mean(), "CFR_pct": 100 * cfr.mean()})

R_ = pd.DataFrame(rows)
R_.to_csv("results_ransomware_only.csv", index=False)
print(json.dumps({"category_counts_full_dataset": pd.Series(category).value_counts().to_dict()}, indent=1))
print("\n=== Ransomware-only evaluation: mean over 5 seeds (%) ===")
m = R_.groupby("policy")[["containment_pct", "deferred_ransomware_pct", "benign_action_pct", "CFR_pct"]].mean()
print(m.round(3).to_string())
print("\nsample counts (first seed):", rows[0]["n_ransomware_alerts"], "ransomware alerts,", rows[0]["n_benign_alerts"], "benign alerts")
