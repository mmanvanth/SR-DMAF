"""Reviewer checklist item 4: hard-isolation (T4) is not always a clean kill. This sweeps the T4
success probability itself (previously fixed at 1.0) down to 0.90, i.e. one in ten hard-isolation
actions fails to stop the ransomware even though the host is cut off. Graduated (T1/T2/T3, "G") stays
at its calibrated value e_G = 0.95 and process-freeze-only (T1) at e_T1 = 0.80 (paper Sect. 5.2); only
T4's own efficacy changes. Same base network family (20 instances, theta = 0.5), same alert assignment
and the same 5 evaluation seeds as exp_sensitivity.py / results_policies.csv, so these numbers are
directly comparable to the eff_G sweep already in that file.

Needs store.pkl. Agents are not retrained. Writes results_isolation_success.csv.
"""
import json, numpy as np, pandas as pd

src = open("exp_sensitivity.py").read()
exec(src[:src.index("BASE = dict(")])        # build(), topo_facts(), actions(), PREP, N_TOPO, TAU_D
BASE = dict(n_dc=4, n_db=8, n_gw=12, n_ws=36, replicas=1, w_lo=0.4, w_hi=0.95, db_dc=2, gw_db=2, ws_gw=(1, 2))
EG, ET1 = 0.95, 0.80
facts = topo_facts(BASE, 0.5)

rows = []
for seed, (p, rel, cal, yt) in PREP.items():
    rng = np.random.default_rng(100 + seed)
    for scen in ("uniform", "tier1"):
        ti = rng.integers(0, N_TOPO, len(yt))
        if scen == "uniform":
            hi = rng.integers(0, facts[0]["n"], len(yt))
        else:
            hi = rng.choice(np.where(facts[0]["tier"] == 1)[0], len(yt))
        R = np.array([facts[t]["R"][h] for t, h in zip(ti, hi)])
        casc = np.array([facts[t]["casc"][h] for t, h in zip(ti, hi)])
        n = facts[0]["n"]
        for eT4 in (1.00, 0.90):
            for pol in ("B1", "B2", "B3", "SR-DMAF"):
                a = actions(pol, p, rel, R, cal)              # decisions do not depend on T4's success rate
                mal = yt != 0
                e = np.select([a == "T4", a == "G", a == "T1"], [eT4, EG, ET1], 0.0)
                act = np.isin(a, ["T4", "G", "T1"])
                hard = a == "T4"
                cfr = np.where(hard, casc, 0.0)              # a T4 that fails still severs the dependency edges
                rows.append({"seed": seed, "scenario": scen, "eT4": eT4, "policy": pol,
                             "containment_pct": 100 * e[mal].mean(), "deferred_pct": 100 * (a[mal] == "defer").mean(),
                             "benign_action_pct": 100 * act[~mal].mean(), "CFR_pct": 100 * cfr.mean()})

R = pd.DataFrame(rows)
R.to_csv("results_isolation_success.csv", index=False)
m = R.groupby(["scenario", "eT4", "policy"])[["containment_pct", "benign_action_pct", "CFR_pct"]].mean()
print(json.dumps({"assumptions": {"e_T4_sweep": [1.00, 0.90], "e_G": EG, "e_T1": ET1, "theta": 0.5,
                                   "tau_d": TAU_D, "n_networks": N_TOPO}}, indent=1))
print("\n=== Containment / benign-action / CFR by scenario, T4 success rate and policy (%, mean over 5 seeds) ===")
print(m.round(3).to_string())
