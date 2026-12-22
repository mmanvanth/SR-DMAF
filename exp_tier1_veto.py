"""Reviewer checklist item 6: compare SR-DMAF's cascade-risk veto (hard-isolate only if the target's
blast radius R is below tau_d) against a simpler baseline rule that instead blocks hard isolation of
any Tier-1 host outright (domain controllers and database servers), regardless of its blast radius.
Both baselines share the same evidence/uncertainty/consensus reliability tiering as SR-DMAF; they only
differ in what decides T4 vs G once a call reaches HIGH reliability. Evaluated on the same base network
family (20 instances) and the same per-seed alert assignment as results_policies.csv.

Needs store.pkl. Agents are not retrained. Writes results_tier1_veto.csv and
results_tier1_veto_disagreements.csv (empty if every tested alert agrees).
"""
import json, numpy as np, pandas as pd

src = open("exp_sensitivity.py").read()
exec(src[:src.index("BASE = dict(")])        # build(), topo_facts(), actions(), PREP, N_TOPO, TAU_D
BASE = dict(n_dc=4, n_db=8, n_gw=12, n_ws=36, replicas=1, w_lo=0.4, w_hi=0.95, db_dc=2, gw_db=2, ws_gw=(1, 2))
EG, ET1 = 0.95, 0.80
facts = topo_facts(BASE, 0.5)


def actions_tier1_rule(p, rel, tier):
    """Same tiering as SR-DMAF, but HIGH-reliability calls go to G instead of T4 whenever the target is Tier-1,
    rather than whenever its cascade-risk score R exceeds tau_d."""
    pred = p["mu"] > 0.5
    a = np.full(len(pred), "none", dtype=object)
    hi = pred & (rel == "HIGH")
    a[pred & (rel == "LOW")] = "defer"
    a[pred & (rel == "MEDIUM")] = "T1"
    a[hi & (tier != 1)] = "T4"
    a[hi & (tier == 1)] = "G"
    return a


rows, disagreements = [], []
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
        tier = np.array([facts[t]["tier"][h] for t, h in zip(ti, hi)])
        n, mal = facts[0]["n"], yt != 0

        a_sr = actions("SR-DMAF", p, rel, R, cal)
        a_t1 = actions_tier1_rule(p, rel, tier)
        same = a_sr == a_t1
        disagree = ~same
        if disagree.any():
            for idx in np.where(disagree)[0]:
                disagreements.append({"seed": seed, "scenario": scen, "alert_idx": int(idx),
                                       "network_instance": int(ti[idx]), "host_tier": int(tier[idx]),
                                       "R": float(R[idx]), "tau_d": TAU_D,
                                       "action_cascade_risk_veto": a_sr[idx], "action_tier1_rule": a_t1[idx]})

        for name, a in [("SR-DMAF (cascade-risk veto)", a_sr), ("B4 (Tier-1 rule)", a_t1)]:
            e = np.select([a == "T4", a == "G", a == "T1"], [1.0, EG, ET1], 0.0)
            act = np.isin(a, ["T4", "G", "T1"])
            cfr = np.where(a == "T4", casc, 0.0)
            rows.append({"seed": seed, "scenario": scen, "policy": name,
                         "containment_pct": 100 * e[mal].mean(), "benign_action_pct": 100 * act[~mal].mean(),
                         "CFR_pct": 100 * cfr.mean(), "n_alerts": len(a), "n_agree_with_other_rule": int(same.sum()),
                         "agreement_rate_pct": 100 * same.mean()})

DISAGREEMENT_COLS = ["seed", "scenario", "alert_idx", "network_instance", "host_tier", "R", "tau_d",
                     "action_cascade_risk_veto", "action_tier1_rule"]
R = pd.DataFrame(rows)
R.to_csv("results_tier1_veto.csv", index=False)
D = pd.DataFrame(disagreements, columns=DISAGREEMENT_COLS)
D.to_csv("results_tier1_veto_disagreements.csv", index=False)
print(json.dumps({"n_seeds": len(PREP), "n_scenarios": 2, "n_alerts_per_seed_scenario": int(rows[0]["n_alerts"]),
                   "total_alerts_compared": sum(r["n_alerts"] for r in rows) // 2,
                   "total_disagreements": len(disagreements)}, indent=1))
print("\n=== Cascade-risk veto vs. Tier-1 rule: mean over 5 seeds (%) ===")
print(R.groupby(["scenario", "policy"])[["containment_pct", "benign_action_pct", "CFR_pct", "agreement_rate_pct"]].mean().round(3).to_string())
if disagreements:
    print("\nAlerts where the two rules disagree:")
    print(D.to_string(index=False))
else:
    print("\nNo disagreements found on these networks/alerts: the two rules make identical decisions here.")
