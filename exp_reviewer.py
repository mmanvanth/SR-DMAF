"""Additional experiments requested by Reviewer 2 (WCSC 2027, paper 576).

  Point 4  GBM-based containment baseline under the same SRVL action policy
  Point 5  delayed analyst decisions and attack progression while an alert is deferred
  Point 6  confidence intervals that resample binaries, evaluation seeds and network instances
  Point 7  the fixed threshold tau_d on independently generated networks and at realistic attack prevalence

Needs store.pkl from the revised exp_classify.py (it contains the GBM ensemble). Agents are not retrained.
Writes results_reviewer.json and the CSV files named below.
"""
import json, numpy as np, pandas as pd, networkx as nx
from sklearn.metrics import roc_auc_score, average_precision_score

src = open("exp_sensitivity.py").read()
exec(src[:src.index("BASE = dict(")])       # build(), cascade_all(), pillars(), calibrate(), reliability(), actions(), PREP, ...
BASE = dict(n_dc=4, n_db=8, n_gw=12, n_ws=36, replicas=1, w_lo=0.4, w_hi=0.95, db_dc=2, gw_db=2, ws_gw=(1, 2))
EG, ET1, THETA = 0.95, 0.80, 0.5
MD5 = S["md5"]
OUT = {}

# ------------------------------------------------------------------ networks
def facts_from_graphs(graphs, theta=THETA):
    F = []
    for G in graphs:
        btw = nx.betweenness_centrality(G, normalized=True); nodes = list(G.nodes); n = len(nodes)
        R = np.array([0.45 * len(nx.descendants(G, v)) / (n - 1) + 0.35 * btw[v] + 0.20 * TW[G.nodes[v]["tier"]] for v in nodes])
        U = G.to_undirected()
        F.append({"tier": np.array([G.nodes[v]["tier"] for v in nodes]), "R": R, "casc": cascade_all(G, theta), "n": n,
                  "deg": np.array([U.degree(v) for v in nodes])})
    return F


def scale_free_net(seed, n=60, w_lo=0.4, w_hi=0.95):
    """Independent generator (point 7): directed scale-free dependency graph, tiers assigned from reach."""
    rng = np.random.default_rng(seed)
    M = nx.scale_free_graph(n, seed=int(seed))
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for u, v in M.edges():
        if u != v and not G.has_edge(u, v):
            G.add_edge(u, v, w=float(np.round(rng.uniform(w_lo, w_hi), 2)))
    reach = sorted(G.nodes, key=lambda v: -len(nx.descendants(G, v)))
    n1, n2 = round(0.2 * n), round(0.2 * n)       # same tier shares as the base network (12/12/36 of 60)
    for i, v in enumerate(reach):
        G.nodes[v]["tier"] = 1 if i < n1 else (2 if i < n1 + n2 else 3)
    return G


print("building networks ...", flush=True)
NETS = {
    "base (seeds 0-19, as in paper)": facts_from_graphs([build(t, **BASE) for t in range(N_TOPO)]),
    "same generator, unseen seeds 1000-1019": facts_from_graphs([build(1000 + t, **BASE) for t in range(N_TOPO)]),
    "independent generator: scale-free": facts_from_graphs([scale_free_net(2000 + t) for t in range(N_TOPO)]),
}
BASEF = NETS["base (seeds 0-19, as in paper)"]

# ------------------------------------------------------------------ predictions: MLP agent (paper) and GBM ensemble
def prep_with(detector):
    P = {}
    for seed, D in store.items():
        A = dict(D["agents"])
        if detector == "GBM":
            A["fused"] = D["agents"]["gbm"]          # GBM ensemble replaces A4; A1-A3 (P1, P3) unchanged
        cal = calibrate(A, y[D["va"]]); p = pillars(A, "te", cal)
        P[seed] = (p, reliability(p, cal), cal, y[D["te"]], MD5[D["te"]])
    return P


PREPS = {"MLP": prep_with("MLP"), "GBM": prep_with("GBM")}
POLS = [("B1 naive isolation", "MLP", "B1"), ("B2 uncertainty triage", "MLP", "B2"), ("B3 graduated only", "MLP", "B3"),
        ("SR-DMAF (MLP agent)", "MLP", "SR-DMAF"),
        ("B1 naive isolation (GBM)", "GBM", "B1"), ("B2 uncertainty triage (GBM)", "GBM", "B2"),
        ("SR-DMAF policy with GBM detector", "GBM", "SR-DMAF")]


def assign(seed, n_alerts, facts, scen="uniform"):
    """Same host/network assignment as run() in exp_sensitivity.py (uniform scenario is drawn first)."""
    rng = np.random.default_rng(100 + seed)
    ti = rng.integers(0, len(facts), n_alerts)
    hi = rng.integers(0, facts[0]["n"], n_alerts)
    if scen == "tier1":
        ti = rng.integers(0, len(facts), n_alerts)
        hi = rng.choice(np.where(facts[0]["tier"] == 1)[0], n_alerts)
    return ti, hi


def per_alert(prep, pol, facts, seed, scen="uniform"):
    p, rel, cal, yt, h = prep[seed]
    ti, hi = assign(seed, len(yt), facts, scen)
    R = np.array([facts[t]["R"][k] for t, k in zip(ti, hi)])
    casc = np.array([facts[t]["casc"][k] for t, k in zip(ti, hi)])
    deg = np.array([facts[t]["deg"][k] for t, k in zip(ti, hi)])
    a = actions(pol, p, rel, R, cal)
    return {"a": a, "y": yt, "h": h, "ti": ti, "R": R, "casc": casc, "deg": deg, "n": facts[0]["n"]}


def summarise(x, w=None):
    """CFR and SAR follow exp_srvl.outcomes(): CFR = mean fraction of other hosts that stop serving per
    alert; SAR = mean fraction of benign hosts still serving (59 benign hosts for a malicious target, 60
    otherwise). P_cascade = share of alerts causing any cascade at all (cfr > 0), the event-frequency
    counterpart to CFR's expected magnitude."""
    mal = x["y"] != 0; a = x["a"]; w = np.ones(len(a)) if w is None else w; n = x["n"]
    e = np.select([a == "T4", a == "G", a == "T1"], [1.0, EG, ET1], 0.0)
    act = np.isin(a, ["T4", "G", "T1"]); hard = a == "T4"; cfr = np.where(hard, x["casc"], 0.0)
    lost = np.where(mal, cfr * (n - 1), cfr * (n - 1) + hard)
    wm = lambda v, m: float(np.sum(v[m] * w[m]) / np.sum(w[m]))
    return {"containment": wm(e, mal), "deferred_mal": wm((a == "defer").astype(float), mal),
            "benign_action": wm(act.astype(float), ~mal), "CFR": wm(cfr, np.ones(len(a), bool)),
            "P_cascade": wm((cfr > 0).astype(float), np.ones(len(a), bool)),
            "SAR": wm(1 - lost / (n - mal), np.ones(len(a), bool))}


# ================================================================== point 4: GBM containment baseline
rows = []
for name, det, pol in POLS:
    for scen in ("uniform", "tier1"):
        for seed in PREPS[det]:
            rows.append({"policy": name, "scenario": scen, "seed": seed,
                         **summarise(per_alert(PREPS[det], pol, BASEF, seed, scen))})
T4 = pd.DataFrame(rows)
tab4 = T4.groupby(["scenario", "policy"], sort=False).agg(["mean", "std"]) .drop(columns="seed") * 100
tab4.round(2).to_csv("results_reviewer_gbm_policies.csv")
print("\n=== Point 4: policies with MLP vs GBM detector (%, mean/std over seeds) ===\n", tab4.round(2).to_string())

# ================================================================== point 5: analyst delay + attack progression
# A deferred alert waits D ~ Exp(mean m) for an analyst; the attacker moves laterally after S ~ Exp(mean s).
# P(analyst acts first) = s / (m + s). A graduated/T1 action that fails is escalated to the analyst queue.
# If lateral movement happens first, the attacker reaches the target's network neighbours (expected extra hosts).
res5 = []
for name, det, pol in POLS:
    for m in (15, 60, 240):
        for s in (30, 60, 120):
            q = s / (m + s)
            per = []
            for seed in PREPS[det]:
                x = per_alert(PREPS[det], pol, BASEF, seed); a, mal = x["a"], x["y"] != 0
                first = np.select([a == "T4", a == "G", a == "T1", a == "defer"], [1.0, EG, ET1, 0.0], 0.0)
                to_analyst = np.select([a == "G", a == "T1", a == "defer"], [1 - EG, 1 - ET1, 1.0], 0.0) * mal + (a == "defer") * ~mal
                secured = first + to_analyst * q                      # missed detections ("none") are never secured
                spread = 1 - secured
                per.append({"secured_before_spread": secured[mal].mean(),
                            "extra_hosts_per_mal_alert": (spread * x["deg"])[mal].mean(),
                            "analyst_queue_per_1000_alerts": 1000 * to_analyst.mean()})
            d = pd.DataFrame(per)
            res5.append({"policy": name, "analyst_delay_min": m, "lateral_move_min": s,
                         **{k + "_mean": d[k].mean() for k in d}, **{k + "_std": d[k].std(ddof=1) for k in d}})
R5 = pd.DataFrame(res5); R5.to_csv("results_reviewer_delay.csv", index=False)
print("\n=== Point 5: share of malicious alerts secured before lateral movement (lateral move mean 60 min) ===")
print(R5[R5.lateral_move_min == 60].pivot(index="policy", columns="analyst_delay_min", values="secured_before_spread_mean").round(4).to_string())

# ================================================================== point 6: cluster bootstrap
# Each replicate resamples (i) the five evaluation seeds, (ii) unique test binaries within each seed (all rows of a
# binary together) and (iii) the 20 network instances (alerts carry the weight of their network's multiplicity).
B = 2000
rng = np.random.default_rng(0)
pa = {pol: {seed: per_alert(PREPS["MLP"], pol, BASEF, seed) for seed in PREPS["MLP"]} for pol in ("B1", "SR-DMAF")}
codes = {}
for seed in PREPS["MLP"]:
    u, inv = np.unique(pa["B1"][seed]["h"], return_inverse=True); codes[seed] = (len(u), inv)


def stats(pol, seed, w):
    x = pa[pol][seed]; mal = x["y"] != 0; act = np.isin(x["a"], ["T4", "G", "T1"])
    cfr = np.where(x["a"] == "T4", x["casc"], 0.0)
    return np.array([np.sum(w[~mal] * act[~mal]), np.sum(w[~mal]), np.sum(w * cfr), np.sum(w)])


seeds = list(PREPS["MLP"])
point = {pol: sum(stats(pol, s, np.ones(len(pa[pol][s]["a"]))) for s in seeds) for pol in ("B1", "SR-DMAF")}
boot = []
for b in range(B):
    acc = {"B1": np.zeros(4), "SR-DMAF": np.zeros(4)}
    netw = rng.multinomial(N_TOPO, np.ones(N_TOPO) / N_TOPO)
    for s in rng.choice(seeds, len(seeds), replace=True):
        nb, inv = codes[s]
        cw = rng.multinomial(nb, np.ones(nb) / nb)
        w = cw[inv] * netw[pa["B1"][s]["ti"]]
        for pol in acc: acc[pol] += stats(pol, s, w)
    rb1, rsr = acc["B1"], acc["SR-DMAF"]
    boot.append([rb1[0] / rb1[1], rsr[0] / rsr[1], rb1[2] / rb1[3], rsr[2] / rsr[3]])
boot = np.array(boot)
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
ben1, bensr = point["B1"][0] / point["B1"][1], point["SR-DMAF"][0] / point["SR-DMAF"][1]
cfr1, cfrsr = point["B1"][2] / point["B1"][3], point["SR-DMAF"][2] / point["SR-DMAF"][3]
OUT["point6_cluster_bootstrap"] = {
    "B": B, "resampled": ["evaluation seeds", "unique test binaries", "network instances"],
    "benign_action_B1": ben1, "benign_action_B1_ci": ci(boot[:, 0]),
    "benign_action_SR": bensr, "benign_action_SR_ci": ci(boot[:, 1]),
    "benign_reduction": 1 - bensr / ben1, "benign_reduction_ci": ci(1 - boot[:, 1] / boot[:, 0]),
    "CFR_B1": cfr1, "CFR_B1_ci": ci(boot[:, 2]), "CFR_SR": cfrsr, "CFR_SR_ci": ci(boot[:, 3]),
    "CFR_reduction": 1 - cfrsr / cfr1, "CFR_reduction_ci": ci(1 - boot[:, 3] / boot[:, 2]),
    "p_one_sided_benign": float(np.mean(boot[:, 1] >= boot[:, 0])), "p_one_sided_CFR": float(np.mean(boot[:, 3] >= boot[:, 2]))}
print("\n=== Point 6: cluster bootstrap ===\n", json.dumps(OUT["point6_cluster_bootstrap"], indent=1))

# ================================================================== point 7a: tau_d on independent networks
res7 = []
for net, F in NETS.items():
    Rall = np.concatenate([f["R"] for f in F]); Call = np.concatenate([f["casc"] for f in F]); harm = Call > 0.05
    veto = Rall > TAU_D
    tp, fp = int((veto & harm).sum()), int((veto & ~harm).sum()); fn, tn = int((~veto & harm).sum()), int((~veto & ~harm).sum())
    pol = {}
    for name, det, pl in POLS[:4] + POLS[-1:]:
        pol[name] = np.mean([summarise(per_alert(PREPS[det], pl, F, s))["CFR"] for s in PREPS[det]])
    res7.append({"networks": net, "hosts": F[0]["n"], "harmful_share": harm.mean(),
                 "ROC_AUC": roc_auc_score(harm, Rall) if 0 < harm.sum() < len(harm) else np.nan,
                 "PR_AUC": average_precision_score(harm, Rall) if harm.any() else np.nan,
                 "recall_at_tau": tp / max(tp + fn, 1), "precision_at_tau": tp / max(tp + fp, 1),
                 "false_veto_rate": fp / max(fp + tn, 1), "missed_harmful": fn,
                 **{f"CFR {k}": v for k, v in pol.items()}})
R7 = pd.DataFrame(res7); R7.to_csv("results_reviewer_threshold_networks.csv", index=False)
print("\n=== Point 7a: fixed tau_d = 0.40 on other networks ===\n", R7.round(4).T.to_string())

# ================================================================== point 7b: realistic attack prevalence
# The test split is roughly balanced. Alerts are re-weighted so that malicious files are a share pi of all alerts.
res7b = []
for pi in (0.5, 0.10, 0.01):
    for name, det, pol in POLS:
        per = []
        for seed in PREPS[det]:
            x = per_alert(PREPS[det], pol, BASEF, seed); mal = x["y"] != 0; a = x["a"]
            w = np.where(mal, pi / mal.sum(), (1 - pi) / (~mal).sum()) * 1000          # weights sum to 1000 alerts
            act = np.isin(a, ["T4", "G", "T1"]); hard = a == "T4"
            veto = (a == "G") & (x["R"] > TAU_D) if pol == "SR-DMAF" else np.zeros(len(a), bool)
            per.append({"benign_disrupted_per_1000": np.sum(w * (act & ~mal)),
                        "harmful_isolations_per_1000": np.sum(w * (hard & (x["casc"] > 0.05))),
                        "collapsed_hosts_per_1000": np.sum(w * np.where(hard, x["casc"], 0.0)) * (x["n"] - 1),
                        "analyst_referrals_per_1000": np.sum(w * (a == "defer")),
                        "precision_of_automatic_actions": np.sum(w * (act & mal)) / max(np.sum(w * act), 1e-12),
                        "vetoes_per_1000": np.sum(w * veto), "vetoes_on_benign_per_1000": np.sum(w * (veto & ~mal))})
        d = pd.DataFrame(per)
        res7b.append({"malicious_share": pi, "policy": name, **d.mean().to_dict()})
R7b = pd.DataFrame(res7b); R7b.to_csv("results_reviewer_prevalence.csv", index=False)
print("\n=== Point 7b: per 1000 alerts at different attack prevalence ===\n", R7b.round(3).to_string(index=False))

OUT["point4_table"] = "results_reviewer_gbm_policies.csv"
OUT["point5_table"] = "results_reviewer_delay.csv"
OUT["point7a_table"] = "results_reviewer_threshold_networks.csv"
OUT["point7b_table"] = "results_reviewer_prevalence.csv"
json.dump(OUT, open("results_reviewer.json", "w"), indent=1)
