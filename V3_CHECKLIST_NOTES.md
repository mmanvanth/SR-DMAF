# V3 GitHub update checklist: methodology notes

This file documents the four new reviewer-checklist experiments added for the V3 revision (checklist
items 1, 2, 4, 6) and the scale-free recalibration check that item 3 asks for, which was already added in an
earlier revision. Numeric outputs are in `results/` and the paper-claim mapping is in `README.md`.
Checked against the actual V3 manuscript text ("SR-DMAF corrected paper v3.docx"), not just the checklist's
own summary of it.

## Status against the V3 manuscript
| Item | V3 claim | Reproduced | Result |
|---|---|---|---|
| 1 (sandbox ablation) | A4 w/o 4 sandbox-verdict features: 94.85% / 81.89% | **Yes, exact match** | `results_ablation_sandbox.csv`: 94.85% bin. acc., 81.89% fam. macro-F1 (full-feature baseline 99.07%/87.33% also matches Table 2 exactly) |
| 3 (scale-free) | Fixed tau_d catches 0 of 8 harmful isolations on scale-free graphs; still 0 "even after recalibrating tau_d on separate scale-free graphs" | **Partly** | The first half reproduces exactly (`results_reviewer_threshold_networks.csv`, already committed). The recalibration half does **not** reproduce under either recalibration rule I tried (see below) -- flagged, not forced |
| 2 (ransomware-only) | SR-DMAF 84.4% ransomware containment, B1 98.9%; CFR 1.16% -> 0.06% | **Yes, exact match** | `results_ransomware_only.csv`: SR-DMAF 84.407%, B1 98.913%, CFR 1.160% -> 0.061% |
| 4 (90% T4 success) | B1 89.3%, SR-DMAF 79.8% | **Yes, exact match** | `results_isolation_success.csv` (uniform scenario): B1 89.336%, SR-DMAF 79.796%; the eT4=1.00 row also re-confirms Table 2's 99.26%/86.52% |
| 6 (Tier-1 rule) | Not in the V3 text; a reviewer-requested new comparison | **Done** | `results_tier1_veto.csv`: 0 disagreements in 30,702 compared alerts -- the two rules are identical on this network family because tau_d = 0.40 happens to fall exactly between the base network's Tier-2 (max R = 0.196) and Tier-1 (min R = 0.625) ranges, so "R > tau_d" and "host is Tier-1" pick out the same hosts here |

### Scale-free recalibration: a genuine discrepancy, not papered over
The manuscript states the fixed veto catches none of the 8 harmful scale-free isolations "even after
recalibrating tau_d on separate scale-free graphs," but does not say what recalibration procedure was used.
`exp_scalefree_recalibration.py` tries two principled, pre-registered (not cherry-picked after seeing the
outcome) criteria, both fit only on a disjoint set of 20 calibration scale-free graphs (seeds 3000-3019) and
then applied unchanged to the 20 test graphs (seeds 2000-2019):
- **Youden's J** on the calibration ROC curve: recalibrated tau_d = 0.120 -> catches all 8 (recall 1.00), but
  at a 51% false-veto rate -- an operationally unusable threshold, which is presumably why the paper would not
  report this as "recalibration."
- **The same structural rule used to justify tau_d = 0.40** ("lies between the Tier-2 and Tier-1 score
  ranges"), recomputed on the calibration graphs: recalibrated tau_d = 0.248 -> catches 4 of 8 (recall 0.50).
  Tier-1 and Tier-2 R-score ranges actually *overlap* on scale-free graphs (0.150-0.265 vs. 0.230-0.353),
  unlike the base network where they are cleanly separated, and 5 of the 8 harmful hosts are Tier-3 (low
  reach/betweenness despite causing a cascade in this generator) -- a tier-gap threshold can never catch a
  Tier-3 host by construction.

Neither reproduces "none caught after recalibration." This may mean the paper used a different, unstated
recalibration rule, a different "harmful" cut-off, or a different calibration-graph seed range -- worth
checking against your own analysis before camera-ready. `results_scalefree_recalibration.csv` has both
criteria's full numbers so this is easy to re-check.

## 1. Sandbox feature removal (`exp_ablation_sandbox.py`)
- **What changed.** A4 (the fused detector) is retrained with four columns removed from the behavioural view:
  `processes_malicious`, `processes_suspicious`, `files_malicious`, `files_suspicious` -- the sandbox's own
  verdict on the sample, rather than raw telemetry. The static (PE header) and network views are unchanged.
- **Splits/seeds/settings.** Identical to `exp_classify.py`: hash-grouped (`GroupShuffleSplit` on `md5`) 70/15/15
  train/val/test, 5 seeds (0-4), `MCDropoutMLP` with the same hyperparameters (hidden (128, 64), dropout 0.2,
  Adam, class-weighted loss, early stopping on validation family macro-F1, patience 10, max 80 epochs), and a
  `HistGradientBoostingClassifier(max_iter=300, class_weight="balanced")` baseline, trained on raw (unscaled)
  features as in `exp_classify.py`. No sample weighting (binary-weighted variants are a separate ablation).
- **Metrics reported.** Row-level and unique-binary-level (`u_*`) binary detection accuracy and family
  macro-F1, both variants side by side (`fused (all features)` vs. `fused minus 4 sandbox-verdict features`),
  mean over 5 seeds, in `results_ablation_sandbox.csv`.

## 2. Ransomware-only evaluation (`exp_ransomware_only.py`)
- **V3 claim.** "On ransomware and benign records only, SR-DMAF contains 84.4% of ransomware (B1: 98.9%) and
  lowers CFR from 1.16% to 0.06%."
- **Records included.** The dataset has five `Category` values: `Benign`, `Ransomware`, `RAT`, `Stealer`,
  `Trojan`. This evaluation keeps only the already-held-out test rows with `Category in {Ransomware, Benign}`
  and drops RAT/Stealer/Trojan test rows entirely -- they are evaluated as neither the positive nor the
  negative class here. Agents are not retrained; the same five hash-grouped test splits from `store.pkl` are
  reused, just filtered.
- **Trial assignment.** Each kept test row becomes one alert, assigned to one of the 20 base-network instances
  and one host uniformly at random, exactly as in `exp_sensitivity.per_alert` / `results_policies.csv` (same
  per-seed RNG seed, `100 + seed`), so results are on the paper's standard network family, not a new one.
- **Denominators.** `containment_pct` is the mean action-efficacy among ransomware alerts only (T4=1.0,
  e_G=0.95, e_T1=0.80), i.e. divided by the ransomware-alert count, not by all malicious alerts. `benign_action_pct`
  is divided by the kept benign-alert count. `CFR_pct` is divided by all kept alerts (ransomware + benign), the
  same convention as `results_policies.csv` and `results_reviewer_gbm_policies.csv`. Per-seed sample counts
  (`n_ransomware_alerts`, `n_benign_alerts`) are columns in the output CSV.

## 3. Scale-free recalibration (already in `exp_reviewer.py`, re-documented here)
- **Calibration graph/seeds.** tau_d = 0.40 is a fixed design constant (paper Sect. 5.2), not fit on any
  specific network; `tau_u`/`tau_c`/`tau_e` (the *reliability* thresholds, separate from tau_d) are calibrated
  per evaluation seed on that seed's **validation** split of the dataset (`exp_sensitivity.calibrate`), never on
  network topology, so there is no leakage between the network a point is tested on and anything "calibrated."
- **Test graphs.** Three disjoint network families, 20 instances each: the base family (seeds 0-19, the one
  used everywhere else in the paper), the same generator with unseen seeds 1000-1019, and an independent
  generator (`scale_free_net`, `networkx.scale_free_graph`, 60 hosts, weights U[0.4, 0.95], tier shares 20/20/60%
  by reachability), seeds 2000-2019.
- **Selection criterion for "caught."** A host is "harmful" if its hard-isolation cascade fraction
  (`cascade_all`, Eq. 1 iterated to a fixed point) exceeds 0.05. It is "caught" by the veto if its blast-radius
  score R exceeds tau_d = 0.40 (`recall_at_tau` in `results_reviewer_threshold_networks.csv`).
- **Result.** On the scale-free family, 8 of 1,200 (60 hosts x 20 instances) hosts are harmful by that
  definition, and `recall_at_tau = 0.0`: none of the 8 is caught by the fixed R > 0.40 veto (ROC-AUC 0.78, so R
  still ranks them above average, just not above the fixed threshold). This is the generalisation limitation the
  checklist asks V3 to state explicitly.

## 4. 90% isolation success (`exp_isolation_success.py`)
- **V3 claim.** "With 90% T4 success, containment is 89.3% for B1 and 79.8% for SR-DMAF." (immediately after
  the e_G sweep paragraph, so e_G = 0.95, e_T1 = 0.80, uniform-host scenario are the implied fixed values.)
- **What varies.** Only T4's own success probability, from 1.00 (the paper's base assumption) to 0.90: even a
  hard-isolated host sometimes fails to stop the ransomware in time (e.g. encryption already in flight, action
  applied too late). Decisions (which action a policy takes) are unchanged -- only the realised outcome when a
  T4 is taken.
- **Other assumptions held fixed.** e_G = 0.95 (graduated: T1+T2+T3), e_T1 = 0.80 (T1 alone), theta = 0.5,
  tau_d = 0.40, the base network family (20 instances, seeds 0-19), uniform-host and Tier-1-host scenarios, same
  5 evaluation seeds. A T4 that fails is still modelled as severing the target's dependency edges (CFR is
  computed the same way whether or not the isolation itself succeeded), since the collateral cascade comes from
  cutting the host off the network, not from whether the malware was stopped in time.
- **Output.** `results_isolation_success.csv`: containment/benign-action/CFR by scenario, e_T4 in {1.00, 0.90}
  and policy (B1/B2/B3/SR-DMAF), mean over 5 seeds.

## 6. Tier-1 rule vs. cascade-risk veto (`exp_tier1_veto.py`)
- **Baseline definition.** "B4 (Tier-1 rule)" uses the same evidence/uncertainty/consensus reliability tiering
  as SR-DMAF (HIGH/MEDIUM/LOW unchanged). At HIGH reliability it hard-isolates (T4) unless the target host's
  tier equals 1 (domain controllers / database servers), in which case it downgrades to graduated (G) -- a fixed
  rule on host identity, not on the computed blast-radius score R.
- **Comparison.** Both rules are run alongside each other alert-by-alert, on the same base network family (20
  instances) and the same per-seed alert assignment as `results_policies.csv`, for both the uniform-host and
  Tier-1-host scenarios. `results_tier1_veto.csv` has containment/benign-action/CFR and the agreement rate for
  each; `results_tier1_veto_disagreements.csv` lists every alert (seed, scenario, network instance, host tier,
  R) where the two rules choose a different action -- empty if none differ on these networks/alerts.
