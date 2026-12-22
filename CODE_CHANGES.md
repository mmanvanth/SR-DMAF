# Code changes for the WCSC 2027 revision (Reviewer 2, points 3–7)

Base code: https://github.com/mmanvanth/SR-DMAF (as submitted with the paper).
All changes were made on 21 December 2026 for the camera-ready version. The original experiments are untouched: rerunning them gives the
paper's numbers exactly (MLP-fused 99.07% detection / 87.33% family macro-F1; SR-DMAF containment 86.52%,
benign actions 0.11%, CFR 0.11%, deferred 11.09%).

## Summary of files

| File | Status | Why |
|---|---|---|
| `core.py` | changed | optional per-row training weights in the MLP (point 3) |
| `exp_classify.py` | changed | unique-binary counts and metrics, binary-weighted models, GBM ensemble (points 3, 4) |
| `exp_srvl.py` | changed (1 line) | dataset path read from `SRDMAF_DATA` |
| `exp_reviewer.py` | **new** | experiments for points 4, 5, 6, 7 |
| `README.md` | rewritten | data location, run steps mapped to the final paper's tables and sections, figures |
| `run_all.bat`, `run_all.sh` | **new** | run the whole pipeline (Windows / Linux, macOS) |
| `figures/*.py` | changed | paths relative to the repository instead of the author's machine; output to `fig/` |
| `.gitignore` | **new** | keeps `data/`, `store.pkl` and `fig/` out of the repository |
| `requirements.txt` | **new** | numpy, pandas, scikit-learn, scipy, networkx, matplotlib |
| `exp_sensitivity.py`, `exp_calibration.py`, `exp_riskscore.py`, `exp_stats_side.py` | unchanged | |

## Dataset path
Scripts read the dataset path from the environment variable `SRDMAF_DATA`
(default `data/Final_Dataset_without_duplicate.csv`). That file is identical to the paper's dataset
(21,752 rows, 13,903 unique md5, 24 conflicting hashes removed by `core.load`). Despite its name it still has
repeated binaries (2,348 binaries with more than one row; max 326 rows).

---

## `core.py`
- `MCDropoutMLP.fit(..., sample_weight=None)`: new optional argument. Weights are normalised to mean 1 and
  multiplied into the class-weighted loss in `_step(..., sw)`. Without it, training is exactly as before.

## `exp_classify.py`
1. **Dataset counts (point 3).** After loading, writes `results_dataset_counts.csv`: for every Class, Category
   and Family value, the number of rows, unique binaries, mean and max rows per binary. Also prints how many
   binaries have more than one row.
2. **Binary-level test metrics (point 3).** New `metrics_unique()`: averages each binary's predicted
   probabilities over its test rows, then computes the same metrics with every binary counted once. Added for
   all models on the hash-grouped split as columns prefixed `u_` (`u_bin_acc`, `u_fam_macroF1`, ...), plus
   `n_test_rows`, `n_test_binaries`.
3. **Binary-weighted training (point 3).** New `binary_weights(idx)` = 1 / (rows of that binary in the
   partition), so every training binary has equal total weight. Two extra models on the grouped split:
   `MLP-fused-binaryweighted` and `HGB-fused-binaryweighted`.
4. **GBM ensemble for the containment baseline (point 4).** GBM has no MC dropout, so SRVL's uncertainty pillar
   (P2) uses an ensemble instead: `N_GBM` (default 5, env `SRDMAF_N_GBM`) HistGradientBoosting models, each
   trained on a bootstrap resample of training *binaries* (via sample weights), different seeds,
   `max_iter=300`, `class_weight="balanced"`. Their validation/test probabilities are stored as
   `store[seed]["agents"]["gbm"] = {"MCva": K×N×C, "MCte": K×N×C}`, the same shape as the MLP's MC passes.
   Ensemble metrics are reported as model `HGB-ensemble5-fused`.
5. `store.pkl` now also contains the GBM ensemble; `md5` is stored as before.
- Runtime: about 20 minutes on 2 cores (was about 10).

## `exp_reviewer.py` (new)
Loads `store.pkl` and reuses the functions of `exp_sensitivity.py` (same trick as `exp_stats_side.py`:
`exec` of the file up to `BASE = dict(`). No retraining. Settings: e_G = 0.95, e_T1 = 0.80, θ = 0.5,
τ_d = 0.40, 20 networks, 5 seeds. Alert-to-host assignment is identical to `run()` in `exp_sensitivity.py`
(rng seed 100 + seed).

- **Point 4 – GBM baseline under the same policy.** `prep_with("GBM")` swaps the fused MLP (A4) for the GBM
  ensemble; evidence (P1) and consensus (P3) still come from agents A1–A3; τ_u and τ_c are recalibrated on
  validation exactly as for the MLP. Policies compared: B1, B2, B3 and SR-DMAF with the MLP; B1, B2 and SR-DMAF
  with GBM. Uniform-host and Tier-1 scenarios. Output: `results_reviewer_gbm_policies.csv`
  (containment, deferred malicious, benign actions, CFR; mean and std over seeds, in %).
- **Point 5 – analyst delay and attack progression.** Closed-form expectation, no extra randomness:
  analyst delay D ~ Exp(mean m), attacker lateral movement S ~ Exp(mean s), P(analyst first) = s / (m + s).
  Deferred alerts wait for the analyst; a graduated (G) or T1 action that fails (probability 1 − e) is escalated
  to the analyst; missed detections are never secured; T4 always secures. If the attacker moves first, it
  reaches the target's network neighbours (undirected degree). Grid: m ∈ {15, 60, 240} min,
  s ∈ {30, 60, 120} min. Output: `results_reviewer_delay.csv` (secured before spread, extra hosts per malicious
  alert, analyst queue per 1000 alerts).
- **Point 6 – cluster bootstrap.** B = 2000 replicates; each one resamples the 5 seeds, the unique test binaries
  within each seed (all rows of a binary together) and the 20 network instances (alerts weighted by their
  network's multiplicity). Reports benign-action rate and CFR for B1 and SR-DMAF, the reductions, 95% CIs and
  one-sided p-values. Output: `results_reviewer.json` → `point6_cluster_bootstrap`.
  Replaces the alert-level bootstrap in `exp_stats_side.py` for the paper's CIs.
- **Point 7a – τ_d on other networks.** Three network families of 20 networks each: base (seeds 0–19, as in
  the paper), same generator with unseen seeds 1000–1019, and an independent generator
  `scale_free_net()` (`nx.scale_free_graph`, 60 hosts, weights U[0.4, 0.95], tiers 20/20/60% by reach).
  For each: harmful share (cascade > 5%), ROC-AUC, PR-AUC, recall/precision/false-veto rate at τ_d = 0.40,
  and CFR per policy. Output: `results_reviewer_threshold_networks.csv`.
- **Point 7b – realistic prevalence.** Alerts are reweighted so malicious files are 50%, 10% or 1% of
  1000 alerts. Per policy: benign disrupted, harmful isolations, collapsed hosts, analyst referrals, precision of
  automatic actions, vetoes and vetoes on benign files, all per 1000 alerts.
  Output: `results_reviewer_prevalence.csv`.
- Runtime: about 5 minutes.

## Results obtained (`results/`)
- Point 3: 7,168 benign / 6,711 malicious unique binaries (1,471 ransomware). Binary-level: 99.12% detection,
  87.39% family macro-F1. Binary-weighted MLP: 98.91% / 86.98%. → duplicates do not inflate the results.
- Point 4: SR-DMAF policy + GBM ensemble: containment 86.20%, benign 0.08%, CFR 0.11%
  (B1 with GBM: benign 0.57%, CFR 1.99%). → the gain comes from the policy, not the detector.
- Point 5 (s = 60 min): secured before spread, SR-DMAF 96.7 / 92.9 / 89.1% at m = 15 / 60 / 240 min;
  B1 99.3%. SR-DMAF queues about 68 alerts per 1000 for analysts. → real trade-off, report it.
- Point 6: CFR reduction 94.7% [92.7, 96.2]; benign-action reduction 90.6% [75.9, 100].
- Point 7a: unseen same-generator networks: recall 0.86, precision 0.24. Scale-free: 8 harmful hosts out of
  1,200, ROC-AUC 0.78, τ_d catches none → state as a limitation.
- Point 7b: at 1% prevalence, precision of automatic actions is 45% for B1 and 89% for SR-DMAF.

## 22 December 2026 revision: V3 GitHub update checklist

Checked against the actual V3 manuscript ("SR-DMAF corrected paper v3.docx"), not just a summary of it.
Full methodology notes (splits, seeds, denominators, assumptions) are in `V3_CHECKLIST_NOTES.md`.

- **`exp_ablation_sandbox.py` (new).** Retrains A4 (MLP) and the HGB baseline on the fused view with four
  sandbox-verdict columns removed (`processes_malicious`, `processes_suspicious`, `files_malicious`,
  `files_suspicious`), same hash-grouped splits/seeds as `exp_classify.py`. **Reproduces the paper's claim
  exactly**: 94.85% binary accuracy, 81.89% family macro-F1 (full-feature baseline 99.07%/87.33% also matches
  Table 2). Output: `results_ablation_sandbox.csv`.
- **`exp_ransomware_only.py` (new).** Same policy evaluation as `exp_srvl.py`/`exp_sensitivity.py`, restricted
  to test rows whose Category is Ransomware or Benign (RAT/Stealer/Trojan rows dropped). Reuses `store.pkl`;
  no retraining. **Reproduces the paper's claim exactly**: SR-DMAF 84.407% ransomware containment, B1 98.913%,
  CFR 1.160% -> 0.061%. Output: `results_ransomware_only.csv`.
- **`exp_isolation_success.py` (new).** Same policies and base network as `exp_sensitivity.py`, with T4's own
  success probability lowered from 1.00 to 0.90 (e_G = 0.95, e_T1 = 0.80 unchanged). **Reproduces the paper's
  claim exactly**: 89.336% (B1) and 79.796% (SR-DMAF) containment on the uniform-host scenario; the e_T4 = 1.00
  row also re-confirms Table 2's 99.26%/86.52%. Output: `results_isolation_success.csv`.
- **`exp_tier1_veto.py` (new).** A reviewer-requested baseline not in the V3 text: "B4", identical to SR-DMAF
  except it blocks hard isolation of any Tier-1 host outright instead of checking the cascade-risk score R
  against tau_d. **0 disagreements in 30,702 compared alerts**: on the base network, tau_d = 0.40 happens to
  fall exactly between the Tier-2 (max R = 0.196) and Tier-1 (min R = 0.625) score ranges, so the two rules
  pick out the same hosts here -- confirms the "earlier check." Outputs: `results_tier1_veto.csv`,
  `results_tier1_veto_disagreements.csv` (empty).
- **`exp_scalefree_recalibration.py` (new).** Checks the V3 claim that recalibrating tau_d on separate
  scale-free graphs still catches none of the 8 harmful isolations. **Does not reproduce** under either of two
  principled recalibration rules tried (Youden's J: catches 8/8 at a 51% false-veto rate; the same Tier-2/Tier-1
  gap rule used to justify tau_d = 0.40: catches 4/8, since Tier-1/Tier-2 R ranges overlap on scale-free graphs
  and most harmful hosts there are Tier-3). Flagged in `V3_CHECKLIST_NOTES.md` rather than forced to match.
  Output: `results_scalefree_recalibration.csv`.
- **`figures/fig2.py`.** MEDIUM path now reads "T1 process freeze only; if encryption continues, escalate to
  SOC analyst" with a dashed arrow to the LOW/escalation box, matching the paper's Fig. 1 caption and the
  T1-then-escalate behaviour in `exp_reviewer.py`'s point-5 model (previously said "probe and re-score", which
  isn't how the code behaves).
