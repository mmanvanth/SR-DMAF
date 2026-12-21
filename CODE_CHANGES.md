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
