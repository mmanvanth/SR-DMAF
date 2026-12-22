# SR-DMAF: reproducible experiments

Code for "SR-DMAF: Cascade-Aware Self-Reflective Multi-Agent Verification for Automated Ransomware Containment"
(WCSC 2027). Every number in the paper is produced by these scripts. `CODE_CHANGES.md` lists what changed for the
camera-ready revision.

## Requirements
Python 3.10+ (tested on 3.12.10) and the exact package versions pinned in `requirements.txt`
(`pip install -r requirements.txt`). No GPU is needed. The full pipeline takes about 30–60 minutes on a laptop.

## Data
Download the Ransomware Dataset 2024 (https://doi.org/10.5281/zenodo.13890887; Kaggle mirror:
mexwell/ransomware-dataset-2024), file `Final_Dataset_without_duplicate.csv` (MD5 9f3c9acf3e5d47799e5abe3d942448dc),
and put it at `data/Final_Dataset_without_duplicate.csv`, or set the environment variable `SRDMAF_DATA` to its path.
The dataset is not redistributed here.

## Run
Run everything with `run_all.bat` (Windows) or `./run_all.sh` (Linux/macOS, executable; `bash run_all.sh` also
works if the executable bit was lost in transit), or step by step from this folder:

| Step | Script | Produces | Used in the paper |
|---|---|---|---|
| 1 | `exp_classify.py` | `results_dataset_counts.csv`, `results_classification.csv`, `results_classification_validation.csv`, `store.pkl` | Sect. 5.1 (unique-binary counts), Table 2, Sect. 6.1 (binary-level and binary-weighted results); the validation file supports Sect. 4.2's statement that A3 (network view) is excluded for its validation-set family macro-F1: 23.40% measured, matching the paper's "23.4%" |
| 2 | `exp_srvl.py` | `results_policies.csv`, `results_reliability.csv`, `results_calibration.csv`, `results_latency.json` | Table 3, Sect. 6.1 (reliability levels) |
| 3 | `exp_sensitivity.py` | `results_sensitivity_topology.csv`, `results_sensitivity_efficacy.csv` | Sect. 6.4 (success rates, twelve network variants) |
| 4 | `exp_calibration.py` | `results_calibration_ece.csv`, `results_reliability_diagram.json` | Sect. 6.1 (calibration error) |
| 5 | `exp_riskscore.py` | `results_riskscore.json` | Sect. 6.3 (risk-score evaluation, veto metrics at tau_d) |
| 6 | `exp_stats_side.py` | `results_stats_side.json` | Sect. 6.4 (side effects of graduated actions) |
| 7 | `exp_reviewer.py` | `results_reviewer*.csv`, `results_reviewer.json` | Table 3 (GBM rows, including SAR, P(cascade) and the Tier-1-scenario SAR), Table 4, Sect. 6.2 (cluster-bootstrap CIs), Sect. 6.3 (unseen and scale-free networks) |
| 8 | `exp_ablation_sandbox.py` | `results_ablation_sandbox.csv` | A4 retrained without the four sandbox-verdict features (`processes_malicious`, `processes_suspicious`, `files_malicious`, `files_suspicious`); detection accuracy / family macro-F1 without them, vs. the full-feature numbers in `results_classification.csv` |
| 9 | `exp_ransomware_only.py` | `results_ransomware_only.csv` | Containment, deferral, benign-action and CFR for B1/B2/B3/SR-DMAF restricted to actual ransomware alerts plus benign alerts (RAT/Stealer/Trojan test rows excluded) |
| 10 | `exp_isolation_success.py` | `results_isolation_success.csv` | Containment/benign-action/CFR with T4 (hard isolation) success lowered from 1.00 to 0.90, e_G = 0.95 and e_T1 = 0.80 unchanged |
| 11 | `exp_tier1_veto.py` | `results_tier1_veto.csv`, `results_tier1_veto_disagreements.csv` | SR-DMAF's cascade-risk veto (R > tau_d) vs. a baseline that instead blocks hard isolation of any Tier-1 host; per-alert agreement rate and any alerts where the two rules disagree |
| 12 | `exp_scalefree_recalibration.py` | `results_scalefree_recalibration.csv` | Whether recalibrating tau_d on a disjoint set of scale-free graphs changes the "0 of 8 harmful isolations caught" finding in step 7's scale-free row. Under both recalibration rules tried, it does not: one catches all 8 (at an unusable false-veto rate), the other catches 4 of 8 |

Steps 2–7 reuse the predictions stored by step 1 and do not retrain the agents. Steps 9–11 also reuse `store.pkl`;
steps 8 and 12 need neither `store.pkl` (12 only needs the topology/cascade model, not the detector) nor retraining
of anything else. `results/` holds the result files this pipeline produces (see Files below). `exp_stats_side.py` also reports
the alert-level bootstrap of the submitted version; the paper's confidence intervals now come from the cluster
bootstrap in `exp_reviewer.py`.

Steps 8–12 add four analyses beyond the submitted pipeline (a sandbox-feature ablation, a ransomware-only policy
evaluation, a T4-success sensitivity sweep, and a Tier-1-rule baseline) plus the scale-free recalibration check in
step 12.

## Figures
Run from this folder, e.g. `python figures/fig2.py`; images are written to `fig/`. Fig. 1 of the paper (architecture)
is `figures/fig2.py`. The other scripts (`fig1.py`, `fig4.py`, `fig_riskscore.py`, `fig3_and_legacy.py`) draw figures
of the submitted version that were folded into the text of the final paper.

## Files
- `core.py` – feature views, numpy MC-dropout MLP, topology generator, cascade model (Eq. 1), blast radius (Eq. 4)
- `results/` – every result file the "Produces" column above names, regenerated by the matching script. Steps
  1–7's files were produced for the original submission; steps 8–12's files are new for this revision. Rerunning
  a step overwrites its own files in place (same names) -- there is no separate "old" vs. "new" copy kept.

## Modelling assumptions (paper Sect. 5.2; sensitivity in Sect. 6.4)
Efficacy of actions: T4 = 1.0, T1+T2+T3 = e_G (0.95; varied 0.70–1.00), T1 alone = 0.80 (varied 0.60–0.90).
Graduated actions keep dependency edges. Cascade threshold theta = 0.5. tau_d = 0.40. Analyst delay and lateral
movement are exponential with means m in {15, 60, 240} min and s in {30, 60, 120} min.
