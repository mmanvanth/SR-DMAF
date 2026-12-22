#!/usr/bin/env bash
# Runs every experiment (Linux/macOS). Dataset: data/Final_Dataset_without_duplicate.csv or $SRDMAF_DATA.
set -e
export SRDMAF_DATA="${SRDMAF_DATA:-data/Final_Dataset_without_duplicate.csv}"
for s in exp_classify exp_srvl exp_sensitivity exp_calibration exp_riskscore exp_stats_side exp_reviewer; do
  echo "== $s"; python3 "$s.py"
done
# V3 reviewer-checklist experiments (sandbox ablation retrains from scratch, ~3-5 min; the rest reuse store.pkl)
for s in exp_ablation_sandbox exp_ransomware_only exp_isolation_success exp_tier1_veto exp_scalefree_recalibration; do
  echo "== $s"; python3 "$s.py"
done
echo "Done. Result files (results_*.csv / *.json) are in this folder."
