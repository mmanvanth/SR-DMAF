@echo off
REM Runs every experiment. Put the dataset at data\Final_Dataset_without_duplicate.csv
REM or set SRDMAF_DATA to its path first. Takes about 30-60 minutes on a laptop.
if "%SRDMAF_DATA%"=="" set SRDMAF_DATA=data\Final_Dataset_without_duplicate.csv
python exp_classify.py      || goto :err
python exp_srvl.py          || goto :err
python exp_sensitivity.py   || goto :err
python exp_calibration.py   || goto :err
python exp_riskscore.py     || goto :err
python exp_stats_side.py    || goto :err
python exp_reviewer.py      || goto :err
REM V3 reviewer-checklist experiments (sandbox ablation retrains from scratch, ~3-5 min; rest reuse store.pkl)
python exp_ablation_sandbox.py   || goto :err
python exp_ransomware_only.py    || goto :err
python exp_isolation_success.py  || goto :err
python exp_tier1_veto.py         || goto :err
python exp_scalefree_recalibration.py || goto :err
echo Done. Result files (results_*.csv / *.json) are in this folder.
goto :eof
:err
echo A step failed - see the message above.
exit /b 1
