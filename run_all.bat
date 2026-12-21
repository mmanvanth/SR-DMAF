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
echo Done. Result files (results_*.csv / *.json) are in this folder.
goto :eof
:err
echo A step failed - see the message above.
