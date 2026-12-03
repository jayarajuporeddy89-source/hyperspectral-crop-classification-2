Reproducibility package: spectral region contributions on GHISACONUS (journal extension)

Environment used: Python 3.12, scikit-learn 1.9.1, xgboost 3.4.1, scipy 1.18.1, scikit-posthocs, numpy, pandas, matplotlib.
Data: GHISACONUS_2008_001_speclib.csv (NASA LP DAAC). Edit DATA in code/common.py to point to your copy.

Run order (all use seed 0 and the same folds as the conference version):
  1. main_run.py <task> SVM,LR,RF,XGB   tasks: "Crop type" corn cotton soybean winter_wheat rice   -> results/main_*.csv (fold-level scores)
  2. validation.py SVM,LR 3              image-grouped CV and leave-one-AEZ-out
  3. confound.py                         date-only baselines, per-class report, balanced-weight SVM
  4. combos.py                           region combinations
  5. sizectl.py                          random subsets and sliding windows
  6. bandsel.py <task> 5,10,20,30,50     within-fold band selection (crop type used 5,10,15,20,30,50)
  7. sensors.py                          simulated Sentinel-2 / Landsat-8 band sets
  8. mlp_perm.py                         MLP baseline and grouped region permutation
  9. stats.py                            corrected resampled t-tests, Friedman/Nemenyi
 10. tables.py, figs.py                  tables.json and figures

Notes: rice is excluded from grouped validation (each scene has one stage). The 1-D CNN / transformer experiments listed as future work were not run.
Small differences (<=0.14 points, logistic regression) from the conference tables come from library versions.
