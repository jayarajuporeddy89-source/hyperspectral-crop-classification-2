# Hyperspectral Crop Classification Using Machine Learning

## 1. Research Overview

This repository contains the implementation and experimental code for the research paper:

**An Experimental Evaluation of Spectral Region Contributions for Multi-Crop Classification Using Hyperspectral Data and Machine Learning**

The study investigates the contribution of different hyperspectral spectral regions to crop classification and growth-stage classification using machine learning algorithms.

## 2. Dataset

The experiments use the **USGS GHISACONUS Hyperspectral Spectral Library**.

The dataset contains 6,988 hyperspectral spectra belonging to five crop types:

- Corn
- Cotton
- Rice
- Soybean
- Winter Wheat

The spectral data consists of 131 reflectance bands covering approximately 437–2345 nm.

## 3. Spectral Regions

The study evaluates the following spectral regions:

| Spectral Region | Wavelength Range | Number of Bands |
|---|---|---:|
| VIS | 470–750 nm | 27 |
| NIR | 750–1200 nm | 34 |
| SWIR | 1200–2345 nm | 66 |
| Full Spectrum | 437–2345 nm | 131 |

## 4. Machine Learning Algorithms

The following machine learning algorithms are evaluated:

1. Logistic Regression (LR)
2. Random Forest (RF)
3. Support Vector Machine (SVM)
4. Extreme Gradient Boosting (XGBoost)

## 5. Experimental Methodology

The experimental study includes:

- Hyperspectral data preprocessing
- Spectral region extraction
- Crop-type classification
- Crop growth-stage classification
- Machine learning model training
- Performance evaluation using stratified 5-fold cross-validation

## 6. Evaluation Metrics

The models are evaluated using:

- Classification Accuracy
- Macro F1-score

## 7. Software Requirements

The implementation uses Python and machine learning libraries.

The exact package versions and installation instructions should be specified in the requirements file.

## 8. Repository Structure

This repository contains the Python implementation, experimental notebooks, supporting files, and results associated with the study.

Refer to the individual source files and notebooks for the corresponding experimental procedures.

## 9. How to Run

1. Clone or download this repository.
2. Install the required Python packages.
3. Open the relevant Jupyter Notebook or Python script.
4. Configure the dataset path.
5. Execute the preprocessing, training, and evaluation steps.

Refer to the individual files for their specific execution instructions.

## 10. Authors

**Poreddy Jayaraju**  
Department of Computer Science and Engineering, IIIT Dharwad, India

**Dr. Sunil C.K.**

## 11. Citation

If you use this implementation in your research, please cite the associated research publication.

The complete publication details will be added after journal publication.

## 12. Code Availability

The source code is made available through this GitHub repository to support research transparency and reproducibility.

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

