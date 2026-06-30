<!-- HERO & TOP BADGES -->
<div align="center">
  <h1>Nutrition Health Survey — Age Prediction</h1>
  <p><em>Binary classification pipeline for predicting <strong>Adult (0)</strong> vs <strong>Senior (1)</strong> from survey and biomarker features.</em></p>

  <!-- Top badges (repository highlights) -->
  <p>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.8%2B-blue.svg" alt="Python"></a>
    <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-0.24%2B-important.svg" alt="scikit-learn"></a>
    <a href="https://xgboost.ai/"><img src="https://img.shields.io/badge/XGBoost-1.0%2B-yellowgreen.svg" alt="XGBoost"></a>
    <a href="https://lightgbm.readthedocs.io/"><img src="https://img.shields.io/badge/LightGBM-3.0%2B-brightgreen.svg" alt="LightGBM"></a>
  </p>

</div>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Project Highlights](#project-highlights)
- [Architecture](#architecture)
- [Technologies & Skills Demonstrated](#technologies--skills-demonstrated)
- [Model Details & Rationale](#model-details--rationale)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Results](#results)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Project Overview

This repository contains a concise, production-oriented ML pipeline implemented in `age_group_classifier.py`. It performs a binary classification task to label survey respondents as `Adult (0)` or `Senior (1)` using a small set of clinical and questionnaire features.

Key constraints and notes:
- Designed for small, imbalanced tabular data (the script documents ~1,952 rows after target NaN drops).
- Metric focus: binary F1-score with `Senior` as the positive class.

---

## Project Highlights

- End-to-end pipeline: data loading, cleaning, imputation, scaling, CV training, ensembling, threshold optimisation, and submission generation.
- Two imbalance strategies explored per model: class-weighting and SMOTE oversampling.
- Models trained: Random Forest, XGBoost, LightGBM (each on both strategies), producing six ensemble members.
- OOF (out-of-fold) probability accumulation and OOF-based threshold sweep ensure no leakage during threshold selection.

---

## Architecture

```mermaid
flowchart TD
  A[Raw Dataset] --> B[Drop NaN targets]
  B --> C[Feature Matrix]
  C --> D[KNNImputer]
  D --> E[StandardScaler]
  E --> F[Stratified K-Fold CV]
  F --> G1[Train RF/XGB/LGBM (class-weight)]
  F --> G2[SMOTE -> Train RF/XGB/LGBM (SMOTE)]
  G1 --> H[OOF probas & test probas]
  G2 --> H
  H --> I[Ensemble (weighted average)]
  I --> J[Threshold Optimization (OOF sweep)]
  J --> K[Test predictions]
  K --> L[Write submission.csv]
```

---

## Technologies & Skills Demonstrated

| Technology | Role |
|---|---|
| Python | Scripting & orchestration |
| pandas / NumPy | Data handling |
| scikit-learn | KNNImputer, StandardScaler, StratifiedKFold, RandomForest, metrics |
| XGBoost | Gradient boosting implementation |
| LightGBM | Gradient boosting implementation (leaf-wise) |
| imbalanced-learn (SMOTE) | Oversampling minority class |

Skills:
- Imbalanced classification strategies (class_weight vs SMOTE)
- Cross-validation with OOF probability accumulation
- Probability ensembling and threshold tuning for F1 optimisation
- Practical preprocessing: KNN imputation + scaling inside CV to avoid leakage

---

## Model Details & Rationale

- Random Forest: `n_estimators=500`, `max_depth=6`, `min_samples_leaf=3`. Two variants: `class_weight='balanced'` and SMOTE-trained (no class_weight).
- XGBoost: `n_estimators=400`, `max_depth=3`, `learning_rate=0.05`, `scale_pos_weight` computed from the training class ratio; includes L1/L2 regularisation.
- LightGBM: `n_estimators=400`, `max_depth=4`, `num_leaves=15` to diversify model biases.

Why `KNNImputer`?
- Preserves local multivariate structure in small tabular datasets and was chosen in this pipeline over simple mean/median imputers. It is fit on each training fold to prevent leakage.

Why `SMOTE`?
- SMOTE synthesizes minority-class examples in the feature space; applied only to training folds (after imputation & scaling) to rebalance classes.

Why ensemble and threshold optimisation?
- Averaging probabilities from different model families and imbalance strategies reduces variance and improves robustness. The threshold sweep on OOF probabilities optimises the F1 metric directly rather than assuming a default 0.5 cutoff.

---

## Installation

Quick setup (recommended):

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install pandas numpy scikit-learn xgboost lightgbm imbalanced-learn
```

Optional: create `requirements.txt` from the environment for reproducibility.

---

## How to Run

1. Put the dataset files at the repository root:

- `Train_dataset.csv`
- `Test_dataset.csv`
- `Sample_submission.csv`

2. Edit configuration in the top of `age_group_classifier.py` if needed (paths and `OUTPUT_PATH`).

3. Run the pipeline:

```bash
python age_group_classifier.py
```

Note: The script will print per-fold validation F1-scores, OOF ensemble metrics, and save the final submission CSV to the `OUTPUT_PATH` specified in the script.

---

## Repository Structure

```
.
├── .git/
├── README.md
├── age_group_classifier.py    # Main training & inference script
└── submission.csv             # Example/placeholder submission produced by the script
```

---

## Dataset

Expected local files (not included in this repo):

- `Train_dataset.csv` — training set with `age_group` target column (values `Adult` / `Senior`).
- `Test_dataset.csv` — test set for which predictions are required.
- `Sample_submission.csv` — sample submission used to validate output shape.

This repository intentionally does not include external download links. Provide datasets locally following the required filenames or update `age_group_classifier.py` paths.

---

## Results

- The script prints per-fold validation F1-scores and performs an OOF-based threshold search. The script reports OOF ensemble metrics computed on the provided splits.
- The final artifact is a CSV file of predicted binary labels suitable for submission.

---

## Future Improvements

- Systematic hyperparameter tuning (Optuna / Bayesian optimization)
- Try CatBoost for native categorical handling
- SHAP explainability for feature-level insights
- Add Dockerfile, CI checks, and MLflow experiment tracking for reproducibility

---

## Author

Anany Tripathi — https://github.com/itsananytripathi

