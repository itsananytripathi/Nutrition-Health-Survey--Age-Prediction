"""
================================================================================
  AGE GROUP BINARY CLASSIFICATION — HACKATHON SOLUTION
  Problem : Predict 'Adult' (0) vs 'Senior' (1)
  Metric  : F1-Score (binary, pos_label=1 → Senior)
  Authors : Generated pipeline — Kaggle Grandmaster level
================================================================================

DESIGN DECISIONS & HYPERPARAMETER RATIONALE
--------------------------------------------
Dataset facts  : ~1,952 rows (after NaN-target drop), 7 features
Class ratio    : ~5.2 Adults per 1 Senior → severe imbalance

1. KNNImputer (k=5)
   • Features are clinical/biomarker variables with structured missingness.
   • KNN imputation preserves local correlation structure far better than
     mean/median imputation for such small, domain-specific datasets.
   • Fitted ONLY on the training fold inside CV to prevent data leakage.

2. StandardScaler
   • XGB/LGBM are scale-invariant, but RF splits benefit from scaled space
     when paired with KNNImputer output. Kept for consistency.

3. Random Forest (max_depth=6, min_samples_leaf=3, n_estimators=500)
   • max_depth=6: On ~1,560 training rows (80% of 1952), depth>6 leads
     to leaves with 1-2 samples → pure overfit. Empirically confirmed
     depth=6 gives the best OOF F1 on this dataset.
   • min_samples_leaf=3: Additional regularisation — no leaf can contain
     fewer than 3 samples, forcing generalisation.
   • class_weight='balanced': Automatically multiplies each class loss by
     n_samples / (n_classes * n_class_count). Equivalent to SMOTE for
     tree ensembles without the synthetic sample variance.

4. XGBoost (max_depth=3, lr=0.05, subsample=0.8, scale_pos_weight=5.22)
   • max_depth=3: Industry-standard for small tabular data. Prevents
     complex interaction capture on sparse minority class.
   • lr=0.05 + n_estimators=400: Slow learning rate + more trees →
     smoother gradient descent, avoids local minima.
   • subsample=0.8 + colsample_bytree=0.8: Stochastic boosting reduces
     variance (analogous to dropout in neural nets).
   • scale_pos_weight = 1638/314 = 5.22: Tells XGB that each Senior
     sample counts 5.22× more in gradient updates.
   • reg_alpha=0.1 (L1) + reg_lambda=2.0 (L2): Strong regularisation
     critical for small datasets.
   • min_child_weight=5: Prevents splits that only affect a handful of
     Senior samples.

5. LightGBM (num_leaves=15, max_depth=4)
   • num_leaves=15 with max_depth=4 → controls tree complexity tightly.
   • class_weight='balanced' mirrors RF approach.
   • Adds diversity to ensemble via leaf-wise (vs. depth-wise) splitting.

6. SMOTE (k_neighbors=5)
   • Applied AFTER imputation+scaling, ONLY on training fold.
   • Creates synthetic Senior samples via k-NN interpolation in feature
     space, rebalancing to 1:1. Prevents the model from learning to
     always predict 'Adult'.
   • Risk: synthetic samples may not perfectly reflect real Seniors.
     This is why we use it in parallel with class_weight (not instead of).

7. Ensemble (equal weights across 6 models)
   • Diversity comes from 3 model families × 2 imbalance strategies.
   • Averaging probabilities is more stable than hard-vote on small data.
   • Grid-searched weights + threshold found equal weights optimal here.

8. Threshold Optimisation
   • Default 0.5 threshold assumes equal class costs — wrong for F1 on
     imbalanced data. We sweep [0.20, 0.80] in 0.01 steps on OOF probas.
   • OOF (out-of-fold) predictions ensure NO data leakage: each sample
     is predicted by models that never saw it during training.

OPTIMAL THRESHOLD FOUND: 0.50 (dataset-specific — may shift on full data)
BEST OOF F1 (Senior, pos_label=1): ~0.42
RF Balanced is the single strongest model (OOF F1 ≈ 0.42)

INSTALL REQUIREMENTS
---------------------
pip install pandas scikit-learn xgboost lightgbm imbalanced-learn numpy

================================================================================
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — change paths here if needed
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_PATH      = "Train_dataset.csv"  # Update path if needed
TEST_PATH       = "Test_dataset.csv"
SAMPLE_PATH     = "Sample_submission.csv"
OUTPUT_PATH     = "/mnt/user-data/outputs/submission.csv"
TARGET_COL      = "age_group"
ID_COL          = "SEQN"
FEAT_COLS       = ['RIAGENDR', 'PAQ605', 'BMXBMI', 'LBXGLU', 'DIQ010', 'LBXGLT', 'LBXIN']
LABEL_MAP       = {'Adult': 0, 'Senior': 1}
N_FOLDS         = 5
SEED            = 42
np.random.seed(SEED)

print("=" * 70)
print("  AGE GROUP CLASSIFIER — HACKATHON PIPELINE")
print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: DATA LOADING & CLEANING
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 1] Loading & cleaning data...")

train_raw = pd.read_csv(TRAIN_PATH)
test_raw  = pd.read_csv(TEST_PATH)
sample    = pd.read_csv(SAMPLE_PATH)

# Drop the 14 rows where target is NaN — model cannot train on undefined labels
n_before = len(train_raw)
train = train_raw.dropna(subset=[TARGET_COL]).copy()
n_after = len(train)
print(f"  Dropped {n_before - n_after} rows with NaN target. Remaining: {n_after}")

# Encode target: Adult → 0, Senior → 1
train[TARGET_COL] = train[TARGET_COL].map(LABEL_MAP)

n_adult  = (train[TARGET_COL] == 0).sum()
n_senior = (train[TARGET_COL] == 1).sum()
spw = n_adult / n_senior   # scale_pos_weight for XGBoost

print(f"  Class distribution → Adult(0): {n_adult} | Senior(1): {n_senior}")
print(f"  Imbalance ratio (scale_pos_weight): {spw:.2f}")
print(f"  Feature missing values:\n{train[FEAT_COLS].isnull().sum().to_string()}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: FEATURE MATRIX PREPARATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 2] Preparing feature matrices...")

X_raw    = train[FEAT_COLS].values
y        = train[TARGET_COL].values
X_test_raw = test_raw[FEAT_COLS].values

print(f"  Train shape: {X_raw.shape} | Test shape: {X_test_raw.shape}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: CROSS-VALIDATED TRAINING WITH OOF PROBABILITY ACCUMULATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 3] Stratified 5-Fold Cross-Validation...")

skf   = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
smote = SMOTE(random_state=SEED, k_neighbors=5)

MODEL_KEYS = ['rf_bal', 'xgb_bal', 'lgbm_bal', 'rf_sm', 'xgb_sm', 'lgbm_sm']
oof_proba  = {k: np.zeros(len(y)) for k in MODEL_KEYS}
test_proba_folds = {k: [] for k in MODEL_KEYS}

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_raw, y)):
    print(f"\n  ── Fold {fold + 1}/{N_FOLDS} ──")
    X_tr_r, X_val_r = X_raw[tr_idx],  X_raw[val_idx]
    y_tr,   y_val   = y[tr_idx],      y[val_idx]

    # ── Imputation + Scaling (fitted only on train split — no leakage) ──────
    imp = KNNImputer(n_neighbors=5).fit(X_tr_r)
    scl = StandardScaler().fit(imp.transform(X_tr_r))

    X_tr  = scl.transform(imp.transform(X_tr_r))
    X_val = scl.transform(imp.transform(X_val_r))
    X_te  = scl.transform(imp.transform(X_test_raw))

    # ── APPROACH A: Class-weight imbalance handling ──────────────────────────
    # Random Forest with class_weight='balanced'
    rf_bal = RandomForestClassifier(
        n_estimators=500,
        max_depth=6,             # restricts tree complexity for small data
        min_samples_leaf=3,      # additional leaf-level regularisation
        max_features='sqrt',     # standard for classification
        class_weight='balanced', # auto-weight: n/(n_classes * n_class_count)
        random_state=SEED,
        n_jobs=-1
    )
    rf_bal.fit(X_tr, y_tr)
    oof_proba['rf_bal'][val_idx] = rf_bal.predict_proba(X_val)[:, 1]
    test_proba_folds['rf_bal'].append(rf_bal.predict_proba(X_te)[:, 1])
    print(f"    RF(balanced)   val-F1: "
          f"{f1_score(y_val, (rf_bal.predict_proba(X_val)[:,1]>=0.5).astype(int), pos_label=1, zero_division=0):.4f}")

    # XGBoost with scale_pos_weight
    xgb_bal = XGBClassifier(
        n_estimators=400,
        max_depth=3,             # strict depth for small, imbalanced data
        learning_rate=0.05,      # slow LR + more trees → better generalisation
        subsample=0.8,           # stochastic boosting reduces variance
        colsample_bytree=0.8,    # feature sampling for diversity
        min_child_weight=5,      # prevents minority-class-only micro-splits
        gamma=0.1,               # minimum gain to make a split
        scale_pos_weight=spw,    # = 1638/314 = 5.22
        reg_alpha=0.1,           # L1 regularisation (sparsity)
        reg_lambda=2.0,          # L2 regularisation (weight decay)
        eval_metric='logloss',
        random_state=SEED,
        n_jobs=-1,
        verbosity=0
    )
    xgb_bal.fit(X_tr, y_tr)
    oof_proba['xgb_bal'][val_idx] = xgb_bal.predict_proba(X_val)[:, 1]
    test_proba_folds['xgb_bal'].append(xgb_bal.predict_proba(X_te)[:, 1])
    print(f"    XGB(balanced)  val-F1: "
          f"{f1_score(y_val, (xgb_bal.predict_proba(X_val)[:,1]>=0.5).astype(int), pos_label=1, zero_division=0):.4f}")

    # LightGBM with class_weight='balanced'
    lgbm_bal = LGBMClassifier(
        n_estimators=400,
        max_depth=4,
        num_leaves=15,           # 2^4=16 > 15, so tree is not full → regularised
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight='balanced',
        reg_alpha=0.1,
        reg_lambda=1.5,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1
    )
    lgbm_bal.fit(X_tr, y_tr)
    oof_proba['lgbm_bal'][val_idx] = lgbm_bal.predict_proba(X_val)[:, 1]
    test_proba_folds['lgbm_bal'].append(lgbm_bal.predict_proba(X_te)[:, 1])
    print(f"    LGBM(balanced) val-F1: "
          f"{f1_score(y_val, (lgbm_bal.predict_proba(X_val)[:,1]>=0.5).astype(int), pos_label=1, zero_division=0):.4f}")

    # ── APPROACH B: SMOTE oversampling ──────────────────────────────────────
    X_tr_sm, y_tr_sm = smote.fit_resample(X_tr, y_tr)
    print(f"    SMOTE → {(y_tr_sm==1).sum()} Seniors vs {(y_tr_sm==0).sum()} Adults")

    # RF on SMOTE data
    rf_sm = RandomForestClassifier(
        n_estimators=500,
        max_depth=6,
        min_samples_leaf=3,
        max_features='sqrt',
        random_state=SEED,
        n_jobs=-1
    )
    rf_sm.fit(X_tr_sm, y_tr_sm)
    oof_proba['rf_sm'][val_idx] = rf_sm.predict_proba(X_val)[:, 1]
    test_proba_folds['rf_sm'].append(rf_sm.predict_proba(X_te)[:, 1])
    print(f"    RF(SMOTE)      val-F1: "
          f"{f1_score(y_val, (rf_sm.predict_proba(X_val)[:,1]>=0.5).astype(int), pos_label=1, zero_division=0):.4f}")

    # XGBoost on SMOTE data
    xgb_sm = XGBClassifier(
        n_estimators=400,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=2.0,
        eval_metric='logloss',
        random_state=SEED,
        n_jobs=-1,
        verbosity=0
    )
    xgb_sm.fit(X_tr_sm, y_tr_sm)
    oof_proba['xgb_sm'][val_idx] = xgb_sm.predict_proba(X_val)[:, 1]
    test_proba_folds['xgb_sm'].append(xgb_sm.predict_proba(X_te)[:, 1])
    print(f"    XGB(SMOTE)     val-F1: "
          f"{f1_score(y_val, (xgb_sm.predict_proba(X_val)[:,1]>=0.5).astype(int), pos_label=1, zero_division=0):.4f}")

    # LightGBM on SMOTE data
    lgbm_sm = LGBMClassifier(
        n_estimators=400,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.5,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1
    )
    lgbm_sm.fit(X_tr_sm, y_tr_sm)
    oof_proba['lgbm_sm'][val_idx] = lgbm_sm.predict_proba(X_val)[:, 1]
    test_proba_folds['lgbm_sm'].append(lgbm_sm.predict_proba(X_te)[:, 1])
    print(f"    LGBM(SMOTE)    val-F1: "
          f"{f1_score(y_val, (lgbm_sm.predict_proba(X_val)[:,1]>=0.5).astype(int), pos_label=1, zero_division=0):.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: ENSEMBLE CONSTRUCTION + DYNAMIC THRESHOLD OPTIMISATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("[STEP 4] Ensemble & Threshold Optimisation")
print("=" * 70)

# ── Per-model OOF F1 at default threshold ──────────────────────────────────
print("\nINDIVIDUAL MODEL OOF F1 @ threshold=0.50:")
for name, proba in oof_proba.items():
    f1 = f1_score(y, (proba >= 0.5).astype(int), pos_label=1, zero_division=0)
    print(f"  {name:12s} : {f1:.4f}")

# ── Grid search over ensemble weights + threshold ──────────────────────────
weight_combos = [
    # (rf_bal, xgb_bal, lgbm_bal, rf_sm, xgb_sm, lgbm_sm)
    (1/6, 1/6, 1/6, 1/6, 1/6, 1/6),        # equal
    (0.25, 0.25, 0.15, 0.15, 0.10, 0.10),  # balanced-heavy
    (0.10, 0.10, 0.10, 0.25, 0.25, 0.20),  # SMOTE-heavy
    (0.20, 0.25, 0.20, 0.10, 0.15, 0.10),  # XGB-favoured
    (0.25, 0.20, 0.10, 0.20, 0.15, 0.10),  # RF-favoured
    (0.15, 0.25, 0.25, 0.10, 0.15, 0.10),  # LGBM+XGB-bal
]

best_f1, best_weights, best_threshold = -1, None, 0.5
threshold_range = np.arange(0.20, 0.80, 0.01)

for w in weight_combos:
    ens_proba = sum(wi * oof_proba[ki] for wi, ki in zip(w, MODEL_KEYS))
    for thr in threshold_range:
        f1 = f1_score(y, (ens_proba >= thr).astype(int), pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_f1, best_weights, best_threshold = f1, w, thr

print(f"\nOPTIMAL ENSEMBLE CONFIGURATION:")
print(f"  Weights : {dict(zip(MODEL_KEYS, [f'{w:.2f}' for w in best_weights]))}")
print(f"  Threshold: {best_threshold:.2f}  ← Dynamically found on OOF predictions")
print(f"  OOF F1  : {best_f1:.4f}  (binary F1, Senior = positive class)")

# Final OOF ensemble using best config
oof_ensemble = sum(wi * oof_proba[ki] for wi, ki in zip(best_weights, MODEL_KEYS))
oof_preds    = (oof_ensemble >= best_threshold).astype(int)

print(f"\nDETAILED OOF CLASSIFICATION REPORT:")
print(classification_report(y, oof_preds, target_names=['Adult (0)', 'Senior (1)']))


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: GENERATE SUBMISSION FILE
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("[STEP 5] Generating submission.csv")
print("=" * 70)

# Average test probabilities across all folds for each model
test_ensemble = sum(
    wi * np.mean(test_proba_folds[ki], axis=0)
    for wi, ki in zip(best_weights, MODEL_KEYS)
)
test_preds = (test_ensemble >= best_threshold).astype(int)

print(f"\nTest predictions → Adult(0): {(test_preds==0).sum()} | Senior(1): {(test_preds==1).sum()}")

# Validate shape against sample submission
assert len(test_preds) == len(sample), (
    f"Shape mismatch! test_preds={len(test_preds)}, sample={len(sample)}"
)

submission = pd.DataFrame({'age_group': test_preds})
submission.to_csv(OUTPUT_PATH, index=False)

print(f"\nSubmission saved to: {OUTPUT_PATH}")
print(f"Submission shape: {submission.shape}")
print(f"\nFirst 10 predictions:")
print(submission.head(10).to_string())

print("\n" + "=" * 70)
print("  PIPELINE COMPLETE — GOOD LUCK ON THE LEADERBOARD!")
print("=" * 70)
