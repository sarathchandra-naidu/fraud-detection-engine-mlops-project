
import pandas as pd
import numpy as np
import json
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

from xgboost import XGBClassifier


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "artifacts" / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "isFraud"


# ==========================================
# 2. LOAD DATA
# ==========================================

print("Loading datasets...")

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

if TARGET not in train_df.columns or TARGET not in val_df.columns:
    raise ValueError("Target column missing!")

if train_df[TARGET].isna().any() or val_df[TARGET].isna().any():
    raise ValueError("Missing target values found!")

if not set(train_df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Target must be binary.")

if not set(val_df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Validation target must be binary.")


# ==========================================
# 3. SELECT SAFE FEATURES
# ==========================================

# Exclude identifiers and post-transaction leakage
EXCLUDED_COLUMNS = [
    TARGET,
    "nameOrig",
    "nameDest",
    "newbalanceOrig",
    "newbalanceDest",
    "isFlaggedFraud",
    "balance_error"
]

FEATURES = [
    col for col in train_df.columns
    if col not in EXCLUDED_COLUMNS
]

if not FEATURES:
    raise ValueError("No usable features found!")

if set(FEATURES) != set(
    col for col in val_df.columns
    if col not in EXCLUDED_COLUMNS
):
    raise ValueError("Train and validation features differ!")

# Keep exactly the same column order
val_df = val_df[FEATURES + [TARGET]]

X_train = train_df[FEATURES].copy()
y_train = train_df[TARGET].astype(int)

X_val = val_df[FEATURES].copy()
y_val = val_df[TARGET].astype(int)

print("Features:", FEATURES)


# ==========================================
# 4. IDENTIFY FEATURE TYPES
# ==========================================

CATEGORICAL_FEATURES = X_train.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

NUMERICAL_FEATURES = [
    col for col in FEATURES
    if col not in CATEGORICAL_FEATURES
]

print("Categorical:", CATEGORICAL_FEATURES)
print("Numerical:", NUMERICAL_FEATURES)


# ==========================================
# 5. CALCULATE CLASS WEIGHT
# ==========================================

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

if positive_count == 0:
    raise ValueError("No fraud examples in training data!")

scale_weight = negative_count / positive_count

print("\nClass Distribution")
print("Legitimate:", negative_count)
print("Fraud:", positive_count)
print("Scale Pos Weight:", round(scale_weight, 2))


# ==========================================
# 6. BUILD PREPROCESSING PIPELINE
# ==========================================

def create_preprocessor():

    transformers = []

    if CATEGORICAL_FEATURES:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]
        )

        transformers.append(
            ("categorical", categorical_pipeline,
             CATEGORICAL_FEATURES)
        )

    if NUMERICAL_FEATURES:
        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median"))
            ]
        )

        transformers.append(
            ("numerical", numerical_pipeline,
             NUMERICAL_FEATURES)
        )

    return ColumnTransformer(
        transformers=transformers
    )


# ==========================================
# 7. CREATE TWO XGBOOST MODELS
# ==========================================

def create_model(weight):

    classifier = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=weight,
        random_state=42,
        n_jobs=-1
    )

    return Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("classifier", classifier)
        ]
    )


# Model A: Baseline
baseline_model = create_model(1)

# Model B: Class-weighted
weighted_model = create_model(scale_weight)


# ==========================================
# 8. TRAIN BOTH MODELS
# ==========================================

print("\nTraining baseline model...")

baseline_model.fit(X_train, y_train)

print("Training weighted model...")

weighted_model.fit(X_train, y_train)

print("Both models trained!")


# ==========================================
# 9. EVALUATION FUNCTION
# ==========================================

def evaluate_model(model, X, y, model_name):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    results = {
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),

        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),

        "f1_score": float(
            f1_score(y, predictions, zero_division=0)
        ),

        "pr_auc": float(
            average_precision_score(y, probabilities)
        ),

        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),

        "confusion_matrix": confusion_matrix(
            y, predictions
        ).tolist()
    }

    print(f"\n========== {model_name} ==========")

    for key, value in results.items():
        print(key, ":", value)

    return results


# ==========================================
# 10. COMPARE PERFORMANCE
# ==========================================

baseline_results = evaluate_model(
    baseline_model,
    X_val,
    y_val,
    "BASELINE MODEL"
)

weighted_results = evaluate_model(
    weighted_model,
    X_val,
    y_val,
    "WEIGHTED MODEL"
)


# ==========================================
# 11. SAVE WEIGHTED MODEL
# ==========================================

joblib.dump(
    weighted_model,
    MODEL_DIR / "weighted_xgb.joblib"
)

joblib.dump(
    baseline_model,
    MODEL_DIR / "baseline_xgb_comparison.joblib"
)


# ==========================================
# 12. SAVE COMPARISON REPORT
# ==========================================

report = {
    "scale_pos_weight": float(scale_weight),
    "baseline": baseline_results,
    "weighted": weighted_results
}

with open(
    REPORT_DIR / "imbalance_comparison.json",
    "w"
) as file:

    json.dump(report, file, indent=4)


print("\n================================")
print("IMBALANCE EXPERIMENT COMPLETED")
print("Models and reports saved!")
print("================================")
