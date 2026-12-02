
import pandas as pd
import json
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

from xgboost import XGBClassifier


# ----------------------------------------
# 1. Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "artifacts" / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------
# 2. Load prepared datasets
# ----------------------------------------

print("Loading datasets...")

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

TARGET = "isFraud"

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_val = val_df.drop(columns=[TARGET])
y_val = val_df[TARGET]


# ----------------------------------------
# 3. Validate features
# ----------------------------------------

FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isTransfer",
    "isCashOut",
    "amountToOrigBalance",
    "amountToDestBalance",
    "origBalanceAvailable"
]
print("\nExpected features:")
print(FEATURES)

print("\nActual training features:")
print(X_train.columns.tolist())

print("\nActual validation features:")
print(X_val.columns.tolist())

print("\nTraining dataset shape:", train_df.shape)
print("Validation dataset shape:", val_df.shape)

if list(X_val.columns) != FEATURES:
    raise ValueError(
        "Validation feature columns do not match expected features."
    )

if y_train.nunique() != 2:
    raise ValueError("Training data must contain both classes.")

if y_val.nunique() != 2:
    raise ValueError("Validation data must contain both classes.")


# ----------------------------------------
# 4. Define preprocessing
# ----------------------------------------

CATEGORICAL_FEATURES = ["type"]

NUMERICAL_FEATURES = [
    col for col in FEATURES
    if col not in CATEGORICAL_FEATURES
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_FEATURES
        ),
        (
            "numerical",
            "passthrough",
            NUMERICAL_FEATURES
        )
    ]
)


# ----------------------------------------
# 5. Create baseline XGBoost model
# ----------------------------------------

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)


# ----------------------------------------
# 6. Build complete ML pipeline
# ----------------------------------------

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", xgb_model)
    ]
)


# ----------------------------------------
# 7. Train model
# ----------------------------------------

print("\nTraining baseline XGBoost model...")

model_pipeline.fit(X_train, y_train)

print("Training completed!")


# ----------------------------------------
# 8. Predict validation data
# ----------------------------------------

print("\nEvaluating validation dataset...")

y_prob = model_pipeline.predict_proba(X_val)[:, 1]

# Default classification threshold
y_pred = (y_prob >= 0.5).astype(int)


# ----------------------------------------
# 9. Calculate metrics
# ----------------------------------------

metrics = {
    "precision": float(
        precision_score(y_val, y_pred, zero_division=0)
    ),
    "recall": float(
        recall_score(y_val, y_pred, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_val, y_pred, zero_division=0)
    ),
    "pr_auc": float(
        average_precision_score(y_val, y_prob)
    ),
    "roc_auc": float(
        roc_auc_score(y_val, y_prob)
    )
}

print("\n========== BASELINE RESULTS ==========")

for name, value in metrics.items():
    print(f"{name}: {value:.6f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))


# ----------------------------------------
# 10. Save model
# ----------------------------------------

MODEL_PATH = MODEL_DIR / "baseline_xgb.joblib"

joblib.dump(model_pipeline, MODEL_PATH)


# ----------------------------------------
# 11. Save metrics
# ----------------------------------------

with open(
    REPORT_DIR / "baseline_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)


print("\nModel saved:", MODEL_PATH)
print("Metrics saved successfully!")
