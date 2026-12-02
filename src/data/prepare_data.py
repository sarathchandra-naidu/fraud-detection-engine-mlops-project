
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# ----------------------------------------
# 1. Project paths
# ----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------
# 2. Load dataset
# ----------------------------------------

print("Loading engineered dataset...")

df = pd.read_csv(INPUT_PATH, low_memory=False)

print("Original dataset shape:", df.shape)


# ----------------------------------------
# 3. Validate target and source columns
# ----------------------------------------

TARGET = "isFraud"

SOURCE_FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

missing_columns = [
    col for col in SOURCE_FEATURES + [TARGET]
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[TARGET].isna().any():
    raise ValueError("Target contains missing values!")

if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1!")

if df[SOURCE_FEATURES].isna().any().any():
    raise ValueError("Source features contain missing values!")


# ----------------------------------------
# 4. Feature Engineering
# ----------------------------------------

print("\nCreating engineered features...")

# Identify transfer transactions
df["isTransfer"] = (
    df["type"] == "TRANSFER"
).astype("int8")

# Identify cash-out transactions
df["isCashOut"] = (
    df["type"] == "CASH_OUT"
).astype("int8")

# Transaction amount relative to sender's old balance
df["amountToOrigBalance"] = (
    df["amount"] / (df["oldbalanceOrg"] + 1)
)

# Transaction amount relative to receiver's old balance
df["amountToDestBalance"] = (
    df["amount"] / (df["oldbalanceDest"] + 1)
)

# Check whether sender had sufficient balance
df["origBalanceAvailable"] = (
    df["oldbalanceOrg"] >= df["amount"]
).astype("int8")


# ----------------------------------------
# 5. Select final features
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

df = df[FEATURES + [TARGET]].copy()

# Ensure categorical data has a consistent type
df["type"] = df["type"].astype(str)

# Check for invalid numerical values
if not df[FEATURES].select_dtypes(
    include="number"
).apply(lambda col: col.map(lambda x: pd.notna(x) and abs(x) != float("inf"))).all().all():
    raise ValueError("Invalid numerical values found in features!")

print("\nFeature engineering completed!")
print("Total features:", len(FEATURES))
print("Features:", FEATURES)


# ----------------------------------------
# 6. Separate features and target
# ----------------------------------------

X = df[FEATURES].copy()
y = df[TARGET].astype("int8").copy()


# ----------------------------------------
# 7. Train / Validation / Test split
# ----------------------------------------

print("\nSplitting dataset...")

# 70% training, 30% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Divide remaining 30% equally
# 15% validation, 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


# ----------------------------------------
# 8. Reconstruct datasets
# ----------------------------------------

train_df = X_train.copy()
train_df[TARGET] = y_train

val_df = X_val.copy()
val_df[TARGET] = y_val

test_df = X_test.copy()
test_df[TARGET] = y_test


# ----------------------------------------
# 9. Verify feature schema
# ----------------------------------------

EXPECTED_COLUMNS = FEATURES + [TARGET]

for name, data in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:

    if list(data.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"{name} dataset has incorrect columns!"
        )

    if data[TARGET].nunique() != 2:
        raise ValueError(
            f"{name} dataset does not contain both classes!"
        )


# ----------------------------------------
# 10. Save datasets
# ----------------------------------------

print("\nSaving datasets...")

train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

val_df.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)


# ----------------------------------------
# 11. Final preparation report
# ----------------------------------------

print("\n========== DATA PREPARATION REPORT ==========")

for name, data in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:

    print(f"\n{name}")
    print("Shape:", data.shape)
    print("Fraud transactions:", int(data[TARGET].sum()))
    print(
        "Fraud percentage:",
        round(data[TARGET].mean() * 100, 4),
        "%"
    )

print("\nFinal feature columns:")
print(FEATURES)

print("\nAll datasets saved successfully!")
