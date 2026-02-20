"""
Data Preparation for Data.csv
- Cleaning: fix typos, strip whitespace, normalize categoricals
- Imputation: fill missing numeric with column mean, categorical with mode
- Feature engineering: create meaningful derived features
- Transform: encode categoricals, scale numerics, train/test split for modeling
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Paths
DATA_PATH = "data/Data.csv"
OUTPUT_DIR = "data/Data_prepared"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Categorical columns (for encoding and metadata)
CATEGORICAL_COLUMNS = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "ProductPitched",
    "MaritalStatus",
    "Designation",
]

# Numeric columns (original, before feature engineering)
NUMERIC_COLUMNS = [
    "Age",
    "CityTier",
    "DurationOfPitch",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome",
]

TARGET_COLUMN = "ProdTaken"


def load_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean data: fix typos, strip whitespace, normalize."""
    df = df.copy()

    # Fix known typo in Gender
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].astype(str).str.strip().replace("Fe Male", "Female")

    # Normalize MaritalStatus: Unmarried = Divorced
    if "MaritalStatus" in df.columns:
        df["MaritalStatus"] = df["MaritalStatus"].astype(str).str.strip().replace("Unmarried", "Divorced")

    # Strip whitespace in all object/string columns
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip()
        # Treat empty string or 'nan' as missing
        df[col] = df[col].replace(["", "nan", "NaN"], np.nan)

    # Coerce numeric columns (so that blanks become NaN and can be imputed)
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing numeric with column mean, categorical with mode."""
    df = df.copy()

    for col in df.columns:
        if col == TARGET_COLUMN:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].isna().any():
                fill_val = df[col].mean()
                df[col] = df[col].fillna(fill_val)
        else:
            if df[col].isna().any():
                mode_val = df[col].mode()
                fill_val = mode_val.iloc[0] if len(mode_val) else "Unknown"
                df[col] = df[col].fillna(fill_val)

    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Create meaningful derived features."""
    df = df.copy()

    # Family size: persons visiting + children (approximate household engagement)
    df["FamilySize"] = (
        df["NumberOfPersonVisiting"].fillna(0) + df["NumberOfChildrenVisiting"].fillna(0)
    ).clip(lower=1)

    # Engagement score: followups + satisfaction (higher = more engaged)
    df["EngagementScore"] = (
        df["NumberOfFollowups"].fillna(0) + df["PitchSatisfactionScore"].fillna(0)
    )

    # Income per person (monthly income / family size)
    df["IncomePerPerson"] = np.where(
        df["FamilySize"] > 0,
        df["MonthlyIncome"] / df["FamilySize"],
        df["MonthlyIncome"],
    )

    # Trips above median (binary: high travel frequency)
    trips_median = df["NumberOfTrips"].median()
    df["TripsAboveMedian"] = (df["NumberOfTrips"] > trips_median).astype(int)

    # Satisfaction–star alignment: |PitchSatisfactionScore - PreferredPropertyStar|
    # Low value = customer satisfaction aligns with property preference
    df["SatisfactionStarAlignment"] = (
        df["PitchSatisfactionScore"] - df["PreferredPropertyStar"]
    ).abs()

    # Travel readiness: passport + number of trips (proxy for travel experience)
    df["TravelReadiness"] = (
        df["Passport"].fillna(0).astype(int) + df["NumberOfTrips"].fillna(0)
    )

    # Age groups (bins for lifecycle segment)
    bins = [0, 25, 35, 45, 55, 65, 120]
    labels = ["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]
    df["AgeGroup"] = pd.cut(
        df["Age"].fillna(df["Age"].median()),
        bins=bins,
        labels=labels,
        include_lowest=True,
    ).astype(str)

    return df


def transform_for_modeling(df: pd.DataFrame):
    """
    Encode categoricals (one-hot), keep numeric + engineered features.
    Returns (X_df, feature_columns, categorical_columns_used).
    """
    # Columns to use as features (exclude target)
    exclude = [TARGET_COLUMN]
    feature_df = df.drop(columns=[c for c in exclude if c in df.columns])

    # One-hot encode categoricals (drop_first to avoid multicollinearity)
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in feature_df.columns]
    # AgeGroup is engineered categorical
    if "AgeGroup" in feature_df.columns:
        cat_cols = cat_cols + ["AgeGroup"]

    feature_df = pd.get_dummies(feature_df, columns=cat_cols, drop_first=True)

    feature_columns = feature_df.columns.tolist()
    return feature_df, feature_columns, cat_cols


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"  Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    print("Cleaning...")
    df = load_and_clean(df)
    missing_before = df.isna().sum().sum()
    print(f"  Missing values after clean: {missing_before}")

    print("Imputing missing (numeric=mean, categorical=mode)...")
    df = impute_missing(df)
    print(f"  Missing after impute: {df.isna().sum().sum()}")

    print("Feature engineering...")
    df = feature_engineering(df)
    extra_cols = [
        "FamilySize",
        "EngagementScore",
        "IncomePerPerson",
        "TripsAboveMedian",
        "SatisfactionStarAlignment",
        "TravelReadiness",
        "AgeGroup",
    ]
    print(f"  Added: {extra_cols}")

    # Save full prepared CSV (for inspection)
    prepared_path = os.path.join(OUTPUT_DIR, "Data_prepared.csv")
    df.to_csv(prepared_path, index=False)
    print(f"  Saved: {prepared_path}")

    # Transform for modeling
    print("Transforming for modeling (encode + scale)...")
    X_df, feature_columns, cat_used = transform_for_modeling(df)
    y = df[TARGET_COLUMN].values

    # Train/test split (stratify on target)
    X_train, X_test, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save splits as CSV (readable) and NPY (for fast loading)
    train_df = pd.DataFrame(X_train_scaled, columns=feature_columns)
    train_df[TARGET_COLUMN] = y_train
    test_df = pd.DataFrame(X_test_scaled, columns=feature_columns)
    test_df[TARGET_COLUMN] = y_test

    train_df.to_csv(os.path.join(OUTPUT_DIR, "Data_train.csv"), index=False)
    test_df.to_csv(os.path.join(OUTPUT_DIR, "Data_test.csv"), index=False)
    print(f"  Saved: Data_train.csv, Data_test.csv")

    np.save(os.path.join(OUTPUT_DIR, "X_train.npy"), X_train_scaled)
    np.save(os.path.join(OUTPUT_DIR, "X_test.npy"), X_test_scaled)
    np.save(os.path.join(OUTPUT_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)
    print(f"  Saved: X_train.npy, X_test.npy, y_train.npy, y_test.npy")

    # Save scaler and metadata
    import joblib

    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.joblib"))
    with open(os.path.join(OUTPUT_DIR, "feature_columns.txt"), "w") as f:
        f.write("\n".join(feature_columns))
    with open(os.path.join(OUTPUT_DIR, "categorical_columns.txt"), "w") as f:
        f.write("\n".join(cat_used))
    print(f"  Saved: scaler.joblib, feature_columns.txt, categorical_columns.txt")

    print("\nDone.")
    print(f"  Train size: {X_train_scaled.shape[0]}, Test size: {X_test_scaled.shape[0]}")
    print(f"  Features: {len(feature_columns)}")


if __name__ == "__main__":
    main()
