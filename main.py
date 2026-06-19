"""
School Attendance AI/ML Project
Run this file to clean the data, categorize attendance groups with clustering,
train a machine learning model, and save reports.

Command:
    python main.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "School_Attendance_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "attendance_model.joblib"
REPORTS_DIR = BASE_DIR / "reports"

TARGET_COLUMN = "attendance_support_risk"


def load_and_clean_data():
    """Load, clean, normalize names, and create a prediction target."""
    df = pd.read_csv(DATA_PATH)

    # Make column names easier to use in Python
    df.columns = (
        df.columns.str.lower()
        .str.replace("-", "_", regex=False)
        .str.replace(" ", "_", regex=False)
        .str.replace(r"_+", "_", regex=True)
    )

    # Rename long columns to simple names
    df = df.rename(
        columns={
            "2021_2022_student_count_year_to_date": "student_count_2021",
            "2021_2022_attendance_rate_year_to_date": "attendance_rate_2021",
            "2020_2021_student_count": "student_count_2020",
            "2020_2021_attendance_rate": "attendance_rate_2020",
            "2019_2020_student_count": "student_count_2019",
            "2019_2020_attendance_rate": "attendance_rate_2019",
        }
    )

    # Fill missing text values
    df["category"] = df["category"].fillna("All Students")
    df["student_group"] = df["student_group"].fillna("Unknown")
    df["district_name"] = df["district_name"].fillna("Unknown")

    # Convert numeric fields safely
    numeric_cols = [
        "student_count_2021",
        "attendance_rate_2021",
        "student_count_2020",
        "attendance_rate_2020",
        "student_count_2019",
        "attendance_rate_2019",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill missing numeric values with the median
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # Create a practical school-board risk target.
    # A group is at risk if current attendance is below 90%
    # or attendance declined by 5+ points from 2019-2020 to 2021-2022.
    df[TARGET_COLUMN] = (
        (df["attendance_rate_2021"] < 90)
        | ((df["attendance_rate_2019"] - df["attendance_rate_2021"]) >= 5)
    ).astype(int)

    return df


def add_clusters(df):
    """Categorize rows into attendance pattern clusters."""
    cluster_features = df[["attendance_rate_2019", "attendance_rate_2020", "attendance_rate_2021"]]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(cluster_features)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["attendance_cluster"] = kmeans.fit_predict(scaled_features)

    cluster_summary = (
        df.groupby("attendance_cluster")
        [["attendance_rate_2019", "attendance_rate_2020", "attendance_rate_2021", TARGET_COLUMN]]
        .mean()
        .round(2)
        .reset_index()
    )
    cluster_summary.to_csv(REPORTS_DIR / "cluster_summary.csv", index=False)

    return df


def train_model(df):
    """Train and evaluate a Logistic Regression model."""
    feature_columns = [
        "district_name",
        "category",
        "student_group",
        "student_count_2020",
        "attendance_rate_2020",
        "student_count_2019",
        "attendance_rate_2019",
        "attendance_cluster",
    ]

    X = df[feature_columns]
    y = df[TARGET_COLUMN]

    categorical_features = ["district_name", "category", "student_group", "attendance_cluster"]
    numeric_features = [
        "student_count_2020",
        "attendance_rate_2020",
        "student_count_2019",
        "attendance_rate_2019",
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "roc_auc": round(roc_auc_score(y_test, probabilities), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
    }

    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # Save the trained model
    joblib.dump(model, MODEL_PATH)

    # Save risk predictions for school-board review
    output = df[["district_name", "category", "student_group", "attendance_rate_2021", TARGET_COLUMN]].copy()
    output["risk_probability"] = model.predict_proba(X)[:, 1]
    output["recommendation"] = output["risk_probability"].apply(
        lambda x: "High Priority Support" if x >= 0.75 else "Monitor" if x >= 0.50 else "Normal Monitoring"
    )
    output.sort_values("risk_probability", ascending=False).to_csv(
        REPORTS_DIR / "risk_predictions.csv", index=False
    )

    return metrics


if __name__ == "__main__":
    REPORTS_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    data = load_and_clean_data()
    data = add_clusters(data)
    results = train_model(data)

    print("Model training complete.")
    print(f"Accuracy: {results['accuracy']}")
    print(f"ROC-AUC: {results['roc_auc']}")
    print("Reports saved in the reports folder.")
    print("Model saved in the models folder.")
