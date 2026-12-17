"""
train_model.py
----------------
Trains and evaluates two models for the AI-Based Student
Performance Prediction System:

1. Regression model  -> predicts the numeric FinalGrade (0-100)
2. Classification model -> predicts Pass / Fail (binary)

Run:
    python data/generate_data.py   # creates data/student_data.csv
    python train_model.py          # trains, evaluates, saves models
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

DATA_PATH = "data/student_data.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = [
    "StudyHoursPerWeek",
    "AttendancePercentage",
    "PreviousGrade",
    "SleepHoursPerNight",
    "ParentalEducation",
    "ExtracurricularActivities",
    "InternetAccess",
    "PartTimeJob",
    "FamilySupport",
    "Absences",
]


def load_data():
    if not os.path.exists(DATA_PATH):
        from data.generate_data import generate_dataset

        df = generate_dataset()
        df.to_csv(DATA_PATH, index=False)
    else:
        df = pd.read_csv(DATA_PATH)
    return df


def train_regression(df):
    X = df[FEATURES]
    y = df["FinalGrade"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=42
        ),
    }

    print("\n===== REGRESSION: Predicting Final Grade (0-100) =====")
    best_model, best_name, best_r2 = None, None, -np.inf
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        print(f"\n{name}")
        print(f"  MAE : {mae:.2f}")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  R^2 : {r2:.3f}")
        if r2 > best_r2:
            best_model, best_name, best_r2 = model, name, r2

    print(f"\nBest regression model: {best_name} (R^2={best_r2:.3f})")
    joblib.dump(best_model, f"{MODEL_DIR}/grade_regressor.pkl")

    # Feature importance (only for RandomForest)
    if hasattr(best_model, "feature_importances_"):
        plot_feature_importance(
            best_model.feature_importances_, FEATURES,
            "Feature Importance - Final Grade Prediction",
            f"{MODEL_DIR}/regression_feature_importance.png",
        )
    return best_model


def train_classification(df):
    X = df[FEATURES]
    y = df["Passed"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print("\n===== CLASSIFICATION: Predicting Pass / Fail =====")
    print(f"Accuracy : {accuracy_score(y_test, preds):.3f}")
    print(f"Precision: {precision_score(y_test, preds):.3f}")
    print(f"Recall   : {recall_score(y_test, preds):.3f}")
    print(f"F1-score : {f1_score(y_test, preds):.3f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, preds))
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=["Fail", "Pass"]))

    joblib.dump(model, f"{MODEL_DIR}/pass_fail_classifier.pkl")

    plot_feature_importance(
        model.feature_importances_, FEATURES,
        "Feature Importance - Pass/Fail Prediction",
        f"{MODEL_DIR}/classification_feature_importance.png",
    )
    return model


def plot_feature_importance(importances, feature_names, title, save_path):
    idx = np.argsort(importances)
    plt.figure(figsize=(8, 5))
    plt.barh(np.array(feature_names)[idx], np.array(importances)[idx], color="#4C72B0")
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved plot -> {save_path}")


def main():
    df = load_data()
    print(f"Loaded dataset with {len(df)} records and {df.shape[1]} columns.\n")
    print(df.describe().T[["mean", "std", "min", "max"]])

    train_regression(df)
    train_classification(df)

    print("\nAll models saved in the 'models/' directory.")
    print("Run 'streamlit run app.py' to launch the interactive prediction app.")


if __name__ == "__main__":
    main()
