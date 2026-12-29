"""Train, cross-validate, and evaluate diabetes prediction models with XAI & plots."""

from pathlib import Path
import urllib.request

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "diabetes.csv"
MODEL_PATH = BASE_DIR / "diabetes_pipeline.joblib"
PLOTS_DIR = BASE_DIR / "plots"
DATASET_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "pima-indians-diabetes.data.csv"
)

COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]
FEATURE_COLUMNS = COLUMNS[:-1]
ZERO_AS_NAN_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_dataset() -> pd.DataFrame:
    """Load diabetes.csv locally, or download and cache it if missing."""
    if DATA_PATH.exists():
        print(f"Found local dataset at {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
        if "Outcome" in df.columns:
            missing = [col for col in COLUMNS if col not in df.columns]
            if missing:
                raise ValueError(f"Local diabetes.csv is missing columns: {missing}")
            return df[COLUMNS].copy()

        df_no_header = pd.read_csv(DATA_PATH, header=None)
        if df_no_header.shape[1] != len(COLUMNS):
            raise ValueError(
                f"Expected {len(COLUMNS)} columns in headerless diabetes.csv, "
                f"got {df_no_header.shape[1]}"
            )
        df_no_header.columns = COLUMNS
        return df_no_header

    print(f"Local diabetes.csv not found. Downloading from {DATASET_URL}...")
    urllib.request.urlretrieve(DATASET_URL, DATA_PATH)
    df = pd.read_csv(DATA_PATH, header=None, names=COLUMNS)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved local copy to {DATA_PATH}")
    return df


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Create candidate scikit-learn pipelines for comparison."""
    return {
        "LogisticRegression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "RandomForestClassifier": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(n_estimators=200, random_state=42),
                ),
            ]
        ),
        "GradientBoostingClassifier": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("classifier", GradientBoostingClassifier(random_state=42)),
            ]
        ),
    }


def extract_feature_importances(pipeline: Pipeline, features: list[str]) -> dict[str, float]:
    """Return normalized feature importance percentages summing to 100."""
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        raw = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        raw = np.ones(len(features), dtype=float)

    total = raw.sum()
    normalized = (raw / total * 100.0) if total > 0 else np.zeros_like(raw)
    return {feat: round(float(val), 2) for feat, val in zip(features, normalized)}


def save_evaluation_plots(
    roc_data: list[tuple[str, np.ndarray, np.ndarray, float]],
    y_test: pd.Series,
    best_preds: np.ndarray,
    best_name: str,
    importances: dict[str, float],
) -> None:
    """Generate and save ROC curves, confusion matrix, and feature importance charts."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. ROC Curves
    plt.figure(figsize=(7, 5))
    for name, fpr, tpr, auc in roc_data:
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison (Test Set)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curves.png", dpi=150)
    plt.close()

    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, best_preds)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Lower Risk (0)", "Elevated Risk (1)"],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 3. Feature Importance
    sorted_items = sorted(importances.items(), key=lambda x: x[1])
    names = [item[0] for item in sorted_items]
    vals = [item[1] for item in sorted_items]
    plt.figure(figsize=(7, 4.5))
    plt.barh(names, vals, color="#38bdf8")
    plt.xlabel("Relative Importance (%)")
    plt.title(f"Feature Importance — {best_name}")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_importance.png", dpi=150)
    plt.close()


def main() -> None:
    df = load_dataset()
    df[ZERO_AS_NAN_COLS] = df[ZERO_AS_NAN_COLS].replace(0, np.nan)

    X = df[FEATURE_COLUMNS]
    y = df["Outcome"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipelines = build_candidate_pipelines()

    best_name = ""
    best_pipeline = None
    best_auc = -1.0
    best_preds = None
    metrics_summary: list[dict] = []
    roc_data: list[tuple[str, np.ndarray, np.ndarray, float]] = []

    print("\nModel Comparison (80/20 Stratified Split + 5-Fold CV):")
    print("-" * 78)
    for name, pipeline in pipelines.items():
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data.append((name, fpr, tpr, auc))

        metrics_summary.append(
            {
                "model": name,
                "accuracy": round(float(acc), 4),
                "f1_score": round(float(f1), 4),
                "roc_auc": round(float(auc), 4),
                "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
                "cv_roc_auc_std": round(float(cv_scores.std()), 4),
            }
        )

        print(
            f"{name:28s} | Acc: {acc:.4f} | F1: {f1:.4f} | "
            f"ROC-AUC: {auc:.4f} | CV-AUC: {cv_scores.mean():.4f}±{cv_scores.std():.4f}"
        )

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_pipeline = pipeline
            best_preds = y_pred

    print("-" * 78)
    print(f"\nBest Model (by ROC-AUC): {best_name} (ROC-AUC = {best_auc:.4f})\n")
    print("Classification Report (Best Model):")
    print(
        classification_report(
            y_test,
            best_preds,
            target_names=["Lower Risk (0)", "Elevated Risk (1)"],
        )
    )

    importances = extract_feature_importances(best_pipeline, FEATURE_COLUMNS)
    save_evaluation_plots(roc_data, y_test, best_preds, best_name, importances)
    print(f"Saved evaluation plots to {PLOTS_DIR}")

    artifact = {
        "pipeline": best_pipeline,
        "model_name": best_name,
        "features": FEATURE_COLUMNS,
        "metrics": metrics_summary,
        "feature_importances": importances,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved best pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    main()
