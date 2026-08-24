"""Train the first baseline model for the Corporate Distress AI project.

This script deliberately starts with logistic regression. It is transparent,
fast, and gives us a benchmark that a later tree-based model must beat.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from scipy.io import arff
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from feature_definitions import FEATURE_DESCRIPTIONS


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "5year.arff"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the one-year-ahead UCI bankruptcy dataset from an ARFF file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Check that data/5year.arff exists."
        )

    raw_data, _ = arff.loadarff(path)
    frame = pd.DataFrame(raw_data)

    # scipy reads the nominal target values as bytes, for example b"0".
    target = frame.pop("class").map(lambda value: int(value.decode("utf-8")))
    features = frame.apply(pd.to_numeric, errors="coerce")

    return features, target.astype(int)


def build_dummy_pipeline() -> Pipeline:
    """Create a no-skill comparator that always uses the class prevalence."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyClassifier(strategy="prior")),
        ]
    )


def build_logistic_pipeline() -> Pipeline:
    """Create the transparent, class-weighted baseline model."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=10_000,
                    random_state=RANDOM_STATE,
                    solver="liblinear",
                ),
            ),
        ]
    )


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Calculate metrics that remain informative with an imbalanced target."""
    predictions = model.predict(X_test)
    scores = model.predict_proba(X_test)[:, 1]

    return {
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "average_precision": float(average_precision_score(y_test, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "precision_distressed": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall_distressed": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_distressed": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }


def save_confusion_matrix(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> None:
    """Save an interview-friendly view of correct and incorrect decisions."""
    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        display_labels=["Healthy", "Distressed"],
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title("Logistic regression: test-set decisions")
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=180)
    plt.close(figure)


def save_coefficients(model: Pipeline, feature_names: list[str]) -> pd.DataFrame:
    """Save model coefficients so the result is financially interpretable."""
    coefficients = model.named_steps["model"].coef_[0]
    coefficient_table = pd.DataFrame(
        {
            "feature": feature_names,
            "description": [
                FEATURE_DESCRIPTIONS.get(name, "Description unavailable")
                for name in feature_names
            ],
            "coefficient": coefficients,
        }
    )
    coefficient_table["absolute_coefficient"] = coefficient_table[
        "coefficient"
    ].abs()
    coefficient_table.sort_values(
        "absolute_coefficient", ascending=False, inplace=True
    )
    coefficient_table.to_csv(OUTPUTS_DIR / "model_coefficients.csv", index=False)
    return coefficient_table


def print_metric_table(results: dict[str, dict]) -> None:
    """Print the most important comparison without overwhelming the user."""
    rows = []
    for model_name, metrics in results.items():
        rows.append(
            {
                "model": model_name,
                "ROC-AUC": metrics["roc_auc"],
                "Avg precision": metrics["average_precision"],
                "Balanced accuracy": metrics["balanced_accuracy"],
                "Distress precision": metrics["precision_distressed"],
                "Distress recall": metrics["recall_distressed"],
            }
        )
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def main() -> None:
    """Run the complete first milestone from raw data to saved outputs."""
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    X, y = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    dummy_model = build_dummy_pipeline()
    logistic_model = build_logistic_pipeline()

    dummy_model.fit(X_train, y_train)
    logistic_model.fit(X_train, y_train)

    model_results = {
        "dummy_baseline": evaluate_model(dummy_model, X_test, y_test),
        "logistic_regression": evaluate_model(logistic_model, X_test, y_test),
    }

    dataset_summary = {
        "observations": int(len(X)),
        "features": int(X.shape[1]),
        "distressed_companies": int(y.sum()),
        "distress_rate": float(y.mean()),
        "missing_values": int(X.isna().sum().sum()),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }

    with (OUTPUTS_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(
            {"dataset": dataset_summary, "models": model_results},
            file,
            indent=2,
        )

    joblib.dump(logistic_model, ARTIFACTS_DIR / "baseline_logistic_model.joblib")
    save_confusion_matrix(logistic_model, X_test, y_test)
    coefficient_table = save_coefficients(logistic_model, X.columns.tolist())

    print("\nDATASET")
    print(f"Observations: {dataset_summary['observations']:,}")
    print(f"Financial ratios: {dataset_summary['features']}")
    print(f"Distressed companies: {dataset_summary['distressed_companies']:,}")
    print(f"Distress rate: {dataset_summary['distress_rate']:.1%}")
    print(f"Missing values: {dataset_summary['missing_values']:,}")

    print("\nMODEL COMPARISON")
    print_metric_table(model_results)

    print("\nLARGEST POSITIVE COEFFICIENTS")
    positive = coefficient_table.sort_values("coefficient", ascending=False).head(5)
    print(positive[["feature", "description", "coefficient"]].to_string(index=False))

    print("\nLARGEST NEGATIVE COEFFICIENTS")
    negative = coefficient_table.sort_values("coefficient").head(5)
    print(negative[["feature", "description", "coefficient"]].to_string(index=False))

    print("\nSaved results in outputs/ and the fitted model in artifacts/.")
    print(
        "Important: the class-weighted score is not yet a calibrated real-world "
        "bankruptcy probability."
    )


if __name__ == "__main__":
    main()
