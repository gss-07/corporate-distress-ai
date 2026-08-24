"""Evaluate and calibrate random-forest probability estimates."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from baseline_model import (
    ARTIFACTS_DIR,
    DATA_PATH,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    load_data,
)
from model_comparison import build_random_forest_pipeline


CALIBRATION_METHOD = "sigmoid"
N_CALIBRATION_FOLDS = 5
N_BINS = 8

def calculate_metrics(
    model_name: str,
    y_test: pd.Series,
    probabilities,
) -> dict:
    """Calculate ranking and probability-quality metrics."""
    return {
        "model": model_name,
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "log_loss": float(log_loss(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
    }


def save_calibration_chart(
    y_test: pd.Series,
    raw_probabilities,
    calibrated_probabilities,
) -> None:
    """Plot predicted probabilities against observed distress rates."""
    figure, axis = plt.subplots(figsize=(7, 6))

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="black",
        label="Perfect calibration",
    )

    probability_sets = {
        "Uncalibrated random forest": raw_probabilities,
        "Calibrated random forest": calibrated_probabilities,
    }

    for label, probabilities in probability_sets.items():
        observed_rate, mean_probability = calibration_curve(
            y_test,
            probabilities,
            n_bins=N_BINS,
            strategy="quantile",
        )
        axis.plot(
            mean_probability,
            observed_rate,
            marker="o",
            label=label,
        )

    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Observed distress rate")
    axis.set_title("Random-forest probability calibration")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.3)
    axis.legend()

    figure.tight_layout()
    figure.savefig(
        OUTPUTS_DIR / "probability_calibration.png",
        dpi=180,
    )
    plt.close(figure)

def main() -> None:
    """Train, calibrate and evaluate the random-forest model."""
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

    raw_model = build_random_forest_pipeline()

    calibrated_model = CalibratedClassifierCV(
        estimator=build_random_forest_pipeline(),
        method=CALIBRATION_METHOD,
        cv=N_CALIBRATION_FOLDS,
    )

    print("Training uncalibrated random forest...")
    raw_model.fit(X_train, y_train)

    print("Training calibrated random forest...")
    calibrated_model.fit(X_train, y_train)

    raw_probabilities = raw_model.predict_proba(X_test)[:, 1]
    calibrated_probabilities = calibrated_model.predict_proba(X_test)[:, 1]

    results = pd.DataFrame(
        [
            calculate_metrics(
                "uncalibrated_random_forest",
                y_test,
                raw_probabilities,
            ),
            calculate_metrics(
                "calibrated_random_forest",
                y_test,
                calibrated_probabilities,
            ),
        ]
    )

    results_path = OUTPUTS_DIR / "calibration_metrics.csv"
    model_path = (
        ARTIFACTS_DIR / "calibrated_random_forest_holdout.joblib"
    )

    results.to_csv(results_path, index=False)
    joblib.dump(calibrated_model, model_path)

    save_calibration_chart(
        y_test,
        raw_probabilities,
        calibrated_probabilities,
    )

    print("\nCALIBRATION COMPARISON")
    print(results.round(4).to_string(index=False))

    print(f"\nSaved calibration metrics to {results_path}")
    print(f"Saved calibration chart in {OUTPUTS_DIR}")
    print(f"Saved holdout model to {model_path}")
    print(
        "Important: lower Brier score and log loss indicate "
        "better probability estimates."
    )


if __name__ == "__main__":
    main()