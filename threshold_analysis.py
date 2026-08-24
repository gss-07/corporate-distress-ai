"""Compare different warning thresholds for the corporate distress model."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

from baseline_model import (
    ARTIFACTS_DIR,
    DATA_PATH,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    load_data,
)


MODEL_PATH = ARTIFACTS_DIR / "baseline_logistic_model.joblib"
THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]

def analyse_thresholds() -> pd.DataFrame:
    """Measure the model's decisions at several warning thresholds."""
    X, y = load_data(DATA_PATH)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = joblib.load(MODEL_PATH)
    scores = model.predict_proba(X_test)[:, 1]

    rows = []

    for threshold in THRESHOLDS:
        predictions = (scores >= threshold).astype(int)
        true_healthy, false_warnings, missed_distress, detected_distress = (
            confusion_matrix(y_test, predictions).ravel()
        )

        rows.append(
            {
                "threshold": threshold,
                "precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "true_healthy": int(true_healthy),
                "false_warnings": int(false_warnings),
                "missed_distress": int(missed_distress),
                "detected_distress": int(detected_distress),
            }
        )

    return pd.DataFrame(rows)
def save_threshold_chart(results: pd.DataFrame) -> None:
    """Visualise how the decision threshold changes model performance."""
    figure, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

    axes[0].plot(
        results["threshold"],
        results["precision"],
        marker="o",
        label="Precision",
    )
    axes[0].plot(
        results["threshold"],
        results["recall"],
        marker="o",
        label="Recall",
    )
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].bar(
        results["threshold"],
        results["false_warnings"],
        width=0.06,
        color="orange",
    )
    axes[1].set_ylabel("False warnings")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(
        results["threshold"],
        results["missed_distress"],
        width=0.06,
        color="crimson",
    )
    axes[2].set_ylabel("Missed distress")
    axes[2].set_xlabel("Decision threshold")
    axes[2].grid(axis="y", alpha=0.3)

    figure.suptitle("Corporate distress threshold trade-off")
    figure.tight_layout()
    figure.savefig(OUTPUTS_DIR / "threshold_tradeoff.png", dpi=180)
    plt.close(figure)

def main() -> None:
    """Run the threshold comparison and save the results."""
    results = analyse_thresholds()
    save_threshold_chart(results)
    output_path = OUTPUTS_DIR / "threshold_analysis.csv"

    results.to_csv(output_path, index=False)

    print("\nTHRESHOLD COMPARISON")
    print(results.round(3).to_string(index=False))
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()