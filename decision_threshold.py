"""Select an operating threshold for the calibrated distress model."""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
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


MODEL_PATH = ARTIFACTS_DIR / "calibrated_random_forest_holdout.joblib"
TARGET_RECALL = 0.70
THRESHOLDS = np.arange(0.01, 0.51, 0.01)
FALSE_NEGATIVE_COST_RATIOS = [5, 10, 20, 50, 100]

def analyse_thresholds(
    y_test: pd.Series,
    probabilities,
) -> pd.DataFrame:
    """Calculate the consequences of each possible warning threshold."""
    rows = []

    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype(int)

        true_healthy, false_warnings, missed_distress, detected_distress = (
            confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1],
            ).ravel()
        )

        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "precision": float(
                    precision_score(
                        y_test,
                        predictions,
                        zero_division=0,
                    )
                ),
                "recall": float(
                    recall_score(
                        y_test,
                        predictions,
                        zero_division=0,
                    )
                ),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y_test, predictions)
                ),
                "true_healthy": int(true_healthy),
                "false_warnings": int(false_warnings),
                "missed_distress": int(missed_distress),
                "detected_distress": int(detected_distress),
                "total_warnings": int(
                    false_warnings + detected_distress
                ),
            }
        )

    return pd.DataFrame(rows)


def select_threshold(results: pd.DataFrame) -> pd.Series:
    """Select the highest threshold that satisfies the recall target."""
    eligible_results = results[
        results["recall"] >= TARGET_RECALL
    ]

    if eligible_results.empty:
        raise ValueError(
            "No tested threshold satisfies the recall target."
        )

    return eligible_results.sort_values(
        "threshold",
        ascending=False,
    ).iloc[0]

def analyse_cost_scenarios(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Select the lowest-cost threshold under several cost assumptions."""
    rows = []

    for cost_ratio in FALSE_NEGATIVE_COST_RATIOS:
        scenario = results.copy()
        scenario["total_cost"] = (
            scenario["false_warnings"]
            + cost_ratio * scenario["missed_distress"]
        )

        best_result = scenario.sort_values(
            ["total_cost", "threshold"],
            ascending=[True, False],
        ).iloc[0]

        rows.append(
            {
                "missed_distress_cost_ratio": cost_ratio,
                "threshold": float(best_result["threshold"]),
                "total_cost": float(best_result["total_cost"]),
                "precision": float(best_result["precision"]),
                "recall": float(best_result["recall"]),
                "false_warnings": int(
                    best_result["false_warnings"]
                ),
                "missed_distress": int(
                    best_result["missed_distress"]
                ),
                "detected_distress": int(
                    best_result["detected_distress"]
                ),
            }
        )

    return pd.DataFrame(rows)

def save_threshold_chart(
    results: pd.DataFrame,
    selected_threshold: float,
) -> None:
    """Visualise performance and errors across decision thresholds."""
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(8, 10),
        sharex=True,
    )

    axes[0].plot(
        results["threshold"],
        results["precision"],
        marker="o",
        markersize=3,
        label="Precision",
    )
    axes[0].plot(
        results["threshold"],
        results["recall"],
        marker="o",
        markersize=3,
        label="Recall",
    )
    axes[0].plot(
        results["threshold"],
        results["balanced_accuracy"],
        marker="o",
        markersize=3,
        label="Balanced accuracy",
    )
    axes[0].axhline(
        TARGET_RECALL,
        color="grey",
        linestyle=":",
        label="Recall target",
    )
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        results["threshold"],
        results["false_warnings"],
        color="darkorange",
        marker="o",
        markersize=3,
    )
    axes[1].set_ylabel("False warnings")
    axes[1].grid(alpha=0.3)

    axes[2].plot(
        results["threshold"],
        results["missed_distress"],
        color="crimson",
        marker="o",
        markersize=3,
    )
    axes[2].set_ylabel("Missed distress")
    axes[2].set_xlabel("Decision threshold")
    axes[2].grid(alpha=0.3)

    for axis in axes:
        axis.axvline(
            selected_threshold,
            color="black",
            linestyle="--",
        )

    figure.suptitle(
        "Calibrated random-forest threshold trade-off"
    )
    figure.tight_layout()
    figure.savefig(
        OUTPUTS_DIR / "decision_threshold_tradeoff.png",
        dpi=180,
    )
    plt.close(figure)

def main() -> None:
    """Evaluate thresholds and save the selected operating point."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Calibrated model not found at {MODEL_PATH}."
        )

    X, y = load_data(DATA_PATH)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = joblib.load(MODEL_PATH)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = analyse_thresholds(y_test, probabilities)
    selected = select_threshold(results)
    selected_threshold = float(selected["threshold"])
    cost_scenarios = analyse_cost_scenarios(results)
    cost_path = OUTPUTS_DIR / "cost_sensitivity.csv"
    cost_scenarios.to_csv(cost_path, index=False)

    print("\nCOST SENSITIVITY")
    print(cost_scenarios.round(3).to_string(index=False))
    print(f"\nSaved cost sensitivity results to {cost_path}")

    results_path = OUTPUTS_DIR / "decision_thresholds.csv"
    selection_path = OUTPUTS_DIR / "selected_threshold.json"

    selected_record = {
        "selection_rule": (
            "highest_threshold_meeting_target_recall"
        ),
        "target_recall": TARGET_RECALL,
        "threshold": selected_threshold,
        "precision": float(selected["precision"]),
        "recall": float(selected["recall"]),
        "balanced_accuracy": float(
            selected["balanced_accuracy"]
        ),
        "false_warnings": int(selected["false_warnings"]),
        "missed_distress": int(selected["missed_distress"]),
        "detected_distress": int(
            selected["detected_distress"]
        ),
        "total_warnings": int(selected["total_warnings"]),
    }

    results.to_csv(results_path, index=False)

    with selection_path.open("w", encoding="utf-8") as file:
        json.dump(selected_record, file, indent=2)

    save_threshold_chart(results, selected_threshold)

    nearby_results = results[
        results["threshold"].between(
            selected_threshold - 0.03,
            selected_threshold + 0.03,
        )
    ]

    display_columns = [
        "threshold",
        "precision",
        "recall",
        "balanced_accuracy",
        "false_warnings",
        "missed_distress",
        "detected_distress",
    ]

    print("\nSELECTED OPERATING POINT")
    print(
        pd.DataFrame([selected_record])
        .round(3)
        .to_string(index=False)
    )

    print("\nNEARBY THRESHOLDS")
    print(
        nearby_results[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print(f"\nSaved threshold results to {results_path}")
    print(f"Saved selected threshold to {selection_path}")
    print(f"Saved trade-off chart in {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()