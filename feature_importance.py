"""Explain the calibrated distress model using permutation importance."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from baseline_model import (
    ARTIFACTS_DIR,
    DATA_PATH,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    load_data,
)
from feature_definitions import FEATURE_DESCRIPTIONS


MODEL_PATH = ARTIFACTS_DIR / "calibrated_random_forest_holdout.joblib"
N_REPEATS = 5
TOP_FEATURES = 15
SCORING = "average_precision"

def save_importance_chart(
    importance_table: pd.DataFrame,
) -> None:
    """Save a chart of the most important financial ratios."""
    chart_data = (
        importance_table.head(TOP_FEATURES)
        .sort_values("mean_importance", ascending=True)
        .copy()
    )

    chart_data["display_label"] = chart_data.apply(
        lambda row: (
            f"{row['feature']}: "
            f"{str(row['description'])[:60]}"
        ),
        axis=1,
    )

    figure, axis = plt.subplots(figsize=(12, 8))

    axis.barh(
        chart_data["display_label"],
        chart_data["mean_importance"],
        xerr=chart_data["standard_deviation"],
        color="steelblue",
        capsize=3,
    )

    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel(
        "Decrease in average precision after shuffling"
    )
    axis.set_ylabel("Financial ratio")
    axis.set_title(
        "Calibrated random forest: permutation importance"
    )
    axis.grid(axis="x", alpha=0.3)

    figure.subplots_adjust(left=0.43)
    figure.savefig(
        OUTPUTS_DIR / "permutation_importance.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

def main() -> None:
    """Calculate and save permutation feature importance."""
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

    print(
        "Calculating permutation importance. "
        "This may take several minutes..."
    )

    importance_result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring=SCORING,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=2,
    )

    importance_table = pd.DataFrame(
        {
            "feature": X_test.columns,
            "description": [
                FEATURE_DESCRIPTIONS.get(
                    feature,
                    "Description unavailable",
                )
                for feature in X_test.columns
            ],
            "mean_importance": (
                importance_result.importances_mean
            ),
            "standard_deviation": (
                importance_result.importances_std
            ),
        }
    ).sort_values(
        "mean_importance",
        ascending=False,
    ).reset_index(drop=True)

    output_path = OUTPUTS_DIR / "permutation_importance.csv"
    importance_table.to_csv(output_path, index=False)

    save_importance_chart(importance_table)

    print("\nTOP PERMUTATION IMPORTANCES")
    print(
        importance_table.head(TOP_FEATURES)
        .round(4)
        .to_string(index=False)
    )

    print(f"\nSaved importance results to {output_path}")
    print(f"Saved importance chart in {OUTPUTS_DIR}")
    print(
        "Positive importance means shuffling the ratio reduced "
        "average precision."
    )


if __name__ == "__main__":
    main()