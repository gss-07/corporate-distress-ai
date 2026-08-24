"""Test whether the baseline model performs consistently across data splits."""

import pandas as pd
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from baseline_model import (
    DATA_PATH,
    OUTPUTS_DIR,
    RANDOM_STATE,
    build_logistic_pipeline,
    load_data,
)


N_SPLITS = 5
N_REPEATS = 3

SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    }

def run_cross_validation() -> pd.DataFrame:
    """Run 15 evaluations using repeated stratified cross-validation."""
    X, y = load_data(DATA_PATH)
    model = build_logistic_pipeline()

    validation = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )

    scores = cross_validate(
        model,
        X,
        y,
        cv=validation,
        scoring=SCORING,
        n_jobs=-1,
        return_train_score=False,
    )

    results = pd.DataFrame(
        {
            metric: scores[f"test_{metric}"]
            for metric in SCORING
        }
    )

    return results

def main() -> None:
    """Run cross-validation and save the detailed and summary results."""
    results = run_cross_validation()

    results.index = range(1, len(results) + 1)
    results.index.name = "evaluation"

    summary = results.agg(["mean", "std"]).T
    summary.columns = ["mean", "standard_deviation"]

    fold_path = OUTPUTS_DIR / "cross_validation_folds.csv"
    summary_path = OUTPUTS_DIR / "cross_validation_summary.csv"

    results.to_csv(fold_path)
    summary.to_csv(summary_path)

    print("\nCROSS-VALIDATION SUMMARY")
    print(summary.round(3).to_string())
    print(f"\nSaved individual evaluations to {fold_path}")
    print(f"Saved summary results to {summary_path}")


if __name__ == "__main__":
    main()