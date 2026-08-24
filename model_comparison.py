"""Compare logistic regression with a random-forest distress model."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from baseline_model import (
    DATA_PATH,
    OUTPUTS_DIR,
    RANDOM_STATE,
    build_logistic_pipeline,
    load_data,
)
from cross_validation import N_REPEATS, N_SPLITS, SCORING


def build_random_forest_pipeline() -> Pipeline:
    """Create a class-balanced random-forest pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced_subsample",
                    max_features="sqrt",
                    min_samples_leaf=5,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )

def evaluate_model(
    model_name: str,
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    validation: RepeatedStratifiedKFold,
) -> pd.DataFrame:
    """Evaluate one model using the shared cross-validation splits."""
    scores = cross_validate(
        model,
        X,
        y,
        cv=validation,
        scoring=SCORING,
        n_jobs=-1,
        return_train_score=False,
    )

    result_data = {
        "model": [model_name] * len(scores["fit_time"]),
        "fit_time": scores["fit_time"],
    }

    for metric in SCORING:
        result_data[metric] = scores[f"test_{metric}"]

    return pd.DataFrame(result_data)

def main() -> None:
    """Evaluate both models and save their comparison."""
    X, y = load_data(DATA_PATH)

    validation = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )

    models = {
        "logistic_regression": build_logistic_pipeline(),
        "random_forest": build_random_forest_pipeline(),
    }

    result_tables = []

    for model_name, model in models.items():
        print(f"Evaluating {model_name}...")
        result_tables.append(
            evaluate_model(model_name, model, X, y, validation)
        )

    detailed_results = pd.concat(result_tables, ignore_index=True)
    metric_columns = ["fit_time", *SCORING.keys()]

    mean_summary = detailed_results.groupby("model")[metric_columns].mean()
    standard_deviation = detailed_results.groupby("model")[
        metric_columns
    ].std()

    detailed_path = OUTPUTS_DIR / "model_comparison_folds.csv"
    mean_path = OUTPUTS_DIR / "model_comparison_means.csv"
    stability_path = OUTPUTS_DIR / "model_comparison_stability.csv"

    detailed_results.to_csv(detailed_path, index=False)
    mean_summary.to_csv(mean_path)
    standard_deviation.to_csv(stability_path)

    print("\nMEAN PERFORMANCE")
    print(mean_summary.round(3).to_string())

    print("\nSTANDARD DEVIATION")
    print(standard_deviation.round(3).to_string())

    print(f"\nSaved detailed results to {detailed_path}")
    print(f"Saved mean results to {mean_path}")
    print(f"Saved stability results to {stability_path}")


if __name__ == "__main__":
    main()