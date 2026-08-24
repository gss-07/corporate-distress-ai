"""Interactive dashboard for the corporate distress early-warning model."""

import json

import joblib
import pandas as pd
import streamlit as st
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
THRESHOLD_PATH = OUTPUTS_DIR / "selected_threshold.json"
IMPORTANCE_PATH = OUTPUTS_DIR / "permutation_importance.csv"


st.set_page_config(
    page_title="Corporate Distress Early-Warning System",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_dashboard_model():
    """Load the trained and calibrated random-forest model."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dashboard_data():
    """Recreate the held-out examples used during model evaluation."""
    X, y = load_data(DATA_PATH)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return (
        X_test.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


@st.cache_data
def load_selected_threshold():
    """Load the provisional operating threshold."""
    with THRESHOLD_PATH.open("r", encoding="utf-8") as file:
        threshold_record = json.load(file)

    return float(threshold_record["threshold"])


@st.cache_data
def load_importance():
    """Load the permutation-importance results."""
    return pd.read_csv(IMPORTANCE_PATH)

try:
    model = load_dashboard_model()
    X_test, y_test = load_dashboard_data()
    default_threshold = load_selected_threshold()
    importance_table = load_importance()
except FileNotFoundError as error:
    st.error(f"Required project file could not be found: {error}")
    st.stop()


st.title("Corporate Distress Early-Warning System")

st.write(
    "This application uses financial ratios to identify companies that may be "
    "at risk of financial distress."
)

st.warning(
    "Educational research prototype only. The results are not lending, "
    "investment or bankruptcy advice."
)


with st.sidebar:
    st.header("Model controls")

    threshold = st.slider(
        "Warning threshold",
        min_value=0.01,
        max_value=0.50,
        value=round(default_threshold, 2),
        step=0.01,
        help=(
            "A lower threshold detects more distressed companies but also "
            "creates more false warnings."
        ),
    )

    example_group = st.selectbox(
        "Choose an example group",
        [
            "All held-out companies",
            "Actually healthy companies",
            "Actually distressed companies",
        ],
    )

    if example_group == "Actually healthy companies":
        candidate_indices = y_test[y_test == 0].index.tolist()
    elif example_group == "Actually distressed companies":
        candidate_indices = y_test[y_test == 1].index.tolist()
    else:
        candidate_indices = X_test.index.tolist()

    example_index = st.selectbox(
        "Choose a held-out company",
        candidate_indices,
        format_func=lambda index: f"Company example {index + 1}",
    )


company_data = X_test.loc[[example_index]]
actual_outcome = int(y_test.loc[example_index])

distress_probability = float(
    model.predict_proba(company_data)[0, 1]
)

warning_generated = distress_probability >= threshold


probability_column, threshold_column, decision_column = st.columns(3)

probability_column.metric(
    "Estimated distress risk",
    f"{distress_probability:.1%}",
)

threshold_column.metric(
    "Warning threshold",
    f"{threshold:.0%}",
)

decision_column.metric(
    "Model decision",
    "Warning" if warning_generated else "No warning",
)


if warning_generated:
    st.error(
        "The estimated distress risk is above the selected threshold, "
        "so the model generates an early warning."
    )
else:
    st.success(
        "The estimated distress risk is below the selected threshold, "
        "so the model does not generate a warning."
    )

st.caption(
    "Known outcome in the research dataset: "
    + ("Distressed" if actual_outcome == 1 else "Healthy")
)

st.divider()

company_tab, upload_tab, explanation_tab, evaluation_tab = st.tabs(
    [
        "Company ratios",
        "Upload CSV",
        "Model explanation",
        "Model evaluation",
    ]
)


with company_tab:
    st.subheader("Selected company’s financial ratios")

    st.write(
        "These are the selected company’s values for the ten ratios that are "
        "most important to the model overall."
    )

    top_features = importance_table.head(10)["feature"].tolist()

    company_ratio_rows = []

    for feature in top_features:
        company_ratio_rows.append(
            {
                "Feature": feature,
                "Financial ratio": FEATURE_DESCRIPTIONS.get(
                    feature,
                    "Description unavailable",
                ),
                "Company value": company_data.iloc[0][feature],
            }
        )

    company_ratio_table = pd.DataFrame(company_ratio_rows)

    st.dataframe(
        company_ratio_table,
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "These are global model-importance rankings. They do not prove that "
        "each ratio caused this particular company’s prediction."
    )


with explanation_tab:
    st.subheader("What drives the model?")

    st.write(
        "Permutation importance measures how much the model’s average "
        "precision falls when each financial ratio is randomly shuffled."
    )

    st.image(
        OUTPUTS_DIR / "permutation_importance.png",
        width="stretch",
    )

    st.dataframe(
        importance_table.head(10)[
            [
                "feature",
                "description",
                "mean_importance",
                "standard_deviation",
            ]
        ],
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "Importance measures predictive reliance, not causation. Correlated "
        "financial ratios may also divide importance between themselves."
    )


with evaluation_tab:
    st.subheader("Model evaluation")

    calibration_column, threshold_chart_column = st.columns(2)

    with calibration_column:
        st.markdown("#### Probability calibration")
        st.image(
            OUTPUTS_DIR / "probability_calibration.png",
            width="stretch",
        )

    with threshold_chart_column:
        st.markdown("#### Threshold trade-off")
        st.image(
            OUTPUTS_DIR / "decision_threshold_tradeoff.png",
            width="stretch",
        )

    st.info(
        "The provisional 9% threshold was selected to maintain approximately "
        "70% recall. The appropriate threshold ultimately depends on the cost "
        "of false warnings relative to missed distress cases."
    )

with upload_tab:
    st.subheader("Screen additional companies")

    st.write(
        "Upload a CSV containing the same 64 financial-ratio columns used "
        "during model training. Each row represents one company."
    )

    sample_company = X_test.iloc[[0]].copy()

    st.download_button(
        label="Download example input CSV",
        data=sample_company.to_csv(index=False),
        file_name="example_company_input.csv",
        mime="text/csv",
        width="stretch",
    )

    uploaded_file = st.file_uploader(
        "Upload company financial ratios",
        type=["csv"],
        help=(
            "Start by downloading the example file above, then upload it "
            "again to test the screening process."
        ),
    )

    if uploaded_file is not None:
        uploaded_data = pd.read_csv(uploaded_file)

        missing_columns = [
            column
            for column in X_test.columns
            if column not in uploaded_data.columns
        ]

        if uploaded_data.empty:
            st.error("The uploaded CSV does not contain any company rows.")

        elif missing_columns:
            st.error(
                "The uploaded file is missing required columns: "
                + ", ".join(missing_columns)
            )

        else:
            prediction_data = uploaded_data[
                X_test.columns
            ].apply(
                pd.to_numeric,
                errors="coerce",
            )

            uploaded_probabilities = model.predict_proba(
                prediction_data
            )[:, 1]

            screening_results = pd.DataFrame(
                {
                    "Company row": range(
                        1,
                        len(prediction_data) + 1,
                    ),
                    "Estimated distress risk": uploaded_probabilities,
                    "Warning threshold": threshold,
                    "Model decision": [
                        (
                            "Warning"
                            if probability >= threshold
                            else "No warning"
                        )
                        for probability in uploaded_probabilities
                    ],
                }
            )

            display_results = screening_results.copy()

            display_results["Estimated distress risk"] = (
                display_results["Estimated distress risk"].map(
                    lambda value: f"{value:.1%}"
                )
            )

            display_results["Warning threshold"] = (
                display_results["Warning threshold"].map(
                    lambda value: f"{value:.0%}"
                )
            )

            st.success(
                f"Successfully screened {len(prediction_data)} "
                "company row(s)."
            )

            st.dataframe(
                display_results,
                hide_index=True,
                width="stretch",
            )

            st.download_button(
                label="Download screening results",
                data=screening_results.to_csv(index=False),
                file_name="corporate_distress_screening_results.csv",
                mime="text/csv",
                width="stretch",
            )

    st.caption(
        "Uploaded results are illustrative. The model was trained on a "
        "historical research dataset and has not been externally validated "
        "for real-world credit decisions."
    )