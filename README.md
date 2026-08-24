# Explainable AI Corporate Distress Early-Warning System
## Live demo

[Open the Corporate Distress Early-Warning System](https://corporate-distress-ai-gss87.streamlit.app)

A reproducible machine-learning project that estimates one-year-ahead corporate distress risk using company financial ratios.

The project compares an interpretable logistic-regression benchmark with a random forest, calibrates predicted probabilities, examines the financial cost of different warning thresholds, explains the model using permutation importance, and provides an interactive Streamlit application.

> Educational research prototype only. The results are not lending, investment, insolvency, or bankruptcy advice.

## Project objective

The objective is to demonstrate how machine learning can support a general financial early-warning workflow:

1. Identify companies that may be at elevated risk of financial distress.
2. Compare transparent and more flexible classification models.
3. Evaluate performance appropriately when distress is rare.
4. convert model scores into more meaningful probability estimates.
5. Select warning thresholds based on business costs rather than accuracy alone.
6. Explain which financial ratios the model relies on.
7. Provide an interface for reviewing examples and screening CSV files.

## Dataset

The project uses the fifth-year subset of the Polish Companies Bankruptcy dataset from the UCI Machine Learning Repository.

| Dataset characteristic | Value |
|---|---:|
| Company observations | 5,910 |
| Financial ratios | 64 |
| Distressed companies | 410 |
| Healthy companies | 5,500 |
| Distress rate | 6.9% |
| Missing values | 4,666 |
| Forecast horizon | One year |

The fifth-year dataset contains financial information observed one year before the recorded bankruptcy outcome.

Source:

- [UCI Polish Companies Bankruptcy dataset](https://archive.ics.uci.edu/dataset/365/polish%2Bcompanies%2Bbankruptcy%2Bdata)
- [Dataset DOI](https://doi.org/10.24432/C5F600)

The dataset is distributed under the Creative Commons Attribution 4.0 International licence. See `DATA_LICENSE.md`.

## Methodology

The modelling workflow includes:

- Median imputation for missing financial ratios.
- Robust scaling for logistic regression.
- Class weighting to account for rare distress events.
- An interpretable logistic-regression benchmark.
- A class-balanced random forest.
- Five-fold stratified cross-validation repeated three times.
- Sigmoid probability calibration.
- Recall-constrained and cost-sensitive threshold analysis.
- Permutation importance measured using average precision.
- An interactive Streamlit dashboard.

Preprocessing is included inside each model pipeline to reduce data leakage during validation.

## Model comparison

Both models were evaluated using the same 15 repeated stratified cross-validation splits.

| Model | ROC-AUC | Average precision | Balanced accuracy | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.841 | 0.372 | 0.781 | 0.244 | 0.732 |
| Random forest | 0.909 | 0.516 | 0.697 | 0.558 | 0.420 |

The random forest produced stronger ranking performance and more precise warnings at its default threshold. However, its default recall was substantially lower.

Logistic regression is retained as the transparent benchmark. The random forest is used as the leading candidate, with its operating threshold selected separately.

For additional context, the initial logistic-regression holdout model achieved a ROC-AUC of 0.852 and average precision of 0.353, compared with 0.500 and 0.069 for the no-skill dummy baseline.

## Probability calibration

The random forest was calibrated using sigmoid calibration.

| Model | Brier score | Log loss | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|
| Uncalibrated random forest | 0.0500 | 0.1787 | 0.9241 | 0.5252 |
| Calibrated random forest | 0.0476 | 0.1700 | 0.9154 | 0.5128 |

Lower Brier score and log loss indicate that calibration improved the quality of the probability estimates on the held-out sample. This involved a modest reduction in ranking performance.

![Probability calibration](outputs/probability_calibration.png)

## Decision threshold

A provisional threshold of 9% was selected to maintain approximately 70% recall while reducing unnecessary warnings.

| Threshold | Precision | Recall | Balanced accuracy | False warnings | Missed distress | Detected distress |
|---:|---:|---:|---:|---:|---:|---:|
| 0.09 | 0.354 | 0.707 | 0.805 | 106 | 24 | 58 |

The threshold is not presented as universally optimal. Its suitability depends on the relative cost of investigating a false warning and failing to detect a distressed company.

![Decision-threshold trade-off](outputs/decision_threshold_tradeoff.png)

## Cost-sensitive threshold analysis

One false warning was assigned a cost of one unit. The cost assigned to a missed distressed company was then varied.

| Missed-distress cost | Preferred threshold | Recall | Precision | False warnings | Missed distress |
|---:|---:|---:|---:|---:|---:|
| 5 times | 0.10 | 0.695 | 0.375 | 95 | 25 |
| 10 times | 0.05 | 0.841 | 0.280 | 177 | 13 |
| 20 times | 0.04 | 0.890 | 0.232 | 241 | 9 |
| 50 times | 0.03 | 0.951 | 0.171 | 378 | 4 |
| 100 times | 0.02 | 1.000 | 0.099 | 745 | 0 |

The preferred threshold changes materially with the cost assumption. This demonstrates that model deployment requires a business-policy decision, not only a statistical one.

## Model explainability

Permutation importance measures how much the calibrated model's average precision decreases when each financial ratio is randomly shuffled.

| Feature | Financial interpretation | Mean importance |
|---|---|---:|
| Attr21 | Year-on-year sales ratio | 0.0607 |
| Attr27 | Operating profit / financial expenses | 0.0524 |
| Attr46 | Current assets minus inventory / short-term liabilities | 0.0203 |
| Attr6 | Retained earnings / total assets | 0.0153 |
| Attr55 | Working capital | 0.0148 |
| Attr34 | Operating expenses / total liabilities | 0.0134 |
| Attr24 | Three-year gross profit / total assets | 0.0120 |
| Attr35 | Profit on sales / total assets | 0.0101 |
| Attr58 | Total costs / total sales | 0.0099 |
| Attr39 | Profit on sales / sales | 0.0095 |

Sales momentum and the ability to cover financing expenses were the strongest measured drivers. Liquidity, retained earnings, working capital, and profitability measures were also important.

Permutation importance measures predictive reliance rather than causation or direction. Correlated ratios may divide importance between themselves.

![Permutation importance](outputs/permutation_importance.png)

## Interactive application

The Streamlit application includes:

- A selectable held-out company example.
- Estimated distress risk and warning decision.
- An adjustable warning threshold.
- The known research-dataset outcome for comparison.
- A table of the selected company's important financial ratios.
- Global model-explanation results.
- Probability-calibration and threshold trade-off charts.
- CSV upload for screening additional company rows.
- Downloadable prediction results.

The uploaded CSV must contain the same 64 financial-ratio columns used during model training.

## Run the application locally

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
python -m streamlit run app.py