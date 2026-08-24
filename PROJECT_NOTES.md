# Project notes

Fill this in after running `baseline_model.py`. These notes will later become the
basis of your GitHub explanation and interview answer.

## Dataset

- Number of observations:5,910
- Number of financial ratios:64
- Number of distressed companies:410
- Distress rate:6.9%
- Number of missing values:4666

## Baseline results

- ROC-AUC:0.852
- Average precision:0.353
- Balanced accuracy:0.786
- Distress precision:0.244
- Distress recall:0.744
- True healthy predictions:911
- False distress warnings:189
- Missed distressed companies:21
- Correctly identified distressed companies:61

## Interpretation

### Did the model outperform the dummy baseline?
Yes. The logistic-regression model achieved a ROC-AUC of 0.852 compared with
0.500 for the dummy baseline. Its average precision increased from 0.069 to
0.353 and its balanced accuracy increased from 0.500 to 0.786. It correctly
identified 61 distressed companies, whereas the dummy model identified none.

### Which type of error matters more here, and why?
Missing a distressed company is likely to be more costly because a lender, investor or risk manager may remain exposed without receiving a warning. However, excessive false warnings also reduce the model’s usefulness by creating unnecessary investigations or rejected opportunities.

### Three ratios associated with greater distress risk

1. Attr33: operating expenses / short-term liabilities, coefficient +3.109
2. Attr2: total liabilities / total assets, coefficient +1.415
3. Attr10: equity / total assets, coefficient +1.377

### Three ratios associated with lower distress risk

1. Attr63: sales / short-term liabilities, coefficient -3.249
2. Attr1: net profit / total assets, coefficient -1.261
3. Attr38: constant capital / total assets, coefficient -1.207

### Do the signs make financial sense?
Some signs are financially intuitive. Higher liabilities relative to assets are
associated with greater distress, while stronger profitability and greater sales
coverage of short-term liabilities are associated with lower distress.

However, some results are counterintuitive. Equity relative to assets has a
positive coefficient, even though stronger capitalisation would normally be
expected to reduce risk. EBITDA relative to assets and current assets relative
to liabilities also have unexpected positive coefficients.

The coefficients should therefore be interpreted cautiously. Many of the 64
ratios measure similar financial characteristics, creating multicollinearity.
Each coefficient represents a conditional predictive association after holding
the other ratios constant. It does not demonstrate that the ratio causes
bankruptcy.

## Limitations I would mention in an interview

1. The dataset contains historical Polish companies, so the model may not
   generalise to modern UK companies or other financial environments.
2. The data uses a random train-test split rather than a genuine out-of-time
   test. A future model should be evaluated on a later period than its training
   observations.
3. Financial distress is uncommon and the class-weighted model produces many
   false warnings. Its scores are not yet calibrated bankruptcy probabilities.

## Threshold analysis

Lowering the threshold increased recall but produced substantially more false
warnings. Raising the threshold improved precision but caused the model to miss
more distressed companies.

Moving from a 0.50 to 0.60 threshold eliminated 69 false warnings while missing
3 additional distressed companies. This implies a break-even cost ratio of
approximately 23 false investigations for every additional missed distress case.

The appropriate threshold therefore depends on the model user's relative cost
of false warnings and undetected financial distress. I would not select a
threshold using statistical performance alone.

## Cross-validation

I evaluated the logistic-regression pipeline using five-fold stratified
cross-validation repeated three times, producing 15 separate evaluations.

- Mean ROC-AUC: 0.841, standard deviation 0.019
- Mean average precision: 0.372, standard deviation 0.058
- Mean balanced accuracy: 0.781, standard deviation 0.021
- Mean distress precision: 0.244, standard deviation 0.016
- Mean distress recall: 0.732, standard deviation 0.043

The cross-validation averages were close to the original test-set results. This
suggests that the initial 80/20 split was reasonably representative rather than
unusually favourable. Recall showed more variation than precision, reflecting
the relatively small number of distressed companies in each testing fold.

Cross-validation improves confidence in the model's stability, but it does not
solve the lack of a genuine out-of-time test.

## Model comparison

I compared logistic regression with a class-balanced random forest using the
same 15 repeated stratified cross-validation splits.

| Model | ROC-AUC | Average precision | Balanced accuracy | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.841 | 0.372 | 0.781 | 0.244 | 0.732 |
| Random forest | 0.909 | 0.516 | 0.697 | 0.558 | 0.420 |

The random forest produced stronger ranking performance, increasing mean
ROC-AUC from 0.841 to 0.909 and average precision from 0.372 to 0.516. Its
warnings were also more precise at the default threshold.

However, the random forest's default recall was only 0.420, compared with
0.732 for logistic regression. This is important because failing to warn about
a distressed company may be more costly than investigating a false warning.

I would therefore retain logistic regression as an interpretable benchmark
and treat the random forest as the leading candidate model. I would not choose
between them using the default 0.50 threshold alone. The next step is to compare
thresholds and business costs before selecting the final decision rule.

## Probability calibration

I calibrated the random forest using sigmoid calibration with five-fold
cross-validation inside the training data. Performance was then evaluated on
the untouched 20% test set.

| Model | Brier score | Log loss | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|
| Uncalibrated random forest | 0.0500 | 0.1787 | 0.9241 | 0.5252 |
| Calibrated random forest | 0.0476 | 0.1700 | 0.9154 | 0.5128 |

Calibration reduced the Brier score and log loss, indicating that the predicted
probabilities became more reliable. The calibration chart also showed that the
uncalibrated random forest tended to overstate distress risk at moderate
predicted probabilities. The calibrated model was closer to the perfect
calibration line.

There was a modest cost in ranking performance, with ROC-AUC decreasing from
0.9241 to 0.9154 and average precision decreasing from 0.5252 to 0.5128. I
consider this acceptable because the purpose of an early-warning system is not
only to rank companies, but also to produce risk scores that can support
threshold and cost decisions.

I will therefore use the calibrated random forest as the leading probability
model while retaining logistic regression as the transparent benchmark.
However, these probabilities should not yet be treated as universally valid
real-world bankruptcy probabilities because the project does not contain a
genuine out-of-time or external validation dataset.

## Cost-sensitive threshold selection

I tested how the preferred threshold changes under different assumptions about
the relative cost of a missed distressed company and a false warning. One false
warning was assigned a cost of one unit.

| Missed-distress cost | Threshold | Recall | Precision | False warnings | Missed distress |
|---:|---:|---:|---:|---:|---:|
| 5 times | 0.10 | 0.695 | 0.375 | 95 | 25 |
| 10 times | 0.05 | 0.841 | 0.280 | 177 | 13 |
| 20 times | 0.04 | 0.890 | 0.232 | 241 | 9 |
| 50 times | 0.03 | 0.951 | 0.171 | 378 | 4 |
| 100 times | 0.02 | 1.000 | 0.099 | 745 | 0 |

The preferred decision threshold is highly sensitive to the cost assumption.
If missing distress costs only five times as much as investigating a false
warning, a threshold of 0.10 minimises the assumed cost. When the relative cost
increases to ten, the preferred threshold falls to 0.05 and recall rises from
0.695 to 0.841.

This demonstrates that a warning threshold is a business-policy decision rather
than an inherent property of the model. I would present the 0.09 threshold as
an illustrative recall-constrained operating point, while allowing a risk
manager to choose a lower threshold when missed distress is considered more
costly.

The threshold analysis used the same held-out sample used to assess calibration,
so these operating results are exploratory rather than an unbiased final
deployment estimate. A production implementation should select its threshold
using validation data and assess it on a later out-of-time test set.

## Model explainability

I used permutation importance to measure which financial ratios the calibrated
random forest relies on most. Each ratio was shuffled five times in the held-out
data, and importance was measured as the resulting decrease in average
precision.

| Feature | Financial interpretation | Mean importance | Standard deviation |
|---|---|---:|---:|
| Attr21 | Year-on-year sales ratio | 0.0607 | 0.0303 |
| Attr27 | Operating profit / financial expenses | 0.0524 | 0.0030 |
| Attr46 | Current assets minus inventory / short-term liabilities | 0.0203 | 0.0063 |
| Attr6 | Retained earnings / total assets | 0.0153 | 0.0075 |
| Attr55 | Working capital | 0.0148 | 0.0089 |
| Attr34 | Operating expenses / total liabilities | 0.0134 | 0.0022 |
| Attr24 | Three-year gross profit / total assets | 0.0120 | 0.0013 |
| Attr58 | Total costs / total sales | 0.0099 | 0.0013 |

The two strongest drivers were the year-on-year sales ratio and operating profit
relative to financial expenses. This is financially plausible because changes
in sales and the ability to cover financing costs provide information about
operating momentum and debt-servicing capacity.

Liquidity, retained earnings, working capital and longer-term profitability
measures were also important. These ratios capture whether a company has
sufficient short-term resources and accumulated financial strength to withstand
deteriorating conditions.

Permutation importance measures predictive dependence rather than causation. It
also does not show whether a higher ratio increases or decreases predicted risk.
The logistic-regression coefficients provide some directional information, but
those signs remain conditional on the other correlated ratios in the model.

Several features, including Attr35, Attr39, Attr40 and Attr13, had error bars
that crossed zero. Their rankings are therefore unstable and should not be
presented as firmly established model drivers. Correlated ratios may also divide
importance between themselves and understate their individual relevance.