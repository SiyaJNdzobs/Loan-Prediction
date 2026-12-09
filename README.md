# DIRISA MATLAB Challenge 2026
## Loan Default Prediction and Lending Decisions

**Team OptiMinds | Sol Plaatje University**

**Project files:** `Challenge.m` (single MATLAB script that reads `train.csv` and `test.csv` and generates `submission.csv`), `submission.csv`, and `data/` (input datasets and challenge brief).

## 1. Data Preparation and Feature Engineering

The training dataset contains 10,000 customer records, while the test dataset contains 2,000. Both datasets were checked for missing values, with none identified. The observed default rate in the training dataset was approximately 18.9%.

The categorical variable `contract_type` was converted into a binary feature, `is_prepaid`. Following exploratory data analysis, three additional features were engineered:

- **`is_new`:** Identifies customers with less than six months of tenure. These customers had an observed default rate of approximately 27%, compared with approximately 17% among customers with longer tenure.
- **`balance_ratio`:** Captures outstanding balance relative to monthly average revenue per user (ARPU).
- **`late_capped`:** Caps the number of recorded late payments at four to limit the influence of unusually high values.

Logarithmic transformations of ARPU and outstanding balance were also evaluated because both variables exhibited substantial skewness. However, they were excluded from the final feature set because they did not improve cross-validation performance.

## 2. Predictive Modelling and Evaluation

We developed a logistic regression model using MATLAB's `fitglm` function to estimate the probability of customer default.

The final model uses nine features:

`monthly_arpu`, `tenure_months`, `late_capped`, `days_since_last_payment`, `outstanding_balance`, `complaints_count`, `is_prepaid`, `is_new` and `balance_ratio`.

The model was evaluated using five-fold cross-validation, with the following results:

- **Discrimination:** Achieved an AUC of **0.7517**, improving on the original seven-feature model's AUC of 0.7388. The engineered feature set performed better across all five validation folds.
- **Calibration:** Across ten out-of-fold risk groups, predicted and observed default rates differed by no more than 1.6 percentage points. Both overall averages were approximately 18.9%.
- **Model comparison:** A boosted-tree alternative achieved an AUC of 0.689 on an earlier validation split. Logistic regression was therefore retained based on the results of our experiments.

The raw late-payment count and `late_capped` had a correlation of 0.9988. Including both features resulted in solver warnings, so only `late_capped` was retained.

Following validation and feature selection, the final model was trained on all 10,000 training records to generate default probabilities for the 2,000 test customers.

## 3. Lending Decisions and Budget Optimisation

The objective was to maximise expected portfolio profit while operating within the available lending budget of **R1,000,000**.

Our lending strategy follows three stages:

**Maximum loan calculation**

The maximum eligible loan amount for each customer is:

`L_max = min(2 × monthly_ARPU, R10,000)`

**Expected profit evaluation**

Expected profit is calculated for both six-month and twelve-month loan terms at the customer's maximum eligible loan amount. The calculation incorporates the challenge's specified APR, cost of funds, recovery rate and R30 origination fee.

The term producing the higher expected profit is selected. Customers whose best expected profit is zero or negative are excluded from the offer pool.

**Budget allocation**

Profitable offers are ranked according to expected profit per rand lent. Loans are allocated in descending order of this measure, skipping offers that exceed the remaining budget. This ensures that total lending remains within the R1,000,000 limit.

**Modelling assumption:** The same predicted twelve-month default probability is applied to both loan terms. This may result in a conservative estimate for six-month loans because their repayment exposure period is shorter.

## 4. Portfolio Results

The final lending allocation produced the following model-based results:

| Performance measure | Result |
|---|---:|
| Profitable offers before budget allocation | 1,136 |
| Total value of profitable offers | R1,413,202 |
| Customers funded | 763 |
| Total amount disbursed | R999,886 |
| **Expected portfolio profit** | **R67,813** |

The strategy allocated funds to 763 customers while keeping total disbursement within the available lending budget.

These results represent expected profit estimates based on predicted default probabilities and the challenge's financial assumptions. They have not been validated against actual repayment outcomes and should not be interpreted as guaranteed returns.

## 5. Submission Validation and Quality Assurance

Before generating `submission.csv`, the MATLAB script performs validation checks to ensure that the output satisfies the challenge constraints.

The checks verify that:

- The submission contains exactly 2,000 customer records.
- All predicted default probabilities are between 0 and 1.
- Total loan disbursement does not exceed R1,000,000.
- Every funded loan is at least R100 and does not exceed the customer's calculated maximum loan amount.
- Loan terms are restricted to 0, 6 or 12 months.
- Customers who are not offered loans have a loan amount and loan term of zero.

The validated results are then exported to `submission.csv`.

## 6. Conclusion

Team OptiMinds developed a data-driven lending approach that combines customer default prediction with profit-oriented portfolio allocation.

Rather than treating default prediction as the final objective, our solution uses estimated customer risk to inform individual lending decisions while accounting for profitability and a fixed capital budget.

Through exploratory data analysis, feature engineering, cross-validation, calibration assessment, model comparison and budget-constrained optimisation, we developed a logistic regression-based strategy that achieved an AUC of **0.7517** and an estimated portfolio profit of **R67,813**, while remaining within the prescribed lending budget.

Our approach demonstrates how predictive analytics can be translated into practical, risk-aware lending decisions.
