# DIRISA MATLAB Challenge 2026
## Loan Default Prediction and Profit-Optimised Lending Decisions

**Team OptiMinds | Sol Plaatje University**

**Project deliverables:** `Challenge.m`, `submission.csv` and the `data/` directory containing the input datasets and challenge brief.

## 1. Data Preparation and Feature Engineering

Our approach began with exploring the customer data to identify patterns associated with loan default risk and determine which variables could contribute meaningfully to prediction.

The training dataset contains 10,000 customer records, while the test dataset contains 2,000. Both datasets were checked for missing values, with none identified. The observed default rate in the training data was approximately 18.9%.

The categorical `contract_type` variable was transformed into a binary feature, `is_prepaid`. We also engineered three additional features to capture customer behaviour and financial exposure:

- **`is_new`:** Identifies customers with less than six months of tenure. Exploration showed an observed default rate of approximately 27% among these customers, compared with approximately 17% among customers with longer tenure.
- **`balance_ratio`:** Represents outstanding balance relative to monthly average revenue per user (ARPU).
- **`late_capped`:** Limits the recorded number of late payments to four, reducing the influence of unusually high values.

Logarithmic transformations of ARPU and outstanding balance were evaluated because both variables displayed substantial skewness. However, they were excluded from the final feature set because they did not improve cross-validation performance.

## 2. Predictive Modelling and Evaluation

We selected logistic regression, implemented using MATLAB's `fitglm`, to estimate each customer's probability of default.

The final model uses nine features:

`monthly_arpu`, `tenure_months`, `late_capped`, `days_since_last_payment`, `outstanding_balance`, `complaints_count`, `is_prepaid`, `is_new` and `balance_ratio`.

Model performance was evaluated using five-fold cross-validation, allowing us to assess how consistently the model performed across different validation subsets.

**Key evaluation results:**

- **Predictive discrimination:** The engineered nine-feature model achieved an AUC of **0.7517**, improving on the baseline seven-feature model's AUC of 0.7388. The engineered feature set performed better across all five folds.
- **Probability calibration:** Out-of-fold predictions were divided into ten risk groups. The predicted and observed default rates differed by no more than 1.6 percentage points within these groups. Both overall averages were approximately 18.9%.
- **Model comparison:** A boosted-tree alternative achieved an AUC of 0.689 on an earlier validation split. Logistic regression was therefore retained as the stronger-performing option in our experiments.

We also investigated the relationship between the raw late-payment count and `late_capped`. Their correlation was 0.9988. Including both features resulted in solver warnings, so we retained `late_capped` in the final model.

After validation and feature selection, the final model was trained on all 10,000 training records to generate default probabilities for the 2,000 test customers.

## 3. Profit-Optimised Lending Strategy

Prediction alone does not determine a profitable lending decision. Our strategy combines estimated default risk with the financial constraints of the challenge to prioritise loans according to their expected contribution to portfolio profit.

The available lending budget is **R1,000,000**.

Our allocation process follows three stages:

**1. Determine maximum loan eligibility**

For each customer, the maximum potential loan amount is calculated as:

`L_max = min(2 × monthly_ARPU, R10,000)`

**2. Evaluate expected profitability**

Expected profit is calculated for both six-month and twelve-month loan terms at the customer's maximum eligible loan amount. The calculation incorporates the challenge's annual percentage rate (APR), cost of funds, recovery rate and R30 origination fee.

The term with the higher expected profit is selected. Customers whose best expected profit is zero or negative are excluded from the lending pool.

**3. Allocate the available budget**

Profitable offers are ranked by expected profit per rand lent. Starting with the highest-ranked offers, the strategy allocates loans while ensuring that the total disbursement remains within the R1,000,000 budget. Offers that exceed the remaining budget are skipped.

**Modelling assumption:** The same predicted twelve-month default probability is applied to both loan terms. This may produce a conservative estimate for six-month loans because their exposure period is shorter.

## 4. Portfolio Results

The final allocation strategy produced the following model-based results:

| Performance measure | Result |
|---|---:|
| Profitable offers before budget allocation | 1,136 |
| Total value of profitable offers | R1,413,202 |
| Customers funded | 763 |
| Total amount disbursed | R999,886 |
| Expected portfolio profit | **R67,813** |

The allocation funded 763 customers while keeping total lending below the available R1,000,000 budget.

The expected profit is an estimate derived from predicted default probabilities and the challenge's financial assumptions. It should not be interpreted as realised or independently validated profit because actual repayment outcomes are not available.

## 5. Submission Validation and Quality Checks

Before generating `submission.csv`, the MATLAB script performs validation checks to ensure that the final output complies with the specified submission constraints.

These checks verify that:

- The submission contains exactly 2,000 customer records.
- All predicted default probabilities fall between 0 and 1.
- Total loan disbursement does not exceed R1,000,000.
- Every funded loan is at least R100 and does not exceed the customer's calculated maximum loan amount.
- Loan terms are restricted to 0, 6 or 12 months.
- Customers receiving no loan have a loan amount and loan term of zero.

The final output is saved as `submission.csv`, ready for submission.

## 6. Conclusion

Team OptiMinds developed a data-driven approach that connects customer risk prediction with constrained lending decisions. Rather than relying exclusively on default classification, our solution evaluates the expected profitability of individual loan offers and prioritises the allocation of limited capital.

Through feature engineering, cross-validation, calibration analysis, model comparison and profit-based allocation, we developed a logistic regression-based lending strategy that generated an estimated portfolio profit of **R67,813** while remaining within the prescribed lending budget.

Our approach demonstrates how predictive modelling and financial decision-making can be combined to support more informed, risk-aware lending allocation.
