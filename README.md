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

Prediction alone does not determine a profitable lending decision. Our strategy combines estimated default risk with the financial
