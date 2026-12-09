DIRISA MATLAB Challenge 2026: Loan Default Prediction and Lending Decisions

Team OptiMinds | Sol Plaatje University

Files: Challenge.m (single script: reads train.csv and test.csv, writes submission.csv), submission.csv, data/ (inputs and brief).

1. Data Preparation

The training set has 10,000 customers and the test set 2,000. Neither has missing values. The training default rate is 18.9%.

contract_type became a 0/1 feature, is_prepaid. Three features were engineered after exploration:

is_new: tenure under six months. Default rate is about 27%, against about 17% for longer tenure.
balance_ratio: outstanding balance relative to monthly ARPU.
late_capped: late payments capped at four.

Log transforms of ARPU and balance were tested because both are heavily skewed, but excluded because they did not improve cross-validation performance.

2. Predictive Model

A logistic regression (fitglm) uses nine features: monthly_arpu, tenure_months, late_capped, days_since_last_payment, outstanding_balance, complaints_count, is_prepaid, is_new and balance_ratio.

Discrimination: five-fold cross-validated AUC of 0.7517, against 0.7388 for the original seven features. The engineered set won in all five folds.
Calibration: in ten out-of-fold risk groups, predicted and observed default rates differ by at most 1.6 percentage points. Both average 18.9%.
Alternatives: a boosted-tree model scored lower (AUC 0.689 on an earlier validation split), so the simpler model was kept. late_capped replaces the raw late-payment count because the two are almost identical (correlation 0.9988) and using both caused solver warnings.

The final model was trained on all 10,000 customers to predict default probabilities for the 2,000 test customers.

3. Lending Decisions

The aim is to maximise expected portfolio profit within the R1,000,000 budget.

The maximum loan is L_max = min(2 x monthly_ARPU, R10,000).
Expected profit is calculated for 6- and 12-month terms at L_max, using the challenge's APR, cost of funds, recovery rate and R30 origination fee. The better term is chosen, and customers with zero or negative profit are excluded.
Offers are ranked by expected profit per rand and funded in that order, skipping any offer that no longer fits the remaining budget.

Assumption: the same predicted 12-month default probability is used for both terms, which is likely pessimistic for 6-month loans.

4. Results
Measure	Result
Profitable offers before the budget cut	1,136 (R1,413,202)
Customers funded	763
Total disbursed	R999,886
Expected portfolio profit	R67,813

These figures are model-based estimates under the challenge's assumptions and have not been validated against actual repayment outcomes.

5. Checks

The script asserts before writing submission.csv: 2,000 records, probabilities between 0 and 1, total lending at most R1,000,000, each loan between R100 and L_max, terms of 0, 6 or 12 months, and a zero term wherever the loan is zero.
