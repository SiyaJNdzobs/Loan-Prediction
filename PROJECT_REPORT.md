# MATLAB Challenge: Full Project Documentation

**Team OptiMinds | Sol Plaatje University**  
**DIRISA MATLAB Challenge 2026 — Loan Default Prediction & Lending Optimization**

Built in MATLAB Online as a single self-contained script ([`Challenge.m`](Challenge.m)), paired with an interactive portfolio & qualification dashboard deployed at **[load-predictor.streamlit.app](https://load-predictor.streamlit.app/)** ([`streamlit_app.py`](streamlit_app.py)).  
Repository: [`github.com/SiyaJNdzobs/Loan-Prediction`](https://github.com/SiyaJNdzobs/Loan-Prediction)

| Team Member | GitHub Profile | Program |
|---|---|---|
| Siyabonga José Ndzobondzobo | [SiyaJNdzobs](https://github.com/SiyaJNdzobs) | ICT |
| Lehlogonolo Mothibi | [LEHLOGONOLO09](https://github.com/LEHLOGONOLO09) | Computer Science |
| Machuene Des Rakobela | [Des-star-droid](https://github.com/Des-star-droid) | ICT |
| Seraphine Mutwambaka Bharula | [Starfire-star](https://github.com/Starfire-star) | Computer Science |
| Simamkele Jokose | [Princess24-maker](https://github.com/Princess24-maker) | ICT |
| Jodeane Kyle Bee | [Jodeane](https://github.com/Jodeane) | ICT |

---

## 1. Problem Statement

A telecommunications provider wants to offer short-term loans to its customers. For each of **2,000** test customers, we must decide:
1. Whether to offer a loan,
2. How much to lend ($L_i$, between **R100** and a customer-specific maximum), and
3. For how many months ($n_i \in \{6, 12\}$).

The objective is to **maximize expected portfolio profit** within a fixed lending capital pool of **R1,000,000**.

### Rules from the Brief
- **Maximum loan:** $L_{\max} = \min(2 \times \text{monthly\_arpu},\; \text{R10,000})$
- **Minimum loan:** $\text{R100}$ (or $\text{R0}$ when no offer is made)
- **Allowed terms:** $6$ or $12$ months only ($0$ when no offer is made)
- **Capital pool:** $\text{R1,000,000}$ total disbursed across all accepted offers
- **Finance parameters:**
  - Annual Percentage Rate ($\text{APR}$): **20%** ($0.20$)
  - Annual cost of funds ($\text{cof}$): **5%** ($0.05$)
  - Recovery rate on defaulted principal ($\text{RR}$): **30%** ($0.30$)
  - Origination cost: **R30** per funded loan
- **Expected profit per offered loan** with amount $L$, term $n$ months, and predicted 12-month default probability $p$:
  - $\text{Expected interest} = L \times \text{APR} \times \frac{n}{12}$
  - $\text{Expected loss} = p \times L \times (1 - \text{RR})$
  - $\text{Cost of funds} = L \times \text{cof} \times \frac{n}{12}$
  - $\text{Expected profit} = \text{Expected interest} - \text{Expected loss} - \text{Cost of funds} - \text{R30}$
- **Pool rationing rule:** If total requested lending exceeds R1,000,000, offers are ranked by expected profit per rand lent ($\text{profit} / L$) and funded in descending order until the capital pool is exhausted.

### Required Deliverables
- **One MATLAB script** ([`Challenge.m`](Challenge.m)) that reads `train.csv` and `test.csv` and writes `submission.csv` with columns `customer_id, p_i, L_i, n_i` (`L_i = 0` and `n_i = 0` for no offer).
- **A concise README** ([`README.md`](README.md)) of at most one page summarizing preprocessing, modelling, and decision rules.
- **A short AI usage statement** ([`AI_usage_statement.md`](AI_usage_statement.md)) detailing tools used, purposes, and verification/adaptation steps.
- **Optionally, one summary figure** ([`submission_summary.svg`](submission_summary.svg); [`Challenge.m`](Challenge.m) also exports `submission_summary.png`).

### The Data
- `data/train.csv`: **10,000** customers with known 12-month default outcome (`label_default_12m`: `1` = defaulted within 12 months, `0` = did not default).
- `data/test.csv`: **2,000** customers with features only (no outcome label).
- **Columns:** `customer_id`, `monthly_arpu`, `tenure_months`, `contract_type` (`prepaid` or `postpaid`), `num_late_payments_12m`, `days_since_last_payment`, `outstanding_balance`, `complaints_count`, plus `label_default_12m` in `train.csv`.

---

## 2. Approach and Working Method

- **Environment & structure:** Developed in MATLAB Online as a single sectioned script ([`Challenge.m`](Challenge.m)) organized into 10 clear sections (`%%`): load data, inspect/clean/encode, EDA, feature engineering, stratified 5-fold cross-validation & ablation, calibration check, final model training & test scoring, profit-maximizing lending decisions & budget allocation, integrity assertions & CSV export, and summary figure export.
- **Version control & deployment:** Code, data (`data/`), documentation, and the interactive Streamlit app (`streamlit_app.py`, deployed at [load-predictor.streamlit.app](https://load-predictor.streamlit.app/)) are maintained in [`SiyaJNdzobs/Loan-Prediction`](https://github.com/SiyaJNdzobs/Loan-Prediction).
- **AI support:** ChatGPT, Claude, MATLAB Copilot, and Gemini/Antigravity were used for planning, MATLAB syntax/concept explanations, audit checks, and app/documentation support (detailed in Section 12 and [`AI_usage_statement.md`](AI_usage_statement.md)).
- **Evaluation criteria:** Models were judged on three criteria:
  1. **Discrimination (ROC-AUC)** under stratified 5-fold cross-validation,
  2. **Probability calibration** (whether predicted probabilities $p_i$ match observed default rates across risk deciles), and
  3. **Portfolio expected profit** under the challenge's exact decision and budget rules.

---

## 3. Data Checks

- **Completeness:** Zero missing values in both `train.csv` (`10,000 x 9`) and `test.csv` (`2,000 x 8`), verified via `ismissing`. `monthly_arpu` is strictly positive for every customer in both datasets (guarded by `assert` before ratio calculations).
- **Class imbalance:** The training base default rate is **18.88%** (`mean(label_default_12m) = 0.1888`). Because predicting "no default" for everyone would score **81.12% accuracy** while being useless for credit risk, accuracy is not used; we evaluate **ROC-AUC** and **calibration**.
- **Training data distributions:**

| Column | Minimum | Median | Mean | Maximum | Note |
|---|---:|---:|---:|---:|---|
| `monthly_arpu` | R68 | R492 | R571.92 | R4,122 | Heavily right-skewed (`skew = 1.89`) |
| `outstanding_balance` | R5 | R126 | R305.61 | R5,015 | Heavily right-skewed (`skew = 2.79`) |
| `num_late_payments_12m` | 0 | 0 | 0.52 | 7 | Mostly zero |
| `complaints_count` | 0 | 0 | 0.10 | 2 | Mostly zero |
| `tenure_months` | 1 | 21 | 29.31 | 120 | Minimum 1 month |
| `days_since_last_payment` | 0 | 38 | 39.33 | 90 | Near-symmetric (`skew = 0.26`) |

- **Categorical encoding:** `contract_type` is normalized case-insensitively (`lower(strtrim(string(...)))`), converted to `categorical`, and encoded identically in `train` and `testData` as a `0/1` numeric indicator `is_prepaid` (`1` = `prepaid`, `0` = `postpaid`).

---

## 4. Exploratory Data Analysis

### Late Payments Are the Strongest Driver
| Late payments (12 months) | Customers | Default rate |
|---|---:|---:|
| 0 | 6,106 | 10.5% |
| 1 | 2,821 | 25.0% |
| 2 | 849 | 47.6% |
| 3 | 199 | 61.8% |
| 4 | 22 | 63.6% |
| 5, 6, or 7 | 1 customer each | 0%, 100%, 0% (too sparse to rely on) |

The default rate climbs steeply from **10.5%** at `0` late payments to **63.6%** at `4` late payments, and then flattens/becomes noisy where only 3 customers have `5–7` late payments. Because this relationship is non-linear and saturates, the linear Pearson correlation (`0.3227`) understates its predictive importance.

### Contract Type
| Contract | Customers | Default rate |
|---|---:|---:|
| Postpaid | 3,892 | 17.0% |
| Prepaid | 6,108 | 20.1% |

Prepaid customers exhibit a **3.1 percentage point** higher observed default rate than postpaid customers.

### Tenure: A Step, Not a Linear Trend
| Tenure band | Customers | Default rate |
|---|---:|---:|
| Under 6 months (`< 6`) | 1,642 | **27.3%** |
| 6 to 12 months (`6–11`) | 1,508 | 16.9% |
| 12 to 24 months (`12–23`) | 2,284 | 17.7% |
| 24 to 48 months (`24–47`) | 2,577 | 17.0% |
| 48 months and over (`48+`) | 1,989 | 17.2% |

Customers with tenure under 6 months default at **27.3%**, whereas every band from 6 months onward sits around **17%**. The linear correlation of `tenure_months` with default is only `-0.0376` because the risk effect is a sharp early-tenure step rather than a smooth trend. An initial misreading suggesting default increased with tenure was corrected directly from this table.

### Correlations of Original Numeric Features with Default
| Feature | Pearson correlation with `label_default_12m` |
|---|---:|
| `monthly_arpu` | -0.0097 |
| `tenure_months` | -0.0376 |
| `num_late_payments_12m` | +0.3227 |
| `days_since_last_payment` | +0.1121 |
| `outstanding_balance` | +0.0133 |
| `complaints_count` | +0.0510 |

Box plots in [`Challenge.m`](Challenge.m) (`boxchart`) also confirmed that defaulters have a higher median `days_since_last_payment`.

### Histograms: Why Raw and `log1p` Monetary Distributions Were Compared
Side-by-side histograms (`subplot(1,2,1)` raw vs `subplot(1,2,2)` `log1p(x) = log(1 + x)`) were plotted in MATLAB to inspect whether extreme monetary values dominated the scale. Using `log1p` keeps zero values safe while compressing long right tails:

| Column | Skewness (raw) | Skewness (`log1p`) |
|---|---:|---:|
| `outstanding_balance` | 2.79 | 0.27 |
| `monthly_arpu` | 1.89 | 0.00 |

Although `log1p` makes both features much more symmetric, we treated them strictly as **candidates** and tested whether they actually improved cross-validated AUC in Section 6.

---

## 5. Feature Engineering

Every engineered feature is computed identically on `train` and `testData`:

| Feature | Definition | Rationale |
|---|---|---|
| `is_prepaid` | `double(contract_type == "prepaid")` | Captures the 20.1% vs 17.0% contract-type default gap |
| `is_new` | `double(tenure_months < 6)` | Captures the 27.3% vs ~17% early-tenure default step |
| `log_balance` | `log1p(outstanding_balance)` | Candidate transform to reduce right skew (`2.79 -> 0.27`) |
| `log_arpu` | `log1p(monthly_arpu)` | Candidate transform to reduce right skew (`1.89 -> 0.00`) |
| `balance_ratio` | `outstanding_balance ./ monthly_arpu` | Measures debt burden relative to a customer's monthly bill |
| `late_capped` | `min(num_late_payments_12m, 4)` | Stabilizes sparse counts `5, 6, 7` (only 1 customer each) |

Linear correlation of engineered features with `label_default_12m` compared against their raw counterparts:

| Engineered feature | Correlation | Raw counterpart | Raw correlation |
|---|---:|---|---:|
| `is_new` | +0.0959 | `tenure_months` | -0.0376 |
| `log_balance` | +0.0078 | `outstanding_balance` | +0.0133 |
| `log_arpu` | -0.0092 | `monthly_arpu` | -0.0097 |
| `balance_ratio` | +0.0272 | `outstanding_balance` | +0.0133 |
| `late_capped` | +0.3240 | `num_late_payments_12m` | +0.3227 |

`customer_id` is an identifier only and is excluded from modelling. The exploratory `tenure_band` column exists only on `train` and is never passed to any model.

---

## 6. Modelling and Validation

### Earlier Single-Split Benchmark
On an earlier 80/20 holdout split of the original features, binomial logistic regression achieved **0.753** validation AUC while a default boosted-tree ensemble scored **0.689**. Because single splits can vary with sampling noise, all final model comparisons were run using **stratified 5-fold cross-validation**.

### Stratified 5-Fold Cross-Validation
Using `rng(1)` and `cvpartition(train.label_default_12m, "KFold", 5)`, all candidate feature sets were evaluated on the exact same stratified folds with out-of-fold predictions (`fitglm(..., "Distribution", "binomial", "Options", statset("MaxIter", 500))`):

| Model | Features | Cross-validated AUC |
|---|---|---:|
| `featBase` | Original 6 numeric features + `is_prepaid` (7) | **0.7388** |
| `featNew` | `featBase` + all 5 engineered features (12) | **0.7509** |

Fold-by-fold comparison shows `featNew` outperformed `featBase` on every single fold:

| Fold | `featBase` AUC | `featNew` AUC | Difference |
|---:|---:|---:|---:|
| 1 | 0.7357 | 0.7460 | +0.0103 |
| 2 | 0.7308 | 0.7471 | +0.0163 |
| 3 | 0.7283 | 0.7399 | +0.0117 |
| 4 | 0.7393 | 0.7532 | +0.0138 |
| 5 | 0.7604 | 0.7684 | +0.0080 |

### Ablation Study: Which Features Drive the Gain?
| Feature set | Cross-validated AUC | Notes |
|---|---:|---|
| Base (7) | 0.7388 | Baseline |
| Base + `is_new` (8) | 0.7466 | Captures roughly two-thirds of the total AUC gain |
| New minus log features (10) | 0.7512 | Slightly higher without `log_balance` and `log_arpu` |
| New, all (12) | 0.7509 | Includes near-collinear late-payment features + logs |
| **Final (`featFinal`, 9)** | **0.7517** | Capped late payments (`late_capped`), no logs, zero warnings |

Key ablation findings:
- **`is_new` provides ~2/3 of the improvement** (`0.7388 -> 0.7466`).
- **The `log1p` features were dropped:** Despite reducing visual skewness, including `log_balance` and `log_arpu` slightly reduced CV AUC (`0.7509` vs `0.7512`).
- **Best overall simplicity & stability:** `featFinal` achieved the highest CV AUC (**0.7517**); while its `0.0005` edge over the 10-feature set is within fold noise, removing redundant columns made the model cleaner and eliminated solver warnings.

### Diagnosing and Resolving Solver Warnings
During ablation, `fitglm` raised iteration-limit warnings only on feature sets containing **both** `num_late_payments_12m` and `late_capped`. Their correlation is **0.9988** (differing for only 3 out of 10,000 customers), causing near-collinearity in IRLS optimization. Raising `MaxIter` to `500` alone did not eliminate the warning, whereas dropping raw `num_late_payments_12m` and keeping `late_capped` (`featFinal`) removed all solver warnings.

### Final Feature Set (9 Features)
`monthly_arpu`, `tenure_months`, `late_capped`, `days_since_last_payment`, `outstanding_balance`, `complaints_count`, `is_prepaid`, `is_new`, `balance_ratio`.

---

## 7. Calibration of the Final Model

Because the lending profit formula uses $p_i$ directly ($\text{Expected loss} = p_i \cdot L_i \cdot (1 - \text{RR})$), predicted probabilities must be well calibrated rather than merely well ranked. Out-of-fold predictions from `featFinal` were sorted into 10 equal-sized risk deciles (1,000 customers each):

| Risk decile | Customers | Mean predicted $p_i$ | Actual default rate |
|---|---:|---:|---:|
| 1 (lowest risk) | 1,000 | 4.9% | 4.4% |
| 2 | 1,000 | 6.7% | 5.8% |
| 3 | 1,000 | 8.6% | 8.5% |
| 4 | 1,000 | 10.5% | 11.2% |
| 5 | 1,000 | 12.5% | 10.9% |
| 6 | 1,000 | 15.1% | 15.6% |
| 7 | 1,000 | 18.9% | 19.5% |
| 8 | 1,000 | 24.0% | 24.5% |
| 9 | 1,000 | 32.6% | 32.3% |
| 10 (highest risk) | 1,000 | 55.0% | 56.1% |

- **Overall calibration:** Mean out-of-fold predicted probability matches the **18.88%** observed default rate.
- **Maximum decile deviation:** **1.6 percentage points** (decile 5: `12.5%` predicted vs `10.9%` actual), well within normal binomial sampling variation for $n = 1,000$.
- **Risk separation:** Observed default climbs monotonically from **4.4%** in decile 1 to **56.1%** in decile 10.

---

## 8. Final Model and Test Predictions

The final binomial logistic regression on the 9 selected features was fitted on all **10,000** training rows (`MaxIter = 500`, verified zero solver warnings via `assert(isempty(lastwarn))`) and applied to `testData` (`2,000` rows):

| Metric | Value |
|---|---:|
| Minimum predicted $p_i$ | `0.0335` |
| Mean predicted $p_i$ | `0.1926` |
| Maximum predicted $p_i$ | `0.9084` |

The test mean (`0.1926`) aligns closely with the training default rate (`0.1888`), confirming stable generalization with no covariate shift or extreme probability saturation.

Test customers grouped by predicted default risk band (`submission.csv`):

| Predicted default risk band | Test customers |
|---|---:|
| `0% – 10%` | 618 |
| `10% – 20%` | 698 |
| `20% – 30%` | 352 |
| `30% – 40%` | 133 |
| `40% – 50%` | 90 |
| `50% and over` | 109 |

---

## 9. Lending Decisions

### Simplified Expected Profit Formula
Substituting $\text{APR} = 0.20$, $\text{cof} = 0.05$, $\text{RR} = 0.30$, and origination cost $= \text{R30}$:

$$\text{profit}(L, p, n) = L \cdot \left(0.15 \cdot \frac{n}{12} - 0.70 \cdot p\right) - 30$$

Two structural consequences follow directly from this equation:
1. **Break-even risk ceiling:** A loan only yields positive expected profit when
   $$p < \frac{0.15 \cdot (n/12) - 30/L}{0.70}$$
   Even for very large loans ($30/L \to 0$), the asymptotic break-even threshold is **$p \approx 0.2143$** for 12 months and **$p \approx 0.1071$** for 6 months. High-risk customers are therefore automatically excluded.
2. **Term & size optimality:** Under a single 12-month probability estimate $p_i$, a 12-month term earns twice the gross margin rate ($0.15$ vs $0.075$) against the same expected loss rate ($0.70 \cdot p_i$), so $n = 12$ strictly dominates $n = 6$ for all $L > 0$. Likewise, whenever unit margin is positive, both $\text{profit}(L, p, n)$ and $\text{profit}(L, p, n) / L$ strictly increase with $L$, making $L_{\max}$ optimal for every eligible profitable customer.

### Decision and Capital Allocation Rule
1. Compute $L_{\max} = \min(2 \times \text{monthly\_arpu},\; \text{R10,000})$. Across the 2,000 test customers, $L_{\max}$ ranges from **R144** to **R7,048** (mean **R1,144.62**), so neither the R100 minimum nor the R10,000 cap binds.
2. Evaluate expected profit at $L_{\max}$ for $n = 6$ and $n = 12$ months, selecting the higher-profit term.
3. Exclude any customer with $\text{bestProfit} \le 0$ or $L_{\max} < \text{R100}$.
4. Rank all profitable offers by **expected profit per rand lent** ($\text{bestProfit} / L$) descending and fund greedily down the list within the **R1,000,000** capital pool (skipping any loan exceeding the remaining budget and continuing to smaller loans that fit).

### Modelling Assumption
The same predicted 12-month default probability $p_i$ is used for both 6-month and 12-month terms. In practice, a 6-month loan has half the exposure window and would likely have a lower default probability than a 12-month loan; using 12-month $p_i$ for both is therefore conservative toward 6-month loans.

### Portfolio Results
| Measure | Result |
|---|---:|
| Profitable offers before budget cap | **1,136** (**R1,413,202** requested) |
| Customers funded | **763** |
| Total capital disbursed | **R999,886** (**R114** unallocated) |
| Expected portfolio profit | **R67,813** |

Because profitable demand (**R1,413,202**) exceeds the **R1,000,000** pool, the capital constraint binds and profit-per-rand ranking determines allocation. *(Note: Expected profit figures are model-based estimates under the challenge's scoring assumptions, not realized post-disbursement repayments.)*

---

## 10. Checks and the Submission File

Before writing [`submission.csv`](submission.csv), [`Challenge.m`](Challenge.m) enforces hard `assert` checks:
- Exact row count (`2,000` test customers) and finite values for all `p_i`,
- Valid probability bounds (`0 <= p_i <= 1`),
- Total disbursed capital $\le \text{R1,000,000}$,
- Every funded loan satisfies $\text{R100} \le L_i \le L_{\max}$,
- Every term satisfies $n_i \in \{0, 6, 12\}$,
- `L_i == 0` and `n_i == 0` coincide for every rejected customer.

Post-write disk verification (`readtable("submission.csv")`) and summary visual ([`submission_summary.svg`](submission_summary.svg)):

| Check | Verified result |
|---|---|
| Dimensions | `2,000 x 4` (`customer_id, p_i, L_i, n_i`) |
| Funded loans | **763** (all `n_i = 12`; `1,237` with `L_i = 0, n_i = 0`) |
| Total disbursed | **R999,886** |
| `p_i` range | `0.0335` to `0.9084` (mean `0.1926`) |
| Script path portability | Reads from `./data/` if present, otherwise from `.` |

---

## 11. Repository and Working Notes

- **Repository:** [`github.com/SiyaJNdzobs/Loan-Prediction`](https://github.com/SiyaJNdzobs/Loan-Prediction)
- **Live Streamlit Dashboard:** [`load-predictor.streamlit.app`](https://load-predictor.streamlit.app/)
- **Key files in root:**
  - `Challenge.m` — Complete MATLAB pipeline (EDA, CV, calibration, optimization, assertions, CSV & figure export)
  - `submission.csv` — Final 2,000-row challenge submission
  - `submission_summary.svg` — Visual summary of predicted risk distribution and accepted loans
  - `README.md` — 1-page challenge README covering preprocessing, modelling, and decision rules
  - `PROJECT_REPORT.md` — This full project documentation report
  - `AI_usage_statement.md` — Finalized AI usage and learning resources statement
  - `streamlit_app.py`, `requirements.txt`, `.streamlit/` — Interactive portfolio & client credit qualification web app
  - `LICENSE`, `data/` (`train.csv`, `test.csv`, `2026 DIRISA MATLAB Challenge Brief - FINAL.pdf`)
- **MATLAB Online & Git workflow lessons learned:**
  - *Session resets:* Restarting MATLAB Online clears the Workspace and resets the working folder. Fix: change back into the repo directory and run `Challenge.m` from the top.
  - *Unsaved editor buffers:* Unsaved changes in the MATLAB Editor are invisible to Git and script execution. Fix: save and verify disk contents (e.g., `fileread`) before committing.
  - *Command Window vs script:* Ad-hoc Command Window commands do not persist across restarts. Fix: keep the entire reproducible pipeline inside `Challenge.m`.
  - *EDA rendering timeouts:* Four interactive EDA figures can slow down browser rendering in MATLAB Online. Fix: set `showEDA = false;` at the top of `Challenge.m` for fast batch runs.
  - *Collaborative edits:* Pull remote updates before pushing so team edits to shared files stay synchronized.

---

## 12. How AI Was Used

Full details are documented in [`AI_usage_statement.md`](AI_usage_statement.md). In summary:
- **ChatGPT (OpenAI) & Claude (Anthropic):** Used to unpack the challenge brief, design the modelling and optimization workflow, explain MATLAB functions (`readtable`, `groupsummary`, `cvpartition`, `fitglm`, `perfcurve`), draft documentation, and troubleshoot MATLAB Online / Git workflows.
- **MATLAB Copilot:** Used inside MATLAB Online for inline syntax suggestions, plotting, and debugging solver warnings.
- **Gemini / Antigravity (Google):** Used for the final pre-submission audit against the brief, adding explanatory comments and `./data/` vs `.` path fallback to `Challenge.m`, creating `submission_summary.svg`, aligning the 1-page `README.md`, and building `streamlit_app.py`.
- **Verification & ownership:** Every piece of code was executed by Team OptiMinds, every table and metric was verified against our data in MATLAB Online (and cross-checked in Python IRLS to `4.22e-15` max `p_i` difference), and incorrect early interpretations (such as assuming a linear tenure effect or retaining `log1p` transforms) were rejected based on our empirical tables and 5-fold CV results.

---

## 13. Limitations and Possible Improvements

1. **Model-based profit estimates:** Expected portfolio profit (`R67,813`) reflects the challenge's scoring formula and assumptions rather than observed repayment history.
2. **Single default horizon ($p_i$):** Using a 12-month default probability for both 6-month and 12-month loans prevents 6-month loans from benefiting from lower half-year default risk.
3. **Single CV random seed (`rng(1)`):** Small AUC differences (under ~`0.01`, such as `0.7512` vs `0.7517`) are within fold-split sampling noise.
4. **All-or-nothing $L_{\max}$ sizing:** Every eligible customer is offered $L_{\max}$; under a binding R1,000,000 budget, partial loan sizing or risk-adjusted caps could potentially fund additional high-margin borrowers, though profit per rand is invariant to $L$ except for the fixed R30 origination fee.
5. **Untuned tree baseline:** The earlier boosted-tree comparison (`0.689` AUC) used default settings and a single split rather than tuned hyperparameters on 5-fold CV.

---

## 14. Submission Status & Pre-Submission Checklist

- [x] **Pipeline & submission verified:** `Challenge.m` runs cleanly with zero solver warnings and passes all integrity assertions for `submission.csv` (`2,000 x 4`, `763` funded loans, `R999,886` disbursed, `R67,813` expected profit).
- [x] **1-page README aligned:** `README.md` summarizes preprocessing, modelling, and decision rules within one page and links to the live Streamlit dashboard ([load-predictor.streamlit.app](https://load-predictor.streamlit.app/)).
- [x] **AI usage statement finalized:** `AI_usage_statement.md` is reviewed and committed in the repository root.
- [x] **Summary figure included:** `submission_summary.svg` is saved in the repository (and `Challenge.m` exports `submission_summary.png`).
- [ ] **Final submission logistics:** Confirm the official submission upload format/portal with the DIRISA organisers, revoke any temporary GitHub personal access tokens used during development, and retain local backup copies of `Challenge.m`, `submission.csv`, `README.md`, and `AI_usage_statement.md`.
