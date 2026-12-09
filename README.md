# DIRISA MATLAB Challenge 2026 — Loan Default Prediction & Lending Optimization

**Short-term telco credit scoring and R1,000,000 portfolio profit maximization in MATLAB**, paired with an interactive Streamlit portfolio & client qualification dashboard: [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://load-predictor.streamlit.app/) ([Live Dashboard](https://load-predictor.streamlit.app/) · `streamlit run streamlit_app.py` locally).

### Team OptiMinds (Sol Plaatje University)

| Team Member | GitHub Profile | Program |
|---|---|---|
| Siyabonga José Ndzobondzobo | [SiyaJNdzobs](https://github.com/SiyaJNdzobs) | ICT |
| Lehlogonolo Mothibi | [LEHLOGONOLO09](https://github.com/LEHLOGONOLO09) | Computer Science |
| Machuene Des Rakobela | [Des-star-droid](https://github.com/Des-star-droid) | ICT |
| Seraphine Mutwambaka Bharula | [Starfire-star](https://github.com/Starfire-star) | Computer Science |
| Simamkele Jokose | [Princess24-maker](https://github.com/Princess24-maker) | ICT |
| Jodeane Kyle Bee | [Jodeane](https://github.com/Jodeane) | ICT |

---

## 1. Preprocessing & Feature Engineering
- **Data Integrity:** Checked `train.csv` (`10,000` rows, `18.88%` default rate) and `test.csv` (`2,000` rows); zero missing values.
- **Encoding & Engineered Features:** Converted `contract_type` to `is_prepaid` (`0/1`), added `is_new` (`tenure_months < 6`, capturing the `27.3%` vs `~17%` early-tenure default step), `balance_ratio` (`outstanding_balance / monthly_arpu`), and `late_capped` (`min(num_late_payments_12m, 4)` to stabilize sparse counts `5–7`).
- **Feature Selection:** Dropped `log1p(outstanding_balance)` and `log1p(monthly_arpu)` (no CV AUC improvement) and dropped raw `num_late_payments_12m` (`r = 0.9988` with `late_capped`, which caused `fitglm` solver warnings).

## 2. Predictive Model & Validation
- **Model:** Binomial logistic regression (`fitglm`) on **9 features** (`monthly_arpu`, `tenure_months`, `late_capped`, `days_since_last_payment`, `outstanding_balance`, `complaints_count`, `is_prepaid`, `is_new`, `balance_ratio`).
- **Validation (5-Fold Stratified CV):** Achieved **AUC = 0.7517** (outperforming the 7-feature baseline `0.7388` across every fold, and an earlier boosted-tree split `0.689`).
- **Calibration:** Across 10 out-of-fold risk deciles, mean predicted probabilities stayed within `1.6 pp` of observed default rates (`18.9%` overall). Fitted on all `10,000` rows with zero warnings; test `p_i` ranges `0.0335–0.9084` (mean `0.1926`).

## 3. Decision Rules & Portfolio Results
- **Eligibility & Profit:** Set `L_max = min(2 * monthly_arpu, R10,000)` and evaluated expected profit `L*(0.20 - 0.05)*(n/12) - p_i*L*(1 - 0.30) - R30` for `n in {6, 12}` months (selecting the higher-profit term and excluding offers with `profit <= 0` or `L_max < R100`).
- **Budget Allocation:** Ranked `1,136` profitable offers (`R1,413,202` requested) by `expected_profit / L_i` descending and funded greedily within the **R1,000,000** pool -> **763 funded loans**, **R999,886 disbursed** (`R114` unallocated), **R67,813 expected profit** (validated against all submission constraints).

**Files:** `Challenge.m` · `submission.csv` · `submission_summary.svg` · [Full Project Report](PROJECT_REPORT.md) · [AI Usage Statement](AI_usage_statement.md) · `streamlit_app.py` · `requirements.txt`
