# AI Usage and Learning Resources Statement
**DIRISA MATLAB Challenge 2026** | **Team OptiMinds — Sol Plaatje University**

## 1. AI Tools Used

| Tool | Purpose |
|---|---|
| **ChatGPT (OpenAI)** & **Claude (Anthropic)** | Breaking down the challenge brief, planning the modelling workflow, explaining MATLAB functions (`readtable`, `groupsummary`, `cvpartition`, `fitglm`, `perfcurve`) and logistic calibration, and reviewing documentation clarity. |
| **MATLAB Copilot** | Inline MATLAB Online syntax suggestions, plotting assistance, and debugging runtime or solver warnings. |
| **Gemini / Antigravity (Google)** | Final pre-submission audit against the challenge brief and project report, adding self-explanatory documentation comments and portable data-path handling to `Challenge.m`, generating the submission summary figure, aligning the 1-page `README.md`, and building the interactive Streamlit portfolio & qualification app. |

## 2. Academic & Independent Learning Resources

- **Introduction to Computational Mathematics (Sol Plaatje University):** Applied MATLAB programming and mathematical analysis skills from coursework for data inspection, transformations, and profit equations.
- **MATLAB Works YouTube Tutorials:** Strengthened practical understanding of MATLAB tables, cross-validation, and visualization workflows.

## 3. How AI Outputs Were Checked, Corrected, and Adapted

All AI suggestions were treated as starting points and independently verified against our data and challenge rules in MATLAB Online and Python:

1. **Corrected an early tenure misreading:** After inspecting the actual `groupsummary` tenure-band default table (`< 6` months: `27.3%` vs `>= 6` months: `~17%`), we rejected a linear tenure interpretation and engineered the step indicator `is_new`.
2. **Evaluated and dropped `log1p` features:** Although `log1p` reduced skewness (`2.79 -> 0.27` for balance; `1.89 -> 0.00` for ARPU), 5-fold cross-validation showed slightly lower AUC (`0.7509` with logs vs `0.7512` without), so we removed them.
3. **Diagnosed and fixed solver warnings:** We traced `fitglm` iteration-limit warnings to near-collinearity (`r = 0.9988`) between `num_late_payments_12m` and `late_capped`, and retained only `late_capped` (`CV AUC = 0.7517`, zero warnings).
4. **Verified calibration and budget math:** Out-of-fold probabilities were checked across 10 risk deciles (max gap `1.6 pp`), and `submission.csv` was audited against all constraints (`2,000` rows, `R999,886 <= R1,000,000`, `L_i in [100, L_max]`, `n_i in {0, 6, 12}`) plus independently cross-checked via IRLS in Python (max `p_i` difference `4.22e-15`).
5. **Fixed script portability:** Added automatic fallback in `Challenge.m` to read `train.csv` and `test.csv` from either `./data/` or the root folder, and added case-insensitive `contract_type` normalization.

## 4. Team Responsibility

Team OptiMinds executed the code, interpreted every validation and calibration output, made all final modelling and lending decisions, and takes full responsibility for all submitted deliverables.
