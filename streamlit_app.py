"""
DIRISA MATLAB Challenge 2026 — Interactive Loan Portfolio & Credit Qualification App
Team OptiMinds | Sol Plaatje University

Replicates the MATLAB `fitglm` binomial logistic regression pipeline on `data/train.csv`
and `data/test.csv`, optimizes the R1,000,000 lending pool by profit per rand, displays
the submission risk/loan distributions, and provides per-client credit history inspection
with counterfactual qualification guidance.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Loan Portfolio & Qualification — Team OptiMinds",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEAT_FINAL = [
    "monthly_arpu",
    "tenure_months",
    "late_capped",
    "days_since_last_payment",
    "outstanding_balance",
    "complaints_count",
    "is_prepaid",
    "is_new",
    "balance_ratio",
]

FEAT_LABELS = {
    "late_capped": "Late payments (capped at 4)",
    "balance_ratio": "Balance / ARPU ratio",
    "is_new": "New customer (< 6 months)",
    "days_since_last_payment": "Days since last payment",
    "complaints_count": "Service complaints",
    "is_prepaid": "Prepaid contract",
    "monthly_arpu": "Monthly ARPU",
    "tenure_months": "Tenure (months)",
    "outstanding_balance": "Outstanding balance",
}

CALIBRATION_DECILES = pd.DataFrame(
    [
        {"decile": 1, "mean_pred": 0.0488, "mean_actual": 0.044},
        {"decile": 2, "mean_pred": 0.0674, "mean_actual": 0.058},
        {"decile": 3, "mean_pred": 0.0856, "mean_actual": 0.085},
        {"decile": 4, "mean_pred": 0.1051, "mean_actual": 0.112},
        {"decile": 5, "mean_pred": 0.1253, "mean_actual": 0.109},
        {"decile": 6, "mean_pred": 0.1513, "mean_actual": 0.156},
        {"decile": 7, "mean_pred": 0.1886, "mean_actual": 0.195},
        {"decile": 8, "mean_pred": 0.2399, "mean_actual": 0.245},
        {"decile": 9, "mean_pred": 0.3261, "mean_actual": 0.323},
        {"decile": 10, "mean_pred": 0.5499, "mean_actual": 0.561},
    ]
)


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["contract_clean"] = out["contract_type"].astype(str).str.strip().str.lower()
    out["is_prepaid"] = (out["contract_clean"] == "prepaid").astype(float)
    out["is_new"] = (out["tenure_months"] < 6).astype(float)
    out["balance_ratio"] = out["outstanding_balance"] / np.maximum(out["monthly_arpu"], 1.0)
    out["late_capped"] = np.minimum(out["num_late_payments_12m"], 4).astype(float)
    return out


def _fit_logistic_irls(X: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-10) -> np.ndarray:
    """Fit binomial logistic regression via Iteratively Reweighted Least Squares (matches MATLAB fitglm)."""
    Xb = np.column_stack([np.ones(X.shape[0]), X])
    beta = np.zeros(Xb.shape[1])
    for _ in range(max_iter):
        eta = np.clip(Xb @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        z = eta + (y - p) / w
        Xw = Xb * w[:, None]
        beta_new = np.linalg.solve(Xw.T @ Xb, Xw.T @ z)
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    return beta


@st.cache_data(show_spinner=False)
def load_model_and_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    train_path = os.path.join(data_dir, "train.csv") if os.path.exists(os.path.join(data_dir, "train.csv")) else os.path.join(base_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv") if os.path.exists(os.path.join(data_dir, "test.csv")) else os.path.join(base_dir, "test.csv")
    sub_path = os.path.join(base_dir, "submission.csv")

    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path)
    train_df = _engineer_features(train_raw)
    test_df = _engineer_features(test_raw)

    beta = _fit_logistic_irls(train_df[FEAT_FINAL].values, train_df["label_default_12m"].values)
    train_means = {col: float(train_df[col].mean()) for col in FEAT_FINAL}

    Xb_test = np.column_stack([np.ones(len(test_df)), test_df[FEAT_FINAL].values])
    p_model = 1.0 / (1.0 + np.exp(-np.clip(Xb_test @ beta, -30.0, 30.0)))

    # Use official MATLAB submission.csv p_i when aligned (numerical diff < 1e-12)
    if os.path.exists(sub_path):
        sub_df = pd.read_csv(sub_path)
        if len(sub_df) == len(test_df) and np.max(np.abs(sub_df["p_i"].values - p_model)) < 1e-10:
            test_df["p_i"] = sub_df["p_i"].values
        else:
            test_df["p_i"] = p_model
    else:
        test_df["p_i"] = p_model

    return test_df, beta, train_means, float(train_df["label_default_12m"].mean())


def evaluate_portfolio(
    test_df: pd.DataFrame,
    pool: float = 1_000_000.0,
    apr: float = 0.20,
    cof: float = 0.05,
    rr: float = 0.30,
    orig: float = 30.0,
) -> tuple[pd.DataFrame, dict]:
    df = test_df.copy()
    lmax = np.minimum(2.0 * df["monthly_arpu"].values, 10_000.0)
    p = df["p_i"].values

    prof6 = lmax * (apr - cof) * 0.5 - p * lmax * (1.0 - rr) - orig
    prof12 = lmax * (apr - cof) * 1.0 - p * lmax * (1.0 - rr) - orig
    best_prof = np.maximum(prof6, prof12)
    best_term = np.where(prof12 >= prof6, 12, 6)
    ppr = best_prof / np.maximum(lmax, 1.0)

    offer_mask = (best_prof > 0.0) & (lmax >= 100.0)
    cand_idx = np.where(offer_mask)[0]
    order = cand_idx[np.argsort(-ppr[cand_idx])]

    funded = np.zeros(len(df), dtype=bool)
    rank = np.full(len(df), np.nan)
    remaining = float(pool)
    for r, idx in enumerate(order, start=1):
        rank[idx] = r
        if lmax[idx] <= remaining:
            funded[idx] = True
            remaining -= float(lmax[idx])

    L_i = np.where(funded, lmax, 0.0)
    n_i = np.where(funded, best_term, 0)
    status = np.where(funded, "Funded", np.where(offer_mask, "Waitlisted (Pool Cap)", "Declined"))

    margin12 = apr - cof
    loss_coef = 1.0 - rr
    cutoff_ppr = float(np.min(ppr[funded])) if np.any(funded) else 0.0
    p_breakeven = np.where(lmax > orig / max(margin12, 1e-6), np.maximum(0.0, (margin12 - orig / lmax) / loss_coef), 0.0)
    denom_pool = margin12 - cutoff_ppr
    p_pool = np.where(
        (denom_pool > 1e-6) & (lmax > orig / max(denom_pool, 1e-6)),
        np.maximum(0.0, (denom_pool - orig / lmax) / loss_coef),
        0.0,
    )

    df["L_max"] = lmax
    df["L_i"] = L_i
    df["n_i"] = n_i
    df["profit_6m"] = prof6
    df["profit_12m"] = prof12
    df["best_profit"] = best_prof
    df["best_term"] = best_term
    df["profit_per_rand"] = ppr
    df["offer_rank"] = rank
    df["status"] = status
    df["p_breakeven"] = p_breakeven
    df["p_pool_cutoff"] = p_pool

    summary = {
        "pool": pool,
        "disbursed": float(np.sum(L_i)),
        "remaining": float(remaining),
        "funded_count": int(np.sum(funded)),
        "waitlisted_count": int(np.sum(offer_mask & (~funded))),
        "declined_count": int(np.sum(~offer_mask)),
        "profitable_count": int(np.sum(offer_mask)),
        "profitable_requested": float(np.sum(lmax[offer_mask])),
        "expected_profit": float(np.sum(best_prof[funded])),
        "cutoff_ppr": cutoff_ppr,
        "mean_funded_loan": float(np.mean(L_i[funded])) if np.any(funded) else 0.0,
        "mean_pi_all": float(np.mean(p)),
        "mean_pi_funded": float(np.mean(p[funded])) if np.any(funded) else 0.0,
    }
    return df, summary


def score_single_profile(
    beta: np.ndarray,
    arpu: float,
    tenure: float,
    contract_clean: str,
    late: int,
    days: int,
    balance: float,
    complaints: int,
    apr: float,
    cof: float,
    rr: float,
    orig: float,
    cutoff_ppr: float,
) -> dict:
    is_prepaid = 1.0 if contract_clean.lower() == "prepaid" else 0.0
    is_new = 1.0 if tenure < 6 else 0.0
    late_capped = float(min(late, 4))
    bal_ratio = float(balance) / max(float(arpu), 1.0)
    vec = np.array(
        [
            1.0,
            float(arpu),
            float(tenure),
            late_capped,
            float(days),
            float(balance),
            float(complaints),
            is_prepaid,
            is_new,
            bal_ratio,
        ]
    )
    eta = float(np.clip(vec @ beta, -30.0, 30.0))
    p = float(1.0 / (1.0 + np.exp(-eta)))
    lmax = min(2.0 * float(arpu), 10_000.0)
    prof6 = lmax * (apr - cof) * 0.5 - p * lmax * (1.0 - rr) - orig
    prof12 = lmax * (apr - cof) * 1.0 - p * lmax * (1.0 - rr) - orig
    best_prof = max(prof6, prof12)
    best_term = 12 if prof12 >= prof6 else 6
    ppr = best_prof / max(lmax, 1.0)
    if best_prof > 0.0 and lmax >= 100.0:
        verdict = "Funded" if ppr >= cutoff_ppr else "Waitlisted (Pool Cap)"
    else:
        verdict = "Declined"
    return {
        "p": p,
        "lmax": lmax,
        "prof6": prof6,
        "prof12": prof12,
        "best_prof": best_prof,
        "best_term": best_term,
        "ppr": ppr,
        "verdict": verdict,
        "vec": vec[1:],
    }


def qualification_roadmap(row: pd.Series, beta: np.ndarray, params: dict, cutoff_ppr: float) -> list[str]:
    status = row["status"]
    if status == "Funded":
        margin_pp = (row["p_breakeven"] - row["p_i"]) * 100.0
        return [
            f"**Approved for Provision:** Offer **R{row['L_i']:,.0f}** over **{int(row['n_i'])} months** (Rank **#{int(row['offer_rank'])}** in funded portfolio).",
            f"**Safety Margin:** Predicted default risk (**{row['p_i']:.2%}**) is **{margin_pp:.1f} pp below** the loan break-even ceiling (**{row['p_breakeven']:.2%}**).",
            f"**Disbursement Steps:** Confirm customer acceptance, deduct R{params['orig']:.0f} origination cost, and activate {int(row['n_i'])}-month repayment billing.",
        ]

    arpu = float(row["monthly_arpu"])
    ten = int(row["tenure_months"])
    ct = str(row["contract_clean"])
    late = int(row["num_late_payments_12m"])
    days = int(row["days_since_last_payment"])
    bal = float(row["outstanding_balance"])
    comp = int(row["complaints_count"])
    p = float(row["p_i"])
    lmax = float(row["L_max"])

    actions: list[str] = []
    if status == "Waitlisted (Pool Cap)":
        actions.append(
            f"**Already Profitable (Rank #{int(row['offer_rank'])}):** Generates **R{row['best_profit']:,.2f}** expected profit ({row['profit_per_rand']*100:.2f}%/R), just below the R{params['pool']:,.0f} pool cutoff ({cutoff_ppr*100:.2f}%/R)."
        )
        actions.append(
            f"**Risk Target at R{lmax:,.0f}:** Lower predicted default risk from **{p:.2%} → ≤ {row['p_pool_cutoff']:.2%}** (or allocate additional capital pool beyond R{params['pool']:,.0f})."
        )
    else:
        if lmax <= params["orig"] / max(params["apr"] - params["cof"], 1e-6):
            actions.append(
                f"**Loan Size Too Small for R{params['orig']:.0f} Fee:** Maximum eligible loan (**R{lmax:,.0f}** = 2 × ARPU) cannot recover the fixed origination fee even at 0% default risk (requires L_max > R{params['orig'] / (params['apr'] - params['cof']):,.0f})."
            )
        else:
            gap_pp = (p - row["p_breakeven"]) * 100.0
            actions.append(
                f"**Break-Even Risk Gap:** Default risk (**{p:.2%}**) exceeds the 12-month break-even ceiling (**{row['p_breakeven']:.2%}**) by **{gap_pp:.1f} pp**. To enter the Funded tier, risk must drop to **≤ {row['p_pool_cutoff']:.2%}**."
            )

    candidates: list[tuple[int, str]] = []
    if late > 0:
        for target_late in range(late - 1, -1, -1):
            res = score_single_profile(beta, arpu, ten, ct, target_late, days, bal, comp, params["apr"], params["cof"], params["rr"], params["orig"], cutoff_ppr)
            if res["verdict"] == "Funded" or (status == "Declined" and res["best_prof"] > 0):
                tag = "**qualifies for Funded Tier**" if res["verdict"] == "Funded" else "reaches break-even profit"
                candidates.append((1 if res["verdict"] == "Funded" else 2, f"Reduce 12-month late payments from **{late} → {target_late}** (risk {p:.2%} → **{res['p']:.2%}**, expected profit R{res['best_prof']:,.2f} — {tag})."))
                break

    if ten < 6:
        res = score_single_profile(beta, arpu, 6, ct, late, days, bal, comp, params["apr"], params["cof"], params["rr"], params["orig"], cutoff_ppr)
        tag = "**qualifies for Funded Tier**" if res["verdict"] == "Funded" else f"profit R{res['best_prof']:,.2f}"
        candidates.append((1 if res["verdict"] == "Funded" else 3, f"Reach **6+ months tenure** (currently {ten}m; removes the early-tenure penalty and shifts risk {p:.2%} → **{res['p']:.2%}**, {tag})."))

    if bal > 0:
        target_bal = None
        step = max(10.0, bal / 25.0)
        for b in np.arange(bal, -0.01, -step):
            b_val = max(0.0, float(b))
            res = score_single_profile(beta, arpu, ten, ct, late, days, b_val, comp, params["apr"], params["cof"], params["rr"], params["orig"], cutoff_ppr)
            if res["verdict"] == "Funded":
                target_bal = round(b_val)
                break
        if target_bal is not None:
            candidates.append((1, f"Pay down outstanding balance from **R{bal:,.0f} → ≤ R{target_bal:,.0f}** (lowers balance-to-ARPU ratio and enters the **Funded Tier**)."))
        else:
            res_zero = score_single_profile(beta, arpu, ten, ct, late, days, 0.0, comp, params["apr"], params["cof"], params["rr"], params["orig"], cutoff_ppr)
            if res_zero["best_prof"] > 0 and status == "Declined":
                candidates.append((2, f"Clear outstanding balance (**R{bal:,.0f} → R0**) to lower risk to **{res_zero['p']:.2%}** and reach **R{res_zero['best_prof']:,.2f}** profit."))

    if days > 15:
        res_days = score_single_profile(beta, arpu, ten, ct, late, 7, bal, comp, params["apr"], params["cof"], params["rr"], params["orig"], cutoff_ppr)
        if res_days["verdict"] == "Funded" or (status == "Declined" and res_days["best_prof"] > 0):
            candidates.append((1 if res_days["verdict"] == "Funded" else 2, f"Make a recent payment/top-up (**{days} → ≤ 7 days** since last payment; shifts risk to **{res_days['p']:.2%}**, profit R{res_days['best_prof']:,.2f})."))

    if comp > 0:
        res_comp = score_single_profile(beta, arpu, ten, ct, late, days, bal, 0, params["apr"], params["cof"], params["rr"], params["orig"], cutoff_ppr)
        if res_comp["p"] < p - 0.01:
            candidates.append((2 if res_comp["verdict"] == "Funded" else 3, f"Resolve service complaints (**{comp} → 0** lowers risk from {p:.2%} to **{res_comp['p']:.2%}**)."))

    denom = (params["apr"] - params["cof"]) - (1.0 - params["rr"]) * p - cutoff_ppr
    if denom > 0.005 and lmax < 10_000:
        req_l = int(np.ceil(params["orig"] / denom))
        req_arpu = int(np.ceil(req_l / 2.0))
        if req_arpu > arpu and req_arpu <= 5000:
            candidates.append((2, f"Increase monthly ARPU from **R{arpu:,.0f} → R{req_arpu:,.0f}** (raises L_max to R{req_l:,.0f}, diluting the R{params['orig']:.0f} fee past the {cutoff_ppr*100:.2f}%/R cutoff)."))

    candidates.sort(key=lambda item: item[0])
    for _, text in candidates[:4]:
        actions.append(text)

    if not any(score == 1 for score, _ in candidates):
        combined = score_single_profile(beta, arpu, max(ten, 6), ct, 0, min(days, 7), min(bal, arpu * 0.2), 0, params["apr"], params["cof"], params["rr"], params["orig"], cutoff_ppr)
        verdict_note = "qualifies for Funded Tier" if combined["verdict"] == "Funded" else "test higher ARPU in the simulator below"
        actions.append(
            f"**Combined Rehabilitation Path:** Zero late payments, ≥ 6m tenure, recent payment (≤ 7d), and low balance reduces risk to **{combined['p']:.2%}** (R{combined['best_prof']:,.2f} profit — {verdict_note})."
        )

    return actions


# --- Main App ---
test_base, beta, train_means, base_default_rate = load_model_and_data()

with st.sidebar:
    st.markdown("### Portfolio Policy Controls")
    st.caption("Defaults match the official DIRISA MATLAB Challenge 2026 rules.")
    if st.button("Reset to Challenge Defaults", width="stretch"):
        st.session_state["pool_val"] = 1_000_000
        st.session_state["apr_val"] = 20.0
        st.session_state["cof_val"] = 5.0
        st.session_state["rr_val"] = 30.0
        st.session_state["orig_val"] = 30.0

    pool_input = float(st.number_input("Capital Pool (R)", min_value=100_000, max_value=2_000_000, value=1_000_000, step=50_000, key="pool_val"))
    apr_input = float(st.slider("Annual Interest Rate (APR %)", 10.0, 35.0, 20.0, 0.5, key="apr_val")) / 100.0
    cof_input = float(st.slider("Cost of Funds (%)", 1.0, 15.0, 5.0, 0.5, key="cof_val")) / 100.0
    rr_input = float(st.slider("Default Recovery Rate (%)", 0.0, 60.0, 30.0, 1.0, key="rr_val")) / 100.0
    orig_input = float(st.number_input("Origination Cost per Loan (R)", min_value=0.0, max_value=200.0, value=30.0, step=5.0, key="orig_val"))

    st.divider()
    st.markdown("**Team OptiMinds (Sol Plaatje University)**")
    st.caption("Model: 9-feature `fitglm` binomial logistic regression | 5-Fold CV AUC: `0.7517` | Calibration max gap: `1.6 pp`")

params = {"pool": pool_input, "apr": apr_input, "cof": cof_input, "rr": rr_input, "orig": orig_input}
df, summary = evaluate_portfolio(test_base, pool=pool_input, apr=apr_input, cof=cof_input, rr=rr_input, orig=orig_input)

st.title("DIRISA MATLAB Challenge 2026 — Loan Portfolio & Qualification")
st.caption(
    "Maximizing expected portfolio profit under a fixed lending budget using calibrated default risk predictions (`Team OptiMinds · Sol Plaatje University`)."
)

# KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Capital Pool Deployed",
    f"R{summary['disbursed']:,.0f}",
    f"{summary['disbursed']/pool_input*100:.2f}% of R{pool_input:,.0f} (R{summary['remaining']:,.0f} left)",
)
k2.metric(
    "Maximized Expected Profit",
    f"R{summary['expected_profit']:,.2f}",
    f"{summary['expected_profit']/max(summary['disbursed'],1)*100:.2f}% return · Cutoff ≥ {summary['cutoff_ppr']*100:.2f}%/R",
)
k3.metric(
    "Funded Loans (12m Term)",
    f"{summary['funded_count']} / {len(df)}",
    f"{summary['waitlisted_count']} waitlisted (pool cap) · {summary['declined_count']} declined",
)
k4.metric(
    "Avg Funded Loan & Risk",
    f"R{summary['mean_funded_loan']:,.0f}",
    f"Mean p_i: {summary['mean_pi_funded']:.2%} funded vs {summary['mean_pi_all']:.2%} all",
)

tab_clients, tab_overview, tab_scorer = st.tabs(
    ["Client List & Qualification", "Portfolio Charts (Optional Figure & Profit Curve)", "Score New Applicant"]
)

# =====================================================================
# TAB 1: CLIENT DIRECTORY, CLICK-TO-INSPECT, QUALIFICATION & SIMULATOR
# =====================================================================
with tab_clients:
    c1, c2, c3, c4, c5 = st.columns([1.4, 1.4, 1.1, 1.1, 1.4])
    with c1:
        status_filter = st.selectbox(
            "Provision Status",
            ["All (2,000)", f"Funded ({summary['funded_count']})", f"Waitlisted — Pool Cap ({summary['waitlisted_count']})", f"Declined ({summary['declined_count']})"],
        )
    with c2:
        search_id = st.text_input("Search Customer ID", placeholder="e.g. 10002 or 10450")
    with c3:
        contract_filter = st.selectbox("Contract Type", ["All", "Postpaid", "Prepaid"])
    with c4:
        tenure_filter = st.selectbox("Tenure Band", ["All", "New (< 6m)", "Established (≥ 6m)"])
    with c5:
        sort_by = st.selectbox(
            "Sort Order",
            ["Profit / Rand (High → Low)", "Customer ID (Asc)", "Expected Profit (High → Low)", "Default Risk p_i (Low → High)", "Loan Offer L_i (High → Low)"],
        )

    filt = df.copy()
    if status_filter.startswith("Funded"):
        filt = filt[filt["status"] == "Funded"]
    elif status_filter.startswith("Waitlisted"):
        filt = filt[filt["status"] == "Waitlisted (Pool Cap)"]
    elif status_filter.startswith("Declined"):
        filt = filt[filt["status"] == "Declined"]

    if contract_filter != "All":
        filt = filt[filt["contract_clean"] == contract_filter.lower()]
    if tenure_filter == "New (< 6m)":
        filt = filt[filt["tenure_months"] < 6]
    elif tenure_filter == "Established (≥ 6m)":
        filt = filt[filt["tenure_months"] >= 6]
    if search_id.strip():
        filt = filt[filt["customer_id"].astype(str).str.contains(search_id.strip(), regex=False)]

    if sort_by.startswith("Profit / Rand"):
        filt = filt.sort_values("profit_per_rand", ascending=False)
    elif sort_by.startswith("Customer ID"):
        filt = filt.sort_values("customer_id", ascending=True)
    elif sort_by.startswith("Expected Profit"):
        filt = filt.sort_values("best_profit", ascending=False)
    elif sort_by.startswith("Default Risk"):
        filt = filt.sort_values("p_i", ascending=True)
    else:
        filt = filt.sort_values(["L_i", "L_max"], ascending=[False, False])

    filt = filt.reset_index(drop=True)

    meta_l, meta_r = st.columns([3, 1])
    meta_l.markdown(f"**Showing {len(filt):,} clients** — click any row below to inspect full credit history and qualification steps.")
    csv_export = filt[
        ["customer_id", "status", "monthly_arpu", "tenure_months", "contract_clean", "num_late_payments_12m", "days_since_last_payment", "outstanding_balance", "complaints_count", "p_i", "L_max", "L_i", "n_i", "best_profit", "profit_per_rand"]
    ].to_csv(index=False).encode("utf-8")
    meta_r.download_button("Download Filtered CSV", data=csv_export, file_name="loan_portfolio_filtered.csv", mime="text/csv", width="stretch")

    display_df = pd.DataFrame(
        {
            "Customer ID": filt["customer_id"],
            "Provision Status": filt["status"],
            "ARPU (R)": filt["monthly_arpu"],
            "Tenure (m)": filt["tenure_months"],
            "Contract": filt["contract_clean"].str.title(),
            "Late Pays": filt["num_late_payments_12m"],
            "Default Risk": (filt["p_i"] * 100).round(2),
            "Loan Offer (R)": filt["L_i"].astype(int),
            "Term (m)": filt["n_i"].astype(int),
            "Exp. Profit (R)": filt["best_profit"].round(2),
            "Profit / Rand (%)": (filt["profit_per_rand"] * 100).round(2),
        }
    )

    event = st.dataframe(
        display_df,
        width="stretch",
        height=340,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "Default Risk": st.column_config.NumberColumn(format="%.2f%%"),
            "ARPU (R)": st.column_config.NumberColumn(format="R%d"),
            "Loan Offer (R)": st.column_config.NumberColumn(format="R%d"),
            "Exp. Profit (R)": st.column_config.NumberColumn(format="R%.2f"),
            "Profit / Rand (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )

    st.divider()

    # Determine selected client (clicked row takes priority, else selectbox)
    if len(filt) > 0:
        selected_rows = event.selection.rows if event and hasattr(event, "selection") else []
        if selected_rows:
            default_cid = int(filt.iloc[selected_rows[0]]["customer_id"])
        else:
            default_cid = int(filt.iloc[0]["customer_id"])

        id_options = filt["customer_id"].astype(int).tolist()
        chosen_cid = st.selectbox(
            "Selected Client for Full Credit Inspection (auto-updates when you click a table row)",
            options=id_options,
            index=id_options.index(default_cid) if default_cid in id_options else 0,
            format_func=lambda cid: f"Customer #{cid} — {filt.loc[filt['customer_id']==cid, 'status'].values[0]}",
        )
        row = df.loc[df["customer_id"] == chosen_cid].iloc[0]

        # Status callout banner
        if row["status"] == "Funded":
            st.success(
                f"**FUNDED** · Customer **#{int(row['customer_id'])}** — Loan Offer **R{row['L_i']:,.0f}** for **{int(row['n_i'])} months** | Rank **#{int(row['offer_rank'])}** of {summary['funded_count']} | Expected Profit **R{row['best_profit']:,.2f}** ({row['profit_per_rand']*100:.2f}%/R)"
            )
        elif row["status"] == "Waitlisted (Pool Cap)":
            st.warning(
                f"**WAITLISTED (BUDGET CAP)** · Customer **#{int(row['customer_id'])}** — Individually profitable (**+R{row['best_profit']:,.2f}** at {row['profit_per_rand']*100:.2f}%/R, Rank **#{int(row['offer_rank'])}** of {summary['profitable_count']}), missed R{pool_input:,.0f} pool cutoff ({summary['cutoff_ppr']*100:.2f}%/R)."
            )
        else:
            st.error(
                f"**DECLINED (UNPROFITABLE)** · Customer **#{int(row['customer_id'])}** — Best expected profit **R{row['best_profit']:,.2f}** | Default Risk **{row['p_i']:.2%}** vs break-even **{row['p_breakeven']:.2%}**."
            )

        left_col, right_col = st.columns([1.05, 1.15])

        with left_col:
            st.subheader("Credit History & Customer Profile")
            prof_table = pd.DataFrame(
                [
                    ("Monthly ARPU", f"R{row['monthly_arpu']:,.0f}"),
                    ("Maximum Eligible Loan (2 × ARPU)", f"R{row['L_max']:,.0f}"),
                    ("Tenure with Telco", f"{int(row['tenure_months'])} months ({'New < 6m' if row['tenure_months'] < 6 else 'Established ≥ 6m'})"),
                    ("Contract Type", row["contract_clean"].title()),
                    ("Late Payments (Last 12m)", f"{int(row['num_late_payments_12m'])} (model capped: {int(row['late_capped'])})"),
                    ("Days Since Last Payment", f"{int(row['days_since_last_payment'])} days"),
                    ("Outstanding Balance", f"R{row['outstanding_balance']:,.0f} ({row['balance_ratio']:.2f}× ARPU)"),
                    ("Service Complaints", f"{int(row['complaints_count'])}"),
                    ("Predicted Default Risk (p_i)", f"{row['p_i']:.2%}"),
                ],
                columns=["Attribute", "Value"],
            )
            st.dataframe(prof_table, width="stretch", hide_index=True)

            st.subheader("6-Month vs 12-Month Loan Economics")
            econ_df = pd.DataFrame(
                [
                    ("Expected Interest (APR)", f"R{row['L_max']*apr_input*0.5:,.2f}", f"R{row['L_max']*apr_input:,.2f}"),
                    ("Expected Principal Loss (p_i × (1-RR))", f"-R{row['p_i']*row['L_max']*(1-rr_input):,.2f}", f"-R{row['p_i']*row['L_max']*(1-rr_input):,.2f}"),
                    ("Cost of Funds", f"-R{row['L_max']*cof_input*0.5:,.2f}", f"-R{row['L_max']*cof_input:,.2f}"),
                    ("Origination Fee", f"-R{orig_input:,.2f}", f"-R{orig_input:,.2f}"),
                    ("Net Expected Profit", f"R{row['profit_6m']:,.2f}", f"R{row['profit_12m']:,.2f}"),
                ],
                columns=["Component (at L_max)", "6 Months", "12 Months"],
            )
            st.dataframe(econ_df, width="stretch", hide_index=True)

        with right_col:
            st.subheader("Logistic Risk Attribution (vs Portfolio Average)")
            contribs = []
            for idx_f, fname in enumerate(FEAT_FINAL):
                delta = float(beta[idx_f + 1]) * (float(row[fname]) - train_means[fname])
                contribs.append({"Feature": FEAT_LABELS[fname], "LogOddsDelta": delta})
            cdf = pd.DataFrame(contribs).sort_values("LogOddsDelta", key=lambda s: np.abs(s), ascending=True)
            fig_attr = go.Figure(
                go.Bar(
                    x=cdf["LogOddsDelta"],
                    y=cdf["Feature"],
                    orientation="h",
                    marker_color=["#dc2626" if v > 0 else "#0f766e" for v in cdf["LogOddsDelta"]],
                    text=[f"{v:+.2f}" for v in cdf["LogOddsDelta"]],
                    textposition="outside",
                )
            )
            fig_attr.update_layout(
                height=280,
                margin=dict(l=10, r=30, t=10, b=20),
                xaxis_title="Log-Odds Contribution vs Average Customer",
                yaxis_title="",
                plot_bgcolor="white",
            )
            st.plotly_chart(fig_attr, width="stretch")

            st.subheader("Provision Action" if row["status"] == "Funded" else "What This Client Needs to Qualify")
            for step in qualification_roadmap(row, beta, params, summary["cutoff_ppr"]):
                st.markdown(f"- {step}")

        # Live What-If Simulator
        with st.expander("Interactive What-If Qualification Simulator (Live `fitglm` Re-Scoring)", expanded=False):
            s1, s2, s3, s4 = st.columns(4)
            sim_late = s1.number_input("Late Payments (12m)", 0, 12, int(row["num_late_payments_12m"]), key=f"sl_{chosen_cid}")
            sim_ten = s2.number_input("Tenure (months)", 1, 240, int(row["tenure_months"]), key=f"st_{chosen_cid}")
            sim_days = s3.number_input("Days Since Payment", 0, 180, int(row["days_since_last_payment"]), key=f"sd_{chosen_cid}")
            sim_bal = s4.number_input("Outstanding Balance (R)", 0, 20000, int(row["outstanding_balance"]), step=25, key=f"sb_{chosen_cid}")
            s5, s6, s7 = st.columns(3)
            sim_arpu = s5.number_input("Monthly ARPU (R)", 50, 10000, int(row["monthly_arpu"]), step=25, key=f"sa_{chosen_cid}")
            sim_comp = s6.number_input("Complaints", 0, 10, int(row["complaints_count"]), key=f"sc_{chosen_cid}")
            sim_ct = s7.selectbox("Contract Type", ["postpaid", "prepaid"], index=0 if row["contract_clean"] == "postpaid" else 1, key=f"sct_{chosen_cid}")

            sim_res = score_single_profile(
                beta, sim_arpu, sim_ten, sim_ct, sim_late, sim_days, sim_bal, sim_comp,
                apr_input, cof_input, rr_input, orig_input, summary["cutoff_ppr"],
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Simulated Risk (p_i)", f"{sim_res['p']:.2%}", f"{(sim_res['p']-row['p_i'])*100:+.2f} pp")
            m2.metric("Eligible L_max", f"R{sim_res['lmax']:,.0f}")
            m3.metric("Simulated Profit", f"R{sim_res['best_prof']:,.2f}", f"Best term: {sim_res['best_term']}m")
            m4.metric("Qualification Verdict", sim_res["verdict"])

# =====================================================================
# TAB 2: OPTIONAL CHALLENGE FIGURE, PROFIT FRONTIER & CALIBRATION
# =====================================================================
with tab_overview:
    ch1, ch2 = st.columns(2)

    with ch1:
        st.subheader("Distribution of Predicted Default Risk (p_i)")
        fig_pi = go.Figure()
        for status_name, color in [
            ("Funded", "#0f766e"),
            ("Waitlisted (Pool Cap)", "#f59e0b"),
            ("Declined", "#cbd5e1"),
        ]:
            sub_vals = df.loc[df["status"] == status_name, "p_i"]
            fig_pi.add_trace(
                go.Histogram(
                    x=sub_vals,
                    xbins=dict(start=0.0, end=0.93, size=0.03),
                    name=f"{status_name} ({len(sub_vals)})",
                    marker_color=color,
                )
            )
        asymptotic_be = (apr_input - cof_input) / (1.0 - rr_input)
        fig_pi.add_vline(
            x=asymptotic_be,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"Asymptotic break-even ({asymptotic_be:.1%})",
            annotation_position="top right",
        )
        fig_pi.update_layout(
            barmode="stack",
            height=360,
            xaxis_title="Predicted 12-Month Default Probability (p_i)",
            yaxis_title="Test Customers",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=35, b=35),
        )
        st.plotly_chart(fig_pi, width="stretch")

    with ch2:
        st.subheader("Distribution of Accepted Loan Amounts (L_i)")
        funded_loans = df.loc[df["status"] == "Funded", "L_i"]
        fig_l = go.Figure(
            go.Histogram(
                x=funded_loans,
                xbins=dict(start=0, end=7500, size=300),
                marker_color="#1d4ed8",
                name="Funded Loans",
            )
        )
        if len(funded_loans) > 0:
            fig_l.add_vline(
                x=float(funded_loans.mean()),
                line_dash="dash",
                line_color="#0f172a",
                annotation_text=f"Mean: R{funded_loans.mean():,.0f}",
                annotation_position="top right",
            )
        fig_l.update_layout(
            height=360,
            xaxis_title="Accepted Loan Amount L_i (Rands, 12-Month Term)",
            yaxis_title="Funded Loans",
            margin=dict(l=20, r=20, t=35, b=35),
        )
        st.plotly_chart(fig_l, width="stretch")

    ch3, ch4 = st.columns([1.25, 1.0])
    with ch3:
        st.subheader("Capital Pool Profit Maximization Curve (Profit/Rand Ranking)")
        ranked = df[df["offer_rank"].notna()].sort_values("offer_rank")
        funded_ranked = ranked[ranked["status"] == "Funded"].copy()
        wait_ranked = ranked[ranked["status"] != "Funded"].copy()
        funded_ranked["cum_cap"] = funded_ranked["L_i"].cumsum()
        funded_ranked["cum_prof"] = funded_ranked["best_profit"].cumsum()

        fig_curve = go.Figure()
        fig_curve.add_trace(
            go.Scatter(
                x=[0.0] + funded_ranked["cum_cap"].tolist(),
                y=[0.0] + funded_ranked["cum_prof"].tolist(),
                mode="lines",
                fill="tozeroy",
                line=dict(color="#0f766e", width=3),
                name="Funded Portfolio",
            )
        )
        if len(wait_ranked) > 0 and len(funded_ranked) > 0:
            last_cap = float(funded_ranked["cum_cap"].iloc[-1])
            last_prof = float(funded_ranked["cum_prof"].iloc[-1])
            wait_cum_cap = last_cap + wait_ranked["L_max"].cumsum()
            wait_cum_prof = last_prof + wait_ranked["best_profit"].cumsum()
            fig_curve.add_trace(
                go.Scatter(
                    x=[last_cap] + wait_cum_cap.tolist(),
                    y=[last_prof] + wait_cum_prof.tolist(),
                    mode="lines",
                    line=dict(color="#f59e0b", width=2, dash="dash"),
                    name="Unfunded Profitable Demand",
                )
            )
        fig_curve.add_vline(x=pool_input, line_dash="dot", line_color="#0f172a", annotation_text=f"Pool: R{pool_input:,.0f}")
        fig_curve.update_layout(
            height=340,
            xaxis_title="Cumulative Capital Ranked by Profit / Rand (Rands)",
            yaxis_title="Cumulative Expected Profit (Rands)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=35, b=35),
        )
        st.plotly_chart(fig_curve, width="stretch")

    with ch4:
        st.subheader("10-Decile Out-of-Fold Calibration (n = 10,000)")
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Bar(x=[f"D{d}" for d in CALIBRATION_DECILES["decile"]], y=CALIBRATION_DECILES["mean_pred"] * 100, name="Mean Predicted (%)", marker_color="#1d4ed8"))
        fig_cal.add_trace(go.Bar(x=[f"D{d}" for d in CALIBRATION_DECILES["decile"]], y=CALIBRATION_DECILES["mean_actual"] * 100, name="Actual Default (%)", marker_color="#0f766e"))
        fig_cal.update_layout(
            barmode="group",
            height=340,
            xaxis_title="Out-of-Fold Risk Decile",
            yaxis_title="Default Rate (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=35, b=35),
        )
        st.plotly_chart(fig_cal, width="stretch")

# =====================================================================
# TAB 3: SCORE A NEW CUSTOMER
# =====================================================================
with tab_scorer:
    st.subheader("Score a New Telco Customer Against the Current Lending Policy")
    n1, n2, n3, n4 = st.columns(4)
    new_arpu = n1.number_input("Monthly ARPU (R)", 50, 10000, 600, step=25, key="new_arpu")
    new_ten = n2.number_input("Tenure (months)", 1, 240, 18, key="new_ten")
    new_ct = n3.selectbox("Contract Type", ["postpaid", "prepaid"], key="new_ct")
    new_late = n4.number_input("Late Payments (12m)", 0, 12, 0, key="new_late")
    n5, n6, n7 = st.columns(3)
    new_days = n5.number_input("Days Since Last Payment", 0, 180, 25, key="new_days")
    new_bal = n6.number_input("Outstanding Balance (R)", 0, 20000, 120, step=25, key="new_bal")
    new_comp = n7.number_input("Service Complaints", 0, 10, 0, key="new_comp")

    new_res = score_single_profile(
        beta, new_arpu, new_ten, new_ct, new_late, new_days, new_bal, new_comp,
        apr_input, cof_input, rr_input, orig_input, summary["cutoff_ppr"],
    )
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Predicted Default Risk (p_i)", f"{new_res['p']:.2%}")
    r2.metric("Maximum Eligible Loan", f"R{new_res['lmax']:,.0f}")
    r3.metric("Expected Profit (Best Term)", f"R{new_res['best_prof']:,.2f}", f"{new_res['best_term']} months")
    r4.metric("Provision Verdict", new_res["verdict"])
