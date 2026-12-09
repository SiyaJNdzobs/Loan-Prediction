%% DIRISA: MATLAB Challenge 2026 — Loan Default Prediction & Portfolio Allocation
% Team OptiMinds | Sol Plaatje University
%
% Objective:
%   Predict 12-month loan default probability (p_i) for 2,000 test telco
%   customers using train.csv (10,000 labeled customers), then choose loan
%   offers (L_i in [100, L_max], term n_i in {6, 12} months) that maximize
%   expected portfolio profit within a fixed R1,000,000 capital pool.
%
% Business Rules & Finance Parameters:
%   - Maximum eligible loan : L_max = min(2 * monthly_arpu, 10000)
%   - Minimum loan size     : R100 (or R0 if no offer)
%   - Allowed terms         : 6 or 12 months (0 if no offer)
%   - Capital pool          : R1,000,000 total disbursed across accepted loans
%   - APR                   : 20% per annum (0.20)
%   - Cost of funds         :  5% per annum (0.05)
%   - Recovery rate (RR)    : 30% on defaulted principal (0.30)
%   - Origination cost      : R30 per funded loan
%
% Expected Profit Formula:
%   profit(L, p, n) = L * APR * (n/12) - p * L * (1 - RR) - L * cof * (n/12) - 30
%
% Outputs:
%   - submission.csv         : 2,000 x 4 table (customer_id, p_i, L_i, n_i)
%   - submission_summary.png : Summary figure of p_i and accepted L_i distributions

clear; clc;

% Set showEDA = false to skip exploratory plots during fast batch runs in MATLAB Online
showEDA = true;

%% 1. Load Data (supports both ./data/ subfolder and root directory)
if isfile(fullfile("data", "train.csv")) && isfile(fullfile("data", "test.csv"))
    dataDir = "data";
elseif isfile("train.csv") && isfile("test.csv")
    dataDir = ".";
else
    error("Challenge:DataNotFound", ...
        "Could not locate train.csv and test.csv in ./data/ or the current directory.");
end

train    = readtable(fullfile(dataDir, "train.csv"));
testData = readtable(fullfile(dataDir, "test.csv"));

%% 2. Inspect, Clean & Encode Raw Features
% Verify dataset integrity before modelling (no missing values expected)
disp("Missing values per column (train):")
disp(sum(ismissing(train)))

disp("Missing values per column (test):")
disp(sum(ismissing(testData)))

% Guard against zero/negative ARPU before computing balance-to-ARPU ratio later
assert(all(train.monthly_arpu > 0) && all(testData.monthly_arpu > 0), ...
    "monthly_arpu must be strictly positive for ratio calculations.");

% Base default rate (~18.88%): classes are imbalanced, so use AUC & calibration, not accuracy
fprintf("Base training default rate: %.4f (%.2f%%)\n", ...
    mean(train.label_default_12m), 100 * mean(train.label_default_12m));
summary(train)

% Normalize contract_type case-insensitively ('Prepaid' / 'prepaid' -> 1, 'postpaid' -> 0)
train.contract_type    = categorical(lower(strtrim(string(train.contract_type))));
testData.contract_type = categorical(lower(strtrim(string(testData.contract_type))));

train.is_prepaid    = double(train.contract_type == "prepaid");
testData.is_prepaid = double(testData.contract_type == "prepaid");

%% 3. Exploratory Data Analysis (EDA)
% Quantify skewness and identify non-linear relationships before engineering features
if showEDA
    % 3a. Right-skewed monetary features: compare raw scale vs log1p(x) = log(1 + x)
    figure("Name", "EDA: Outstanding Balance Distribution");
    subplot(1,2,1), histogram(train.outstanding_balance), title("Balance (raw)")
    xlabel("Outstanding balance (R)"), ylabel("Customers")
    subplot(1,2,2), histogram(log1p(train.outstanding_balance)), title("Balance (log1p)")
    xlabel("log1p(outstanding_balance)"), ylabel("Customers")

    figure("Name", "EDA: Monthly ARPU Distribution");
    subplot(1,2,1), histogram(train.monthly_arpu), title("ARPU (raw)")
    xlabel("Monthly ARPU (R)"), ylabel("Customers")
    subplot(1,2,2), histogram(log1p(train.monthly_arpu)), title("ARPU (log1p)")
    xlabel("log1p(monthly_arpu)"), ylabel("Customers")

    % 3b. Payment recency gap by default outcome
    figure("Name", "EDA: Days Since Last Payment by Outcome");
    boxchart(categorical(train.label_default_12m), train.days_since_last_payment)
    xlabel("Defaulted (0 = no, 1 = yes)"), ylabel("Days since last payment")
    title("Payment gap by outcome")

    % 3c. Default rate by late-payment count (note sparse counts for >= 5 late payments)
    gLate = groupsummary(train, "num_late_payments_12m", "mean", "label_default_12m");
    figure("Name", "EDA: Default Rate by Late Payments");
    bar(gLate.num_late_payments_12m, gLate.mean_label_default_12m)
    xlabel("Late payments in 12 months"), ylabel("Default rate")
    title("Default rate by 12-month late payment count")
end

% Tenure exhibits a sharp step (< 6 months ~27.3% default vs >= 6 months ~17%)
% kept as an analysis-only column on train (never passed as a model feature)
train.tenure_band = discretize(train.tenure_months, [0 6 12 24 48 121]);
disp("Default rate by tenure band:")
disp(groupsummary(train, "tenure_band", "mean", "label_default_12m"))

%% 4. Feature Engineering (Applied Identically to Train and Test)
% Early-tenure indicator capturing the < 6 month high-risk step
train.is_new    = double(train.tenure_months < 6);
testData.is_new = double(testData.tenure_months < 6);

% Log-transformed monetary columns (evaluated as candidates in CV below)
train.log_balance    = log1p(train.outstanding_balance);
testData.log_balance = log1p(testData.outstanding_balance);

train.log_arpu    = log1p(train.monthly_arpu);
testData.log_arpu = log1p(testData.monthly_arpu);

% Debt-to-revenue burden: balance relative to monthly ARPU
train.balance_ratio    = train.outstanding_balance ./ train.monthly_arpu;
testData.balance_ratio = testData.outstanding_balance ./ testData.monthly_arpu;

% Cap late payments at 4 because counts 5, 6, and 7 contain only 1 training customer each
train.late_capped    = min(train.num_late_payments_12m, 4);
testData.late_capped = min(testData.num_late_payments_12m, 4);

%% 5. Stratified 5-Fold Cross-Validation & Feature Selection
% Baseline 7-feature set vs candidate engineered feature sets on identical CV folds
featBase  = ["monthly_arpu", "tenure_months", "num_late_payments_12m", ...
             "days_since_last_payment", "outstanding_balance", ...
             "complaints_count", "is_prepaid"];
featNew   = [featBase, "is_new", "log_balance", "log_arpu", ...
             "balance_ratio", "late_capped"];
% Final 9-feature set: drops log features (no CV gain) and raw num_late_payments_12m
% (corr = 0.9988 with late_capped, which caused IRLS solver iteration warnings)
featFinal = ["monthly_arpu", "tenure_months", "late_capped", ...
             "days_since_last_payment", "outstanding_balance", ...
             "complaints_count", "is_prepaid", "is_new", "balance_ratio"];

rng(1); % Fixed seed for reproducible stratified fold assignment
cv = cvpartition(train.label_default_12m, "KFold", 5);

predBase = zeros(height(train), 1);
predNew  = zeros(height(train), 1);
foldBase = zeros(5, 1);
foldNew  = zeros(5, 1);

for k = 1:5
    trIdx = training(cv, k);
    teIdx = test(cv, k);

    mBase = fitglm(train(trIdx, [featBase "label_default_12m"]), ...
        "Distribution", "binomial", "Options", statset("MaxIter", 500));
    predBase(teIdx) = predict(mBase, train(teIdx, featBase));

    mNew = fitglm(train(trIdx, [featNew "label_default_12m"]), ...
        "Distribution", "binomial", "Options", statset("MaxIter", 500));
    predNew(teIdx) = predict(mNew, train(teIdx, featNew));

    yk = train.label_default_12m(teIdx);
    [~, ~, ~, foldBase(k)] = perfcurve(yk, predBase(teIdx), 1);
    [~, ~, ~, foldNew(k)]  = perfcurve(yk, predNew(teIdx), 1);
end

[~, ~, ~, aucBase] = perfcurve(train.label_default_12m, predBase, 1);
[~, ~, ~, aucNew]  = perfcurve(train.label_default_12m, predNew, 1);
fprintf("AUC featBase: %.4f\nAUC featNew:  %.4f\n", aucBase, aucNew);

disp(table((1:5)', foldBase, foldNew, foldNew - foldBase, ...
    VariableNames=["Fold", "AUC_Base", "AUC_New", "Difference"]))

% Ablation study across candidate feature subsets (monitors solver convergence warnings)
sets  = {featBase, [featBase "is_new"], ...
         setdiff(featNew, ["log_balance", "log_arpu"], "stable"), ...
         featNew, featFinal};
names = ["Base", "Base+is_new", "New minus logs", "New (all)", "Final (capped late)"];
aucs  = zeros(1, numel(sets));

for s = 1:numel(sets)
    f = sets{s};
    p = zeros(height(train), 1);
    for k = 1:5
        trIdx = training(cv, k);
        teIdx = test(cv, k);
        lastwarn("");
        m = fitglm(train(trIdx, [f "label_default_12m"]), ...
            "Distribution", "binomial", "Options", statset("MaxIter", 500));
        if ~isempty(lastwarn)
            fprintf("Solver warning in set '%s', fold %d\n", names(s), k);
        end
        p(teIdx) = predict(m, train(teIdx, f));
    end
    [~, ~, ~, aucs(s)] = perfcurve(train.label_default_12m, p, 1);
end
disp(table(names', aucs', VariableNames=["Set", "CV_AUC"]))

%% 6. Out-of-Fold Calibration Check (Final 9-Feature Model)
% Because expected loss = p_i * L_i * (1 - RR) depends directly on p_i magnitude,
% out-of-fold predicted probabilities must match observed default rates across deciles.
predFinal = zeros(height(train), 1);
for k = 1:5
    trIdx = training(cv, k);
    teIdx = test(cv, k);
    mF = fitglm(train(trIdx, [featFinal "label_default_12m"]), ...
        "Distribution", "binomial", "Options", statset("MaxIter", 500));
    predFinal(teIdx) = predict(mF, train(teIdx, featFinal));
end

[~, ~, ~, aucFinal] = perfcurve(train.label_default_12m, predFinal, 1);
fprintf("Final model CV AUC: %.4f\n", aucFinal);

% Sort out-of-fold predictions into 10 equal-sized risk deciles (1,000 customers each)
[~, sortIdx] = sort(predFinal, "ascend");
group = zeros(height(train), 1);
group(sortIdx) = ceil((1:height(train))' * 10 / height(train));
calTable = table(group, predFinal, train.label_default_12m, ...
    VariableNames=["group", "pred", "actual"]);
calSummary = groupsummary(calTable, "group", "mean", ["pred", "actual"]);
disp("Out-of-fold calibration by predicted risk decile:")
disp(calSummary)

%% 7. Train Final Model on All 10,000 Training Rows & Score Test Set
lastwarn("");
finalModel = fitglm(train(:, [featFinal "label_default_12m"]), ...
    "Distribution", "binomial", ...
    "Options", statset("MaxIter", 500));
assert(isempty(lastwarn), "Unexpected solver warning in finalModel fit.");

pTest = predict(finalModel, testData(:, featFinal));

disp("Test predictions: min / mean / max")
disp([min(pTest), mean(pTest), max(pTest)])

%% 8. Profit-Maximizing Lending Decisions & Budget Allocation
% Fixed challenge finance parameters
APR  = 0.20;   % 20% annual interest rate
cof  = 0.05;   %  5% annual cost of funds
RR   = 0.30;   % 30% recovery rate on defaulted principal
orig = 30;     % R30 fixed origination cost per loan
pool = 1e6;    % R1,000,000 total lending capital budget

% Expected profit per loan (linear in L for fixed p and n):
%   margin per rand = (APR - cof)*(n/12) - p*(1 - RR)
% Note: Because both profit(L,p,n) and profit(L,p,n)/L strictly increase with L
% whenever (APR - cof)*(n/12) > p*(1 - RR), lending at L_max is optimal for any
% eligible profitable customer. Also, under a single 12m p_i, n=12 dominates n=6.
profitFn = @(L, p, n) L .* APR .* (n ./ 12) - p .* L .* (1 - RR) - L .* cof .* (n ./ 12) - orig;

Lmax     = min(2 .* testData.monthly_arpu, 10000);
profit6  = profitFn(Lmax, pTest, 6);
profit12 = profitFn(Lmax, pTest, 12);

[bestProfit, idx] = max([profit6, profit12], [], 2);
n = 6 * (idx == 1) + 12 * (idx == 2);
L = Lmax;

% Exclude loans with non-positive expected profit or L_max below R100 minimum
offer = (bestProfit > 0) & (Lmax >= 100);
L(~offer) = 0;
n(~offer) = 0;
fprintf("Profitable offers before budget cap: %d, total requested: R%.0f\n", ...
    sum(L > 0), sum(L));

% Budget optimization: rank profitable offers by expected profit per rand lent (descending)
% and fund until the R1,000,000 pool is exhausted (skipping offers that exceed remaining pool)
cand = find(offer);
[~, ord] = sort(bestProfit(cand) ./ L(cand), "descend");
cand = cand(ord);

remaining = pool;
funded = false(height(testData), 1);
for i = cand'
    if L(i) <= remaining
        funded(i) = true;
        remaining = remaining - L(i);
    end
end

L(~funded) = 0;
n(~funded) = 0;
fprintf("Funded: %d loans, R%.0f disbursed (R%.0f unallocated), expected profit: R%.0f\n", ...
    sum(funded), sum(L), remaining, sum(bestProfit(funded)));

%% 9. Submission Integrity Assertions & Export
assert(height(testData) == 2000, "Expected 2,000 test customers.");
assert(numel(pTest) == 2000 && all(isfinite(pTest)), "Invalid or non-finite p_i.");
assert(all(pTest >= 0 & pTest <= 1), "Probabilities must lie in [0, 1].");
assert(sum(L) <= pool, "Total disbursed exceeds R1,000,000 capital pool.");
assert(all(L == 0 | (L >= 100 & L <= Lmax)), "Loan sizes violate [100, L_max] bounds.");
assert(all(ismember(n, [0, 6, 12])), "Terms must be 0, 6, or 12 months.");
assert(all((L == 0) == (n == 0)), "L_i == 0 and n_i == 0 must coincide.");

submission = table(testData.customer_id, pTest, L, n, ...
    VariableNames=["customer_id", "p_i", "L_i", "n_i"]);
writetable(submission, "submission.csv");

% Read back exported CSV to confirm disk integrity
checkSub = readtable("submission.csv");
fprintf("Verified submission.csv on disk: %d x %d, R%.0f disbursed across %d loans.\n", ...
    height(checkSub), width(checkSub), sum(checkSub.L_i), sum(checkSub.L_i > 0));

%% 10. Optional Challenge Figure: Distribution of p_i and Accepted Loan Amounts
% Summarizes predicted risk separation and R1,000,000 capital deployment
figSub = figure("Name", "Submission Summary: Risk & Accepted Loans", ...
    "Position", [100, 100, 1050, 420]);

% Left panel: Predicted default probability p_i by funding decision
subplot(1, 2, 1);
histogram(pTest(~funded), 0:0.03:0.93, "FaceColor", [0.78 0.80 0.84], "EdgeColor", "w");
hold on;
histogram(pTest(funded),  0:0.03:0.93, "FaceColor", [0.06 0.46 0.43], "EdgeColor", "w");
xline(0.15 / 0.70, "--r", "Asymptotic break-even (~21.4%)", ...
    "LabelVerticalAlignment", "top", "LabelHorizontalAlignment", "left");
hold off;
xlabel("Predicted 12-month default probability (p_i)");
ylabel("Number of test customers");
title("Distribution of Predicted Default Risk (n = 2,000)");
legend("Not Funded (n = " + sum(~funded) + ")", "Funded (n = " + sum(funded) + ")", ...
    "Location", "northeast");
grid on;

% Right panel: Distribution of accepted loan amounts L_i among funded customers
subplot(1, 2, 2);
histogram(L(funded), 25, "FaceColor", [0.13 0.37 0.67], "EdgeColor", "w");
xline(mean(L(funded)), "--k", sprintf("Mean: R%.0f", mean(L(funded))), ...
    "LabelVerticalAlignment", "top");
xlabel("Accepted loan amount L_i (Rands)");
ylabel("Number of funded loans");
title(sprintf("Accepted Loans (n = %d | Total R%s | Exp. Profit R%s)", ...
    sum(funded), string(round(sum(L))), string(round(sum(bestProfit(funded))))));
grid on;

try
    exportgraphics(figSub, "submission_summary.png", "Resolution", 300);
catch
    saveas(figSub, "submission_summary.png");
end
