%% Load data
train    = readtable("train.csv");
testData = readtable("test.csv");

%% Explore data
groupsummary(train, "contract_type", "mean", "label_default_12m")
numCols = ["monthly_arpu","tenure_months","num_late_payments_12m", ...
    "days_since_last_payment","outstanding_balance","complaints_count"];
corr(train{:, numCols}, train.label_default_12m)
groupsummary(train, "num_late_payments_12m", "mean", "label_default_12m")

%% Prepare features
train.is_prepaid    = double(strcmp(train.contract_type, "prepaid"));
testData.is_prepaid = double(strcmp(testData.contract_type, "prepaid"));
features = ["monthly_arpu","tenure_months","num_late_payments_12m", ...
    "days_since_last_payment","outstanding_balance", ...
    "complaints_count","is_prepaid"];

%% Split
rng(1)
cv = cvpartition(height(train), "HoldOut", 0.2);
trainSet = train(training(cv), :);
valSet   = train(test(cv), :);

%% Train logistic regression
mdl = fitglm(trainSet(:, [features "label_default_12m"]), ...
    "Distribution", "binomial");
disp(mdl)

%% Validate
pVal = predict(mdl, valSet(:, features));
[~, ~, ~, auc] = perfcurve(valSet.label_default_12m, pVal, 1);
fprintf("Validation AUC: %.3f\n", auc);

%% Compare: boosted trees
mdl2 = fitcensemble(trainSet(:, [features "label_default_12m"]), ...
    "label_default_12m", "Method", "LogitBoost");
[~, score2] = predict(mdl2, valSet(:, features));
pVal2 = score2(:, 2);
[~, ~, ~, auc2] = perfcurve(valSet.label_default_12m, pVal2, 1);
fprintf("Ensemble AUC: %.3f\n", auc2);

%% Calibration
cal = table(pVal, valSet.label_default_12m, VariableNames=["pred","actual"]);
edges = quantile(cal.pred, 0:0.1:1);
cal.group = discretize(cal.pred, edges);
groupsummary(cal, "group", "mean", ["pred","actual"])