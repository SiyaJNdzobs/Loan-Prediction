% Load data
clear; clc; close all;
train = readtable("train.csv");
testData = readtable("test.csv");

% Convert contract type to categorical data
train.contract_type = categorical(train.contract_type);
testData.contract_type = categorical(testData.contract_type);

% View the training data
head(train)
summary(train)

% Calculate the default rate
defaultRate = mean(train.label_default_12m)

% Compare default rates by late payments
lateTable = groupsummary(train, "num_late_payments_12m", "mean", "label_default_12m")
figure
plot(lateTable.num_late_payments_12m, lateTable.mean_label_default_12m, ...
    "-o", "Color", "b", "MarkerFaceColor", "r", "LineWidth", 1.7)
xlabel("Late payments in last 12 months")
ylabel("Default rate")
title("Customers with more late payments default more")
grid on

%%
% Split data into training and validation sets
rng(1)
cv = cvpartition(height(train), "HoldOut", 0.2);
trainPart = train(training(cv), :);
valPart   = train(test(cv), :);

% Select predictors for the model
predictors = ["monthly_arpu", "tenure_months", "contract_type", ...
    "num_late_payments_12m", "days_since_last_payment", ...
    "outstanding_balance", "complaints_count"];

% Train logistic regression model
model = fitglm(trainPart, ...
    "ResponseVar", "label_default_12m", ...
    "PredictorVars", predictors, ...
    "Distribution", "binomial")

% Predict default probabilities
pVal = predict(model, valPart);


%% Model comparison
% Evaluate the first model
[fpr1, tpr1, ~, AUC1] = perfcurve(valPart.label_default_12m, pVal, 1);

% Add balance ratio as a predictor
trainPart.balance_ratio = trainPart.outstanding_balance ./ trainPart.monthly_arpu;
valPart.balance_ratio   = valPart.outstanding_balance   ./ valPart.monthly_arpu;
testData.balance_ratio  = testData.outstanding_balance  ./ testData.monthly_arpu;

% Train the second model
model2 = fitglm(trainPart, ...
    "ResponseVar", "label_default_12m", ...
    "PredictorVars", [predictors "balance_ratio"], ...
    "Distribution", "binomial");
pVal2 = predict(model2, valPart);
[fpr2, tpr2, ~, AUC2] = perfcurve(valPart.label_default_12m, pVal2, 1);

% Compare model performance
fprintf("AUC without balance ratio: %.3f\n", AUC1)
fprintf("AUC with balance ratio:    %.3f\n", AUC2)

% Plot ROC curves
figure
plot(fpr1, tpr1, "LineWidth", 1.4); hold on
plot(fpr2, tpr2, "y", "LineWidth", 1.4)
plot([0 1], [0 1], "k--")
xlabel("False positive rate"); ylabel("True positive rate")
legend("Without balance ratio", "With balance ratio", "Coin flip", "Location", "southeast")
title("ROC curve on validation data")
hold off

% Select the model with the higher AUC
if AUC2 > AUC1
    finalModel = model2;
    finalPredictors = [predictors "balance_ratio"];
    pFinal = pVal2;
    disp("Using the model WITH balance ratio")
else
    finalModel = model;
    finalPredictors = predictors;
    pFinal = pVal;
    disp("Using the model WITHOUT balance ratio")
end

% Compare predicted and actual default rates
fprintf("Average predicted default rate: %.3f\n", mean(pFinal))
fprintf("Actual default rate:            %.3f\n", mean(valPart.label_default_12m))


%% Calculate expected profit
% Retrain the selected model using all training data
train.balance_ratio = train.outstanding_balance ./ train.monthly_arpu;
finalModel = fitglm(train, ...
    "ResponseVar", "label_default_12m", ...
    "PredictorVars", finalPredictors, ...
    "Distribution", "binomial");

% Predict default probabilities for test customers
p = predict(finalModel, testData);

% Set loan parameters
APR = 0.20;
costRate = 0.05;
RR = 0.30;
origination = 30;

% Calculate maximum loan amounts
Lmax = min(2 * testData.monthly_arpu, 10000);

% Calculate expected profit for both loan terms
profit6  = Lmax*APR*(6/12)  - p.*Lmax*(1-RR) - Lmax*costRate*(6/12)  - origination;
profit12 = Lmax*APR*(12/12) - p.*Lmax*(1-RR) - Lmax*costRate*(12/12) - origination;

% Select the most profitable loan term
term = 6 * ones(height(testData), 1);
term(profit12 > profit6) = 12;
bestProfit = max(profit6, profit12);

% Select customers with positive expected profit
offer = bestProfit > 0;

fprintf("Profitable with 6 months:  %d customers\n", sum(profit6 > 0))
fprintf("Profitable with 12 months: %d customers\n", sum(profit12 > 0))
fprintf("Customers we want to offer: %d\n", sum(offer))
fprintf("Total amount requested: R%.0f (budget is R1,000,000)\n", sum(Lmax(offer)))

%% Apply the loan budget
budget = 1000000;

% Assign maximum loan amounts
loanAmount = zeros(height(testData), 1);
loanAmount(offer) = Lmax(offer);

% Rank customers by profit per rand
profitPerRand = bestProfit ./ Lmax;
[~, order] = sort(profitPerRand, "descend");

% Allocate loans within the budget
moneyLeft = budget;
for k = 1:length(order)
    i = order(k);
    if loanAmount(i) == 0
        continue
    end
    if loanAmount(i) <= moneyLeft
        moneyLeft = moneyLeft - loanAmount(i);
    else
        break
    end
end

% Remove loans that exceed the budget
loanAmount(order(k:end)) = 0;

% Set loan term to zero for unfunded customers
term(loanAmount == 0) = 0;
funded = loanAmount > 0;

fprintf("Customers funded: %d\n", sum(funded))
fprintf("Total lent: R%.0f\n", sum(loanAmount))
fprintf("Money left over: R%.0f\n", moneyLeft)
fprintf("Expected portfolio profit: R%.0f\n", sum(bestProfit(funded)))
fprintf("Highest default probability we lent to: %.3f\n", max(p(funded)))


%% Create submission file
submission = table(testData.customer_id, p, loanAmount, term, ...
    'VariableNames', ["customer_id", "p_i", "L_i", "n_i"]);
writetable(submission, "submission.csv");
head(submission)

% Check submission requirements
assert(sum(loanAmount) <= budget, "Over budget!")
assert(all(loanAmount(funded) >= 100 & loanAmount(funded) <= Lmax(funded)), "Loan amount out of range!")
assert(all(term(funded) == 6 | term(funded) == 12), "Wrong term for a funded loan!")
assert(all(term(~funded) == 0), "Term should be 0 when there is no loan!")
disp("All checks passed - submission.csv saved")

%% Visualise loan decisions
figure
histogram(p(~funded), "BinWidth", 0.02); hold on
histogram(p(funded), "BinWidth", 0.02)
xline(max(p(funded)), "--", "Cut-off")
xlabel("Predicted default probability")
ylabel("Number of customers")
legend("No offer", "Offered a loan")
title("Who got a loan?")
hold off
saveas(gcf, "figure_p_distribution.png")