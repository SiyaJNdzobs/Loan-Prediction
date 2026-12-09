%%\ Load data

train    = readtable("data/train.csv");
testData = readtable("data/test.csv");

%%\ Inspect and clean
disp("Missing values per column (train):") %[output:344852af]
sum(ismissing(train)) %[output:7b34eca7]

disp("Missing values per column (test):") %[output:4c37da28]
sum(ismissing(testData)) %[output:13c8d039]

disp("Base default rate:") %[output:419d0252]
mean(train.label_default_12m) %[output:20de6c7e]

summary(train) %[output:4a8a8eb2]

% Convert contract type to a category
train.contract_type    = categorical(train.contract_type);
testData.contract_type = categorical(testData.contract_type);

% 0/1 column the model can use
train.is_prepaid    = double(train.contract_type == "prepaid");
testData.is_prepaid = double(testData.contract_type == "prepaid");

%%\ EDA

% 1. Skewed money columns: raw vs log
figure %[output:95cdc50f]
subplot(1,2,1), histogram(train.outstanding_balance), title("Balance (raw)") %[output:95cdc50f]
subplot(1,2,2), histogram(log1p(train.outstanding_balance)), title("Balance (log1p)") %[output:95cdc50f]

figure %[output:426094fc]
subplot(1,2,1), histogram(train.monthly_arpu), title("ARPU (raw)") %[output:426094fc]
subplot(1,2,2), histogram(log1p(train.monthly_arpu)), title("ARPU (log1p)") %[output:426094fc]

% Days since last payment: defaulters vs non-defaulters
figure %[output:7a331cf2]
boxchart(categorical(train.label_default_12m), train.days_since_last_payment) %[output:7a331cf2]
xlabel("Defaulted (0 = no, 1 = yes)"), ylabel("Days since last payment") %[output:7a331cf2]
title("Payment gap by outcome") %[output:7a331cf2]

% Default rate by tenure band
train.tenure_band = discretize(train.tenure_months, [0 6 12 24 48 121]);
groupsummary(train, "tenure_band", "mean", "label_default_12m") %[output:5f7b5ce3]

% Default rate by late payments (bar chart)
g = groupsummary(train, "num_late_payments_12m", "mean", "label_default_12m");
figure %[output:34c48d63]
bar(g.num_late_payments_12m, g.mean_label_default_12m) %[output:34c48d63]
xlabel("Late payments in 12 months"), ylabel("Default rate") %[output:34c48d63]

%%\ Feature engineering
train.is_new    = double(train.tenure_months < 6);
testData.is_new = double(testData.tenure_months < 6);

train.log_balance    = log1p(train.outstanding_balance);
testData.log_balance = log1p(testData.outstanding_balance);

train.log_arpu    = log1p(train.monthly_arpu);
testData.log_arpu = log1p(testData.monthly_arpu);

train.balance_ratio    = train.outstanding_balance ./ train.monthly_arpu;
testData.balance_ratio = testData.outstanding_balance ./ testData.monthly_arpu;

train.late_capped    = min(train.num_late_payments_12m, 4);
testData.late_capped = min(testData.num_late_payments_12m, 4);

%%\ Cross-validation
featBase = ["monthly_arpu","tenure_months","num_late_payments_12m", ...
    "days_since_last_payment","outstanding_balance", ...
    "complaints_count","is_prepaid"];
featNew  = [featBase, "is_new","log_balance","log_arpu", ...
    "balance_ratio","late_capped"];

rng(1)
cv = cvpartition(train.label_default_12m, "KFold", 5);

predBase = zeros(height(train), 1);
predNew  = zeros(height(train), 1);
foldBase = zeros(5,1);
foldNew  = zeros(5,1);

for k = 1:5 %[output:group:107b6f2c]
    trIdx = training(cv, k);
    teIdx = test(cv, k);

    mBase = fitglm(train(trIdx, [featBase "label_default_12m"]), ...
        "Distribution", "binomial", "Options", statset("MaxIter", 500));
    predBase(teIdx) = predict(mBase, train(teIdx, featBase));

    mNew = fitglm(train(trIdx, [featNew "label_default_12m"]), ... %[output:66b2336f]
        "Distribution", "binomial", "Options", statset("MaxIter", 500)); %[output:66b2336f]
    predNew(teIdx) = predict(mNew, train(teIdx, featNew));

    yk = train.label_default_12m(teIdx);
    [~,~,~,foldBase(k)] = perfcurve(yk, predBase(teIdx), 1);
    [~,~,~,foldNew(k)]  = perfcurve(yk, predNew(teIdx), 1);
end %[output:group:107b6f2c]

[~,~,~,aucBase] = perfcurve(train.label_default_12m, predBase, 1);
[~,~,~,aucNew]  = perfcurve(train.label_default_12m, predNew, 1);
fprintf("AUC featBase: %.4f\nAUC featNew:  %.4f\n", aucBase, aucNew); %[output:7bd7e074]

disp(table((1:5)', foldBase, foldNew, foldNew - foldBase, ... %[output:group:98f9d6f1] %[output:68c4b69c]
    VariableNames=["Fold","AUC_Base","AUC_New","Difference"])) %[output:group:98f9d6f1] %[output:68c4b69c]

%%\ Which features help?
featFinal = ["monthly_arpu","tenure_months","late_capped", ...
    "days_since_last_payment","outstanding_balance","complaints_count", ...
    "is_prepaid","is_new","balance_ratio"];

sets  = {featBase, [featBase "is_new"], ...
    setdiff(featNew, ["log_balance","log_arpu"], "stable"), ...
    featNew, featFinal};
names = ["Base","Base+is_new","New minus logs","New (all)","Final (capped late)"];
aucs  = zeros(1, numel(sets));

for s = 1:numel(sets) %[output:group:1474b728]
    f = sets{s};
    p = zeros(height(train), 1);
    for k = 1:5
        trIdx = training(cv, k);
        teIdx = test(cv, k);
        lastwarn("");
        m = fitglm(train(trIdx, [f "label_default_12m"]), ... %[output:4bf9165b] %[output:48355924]
            "Distribution", "binomial", "Options", statset("MaxIter", 500)); %[output:4bf9165b] %[output:48355924]
        if ~isempty(lastwarn)
            fprintf("Warning in set '%s', fold %d\n", names(s), k); %[output:3b228e57] %[output:80c71622]
        end
        p(teIdx) = predict(m, train(teIdx, f));
    end
    [~,~,~,aucs(s)] = perfcurve(train.label_default_12m, p, 1);
end %[output:group:1474b728]
disp(table(names', aucs', VariableNames=["Set","CV_AUC"])) %[output:28049a3b]

%%\ Final model
featFinal = ["monthly_arpu","tenure_months","late_capped", ...
    "days_since_last_payment","outstanding_balance","complaints_count", ...
    "is_prepaid","is_new","balance_ratio"];

finalModel = fitglm(train(:, [featFinal "label_default_12m"]), ...
    "Distribution", "binomial", ...
    "Options", statset("MaxIter", 500));
pTest = predict(finalModel, testData(:, featFinal));

disp("Test predictions: min / mean / max")
disp([min(pTest), mean(pTest), max(pTest)]) %[output:71793516]

%%\ Final model: out-of-fold predictions
predFinal = zeros(height(train), 1);

for k = 1:5
    trIdx = training(cv, k);
    teIdx = test(cv, k);
    mF = fitglm(train(trIdx, [featFinal "label_default_12m"]), ...
        "Distribution", "binomial", "Options", statset("MaxIter", 500));
    predFinal(teIdx) = predict(mF, train(teIdx, featFinal));
end

[~,~,~,aucFinal] = perfcurve(train.label_default_12m, predFinal, 1);
fprintf("Final model CV AUC: %.4f\n", aucFinal); %[output:0696d608]
%%\ Profit and decisions
APR = 0.20; cof = 0.05; RR = 0.30; orig = 30; pool = 1e6;
profitFn = @(L,p,n) L.*APR.*n/12 - p.*L.*(1-RR) - L.*cof.*n/12 - orig;

Lmax     = min(2 .* testData.monthly_arpu, 10000);
profit6  = profitFn(Lmax, pTest, 6);
profit12 = profitFn(Lmax, pTest, 12);
[bestProfit, idx] = max([profit6 profit12], [], 2);
n = 6*(idx==1) + 12*(idx==2);
L = Lmax;
offer = bestProfit > 0 & Lmax >= 100;
L(~offer) = 0;  n(~offer) = 0;
fprintf("Offers before budget: %d, total L: R%.0f\n", sum(L>0), sum(L)); %[output:7ee1fd99]

%%\ Budget: fund best profit-per-rand first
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
L(~funded) = 0;  n(~funded) = 0;
fprintf("Funded: %d loans, R%.0f disbursed, expected profit R%.0f\n", ... %[output:group:062592f9] %[output:69cbf3f7]
    sum(funded), sum(L), sum(bestProfit(funded))); %[output:group:062592f9] %[output:69cbf3f7]

%%\ Checks and export
assert(numel(pTest) == 2000)
assert(all(pTest >= 0 & pTest <= 1))
assert(sum(L) <= 1e6)
assert(all(L == 0 | (L >= 100 & L <= Lmax)))
assert(all(ismember(n, [0 6 12])))
assert(all((L == 0) == (n == 0)))

submission = table(testData.customer_id, pTest, L, n, ...
    VariableNames=["customer_id","p_i","L_i","n_i"]);
writetable(submission, "submission.csv");



%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright","rightPanelPercent":22.4}
%---
%[output:344852af]
%   data: {"dataType":"text","outputData":{"text":"Missing values per column (train):\n","truncated":false}}
%---
%[output:7b34eca7]
%   data: {"dataType":"matrix","outputData":{"columns":9,"name":"ans","rows":1,"type":"double","value":[["0","0","0","0","0","0","0","0","0"]]}}
%---
%[output:4c37da28]
%   data: {"dataType":"text","outputData":{"text":"Missing values per column (test):\n","truncated":false}}
%---
%[output:13c8d039]
%   data: {"dataType":"matrix","outputData":{"columns":8,"name":"ans","rows":1,"type":"double","value":[["0","0","0","0","0","0","0","0"]]}}
%---
%[output:419d0252]
%   data: {"dataType":"text","outputData":{"text":"Base default rate:\n","truncated":false}}
%---
%[output:20de6c7e]
%   data: {"dataType":"textualVariable","outputData":{"name":"ans","value":"0.1888"}}
%---
%[output:4a8a8eb2]
%   data: {"dataType":"text","outputData":{"text":"\n<strong>train<\/strong>: 10000×9 table\n\nVariables:\n\n    <strong>customer_id<\/strong>: double\n    <strong>monthly_arpu<\/strong>: double\n    <strong>tenure_months<\/strong>: double\n    <strong>contract_type<\/strong>: cell array of character vectors\n    <strong>num_late_payments_12m<\/strong>: double\n    <strong>days_since_last_payment<\/strong>: double\n    <strong>outstanding_balance<\/strong>: double\n    <strong>complaints_count<\/strong>: double\n    <strong>label_default_12m<\/strong>: double\n\nStatistics for applicable variables:\n\n                               <strong>NumMissing<\/strong>     <strong>Min<\/strong>          <strong>Median<\/strong>           <strong>Max<\/strong>            <strong>Mean<\/strong>              <strong>Std<\/strong>      \n\n    <strong>customer_id            <\/strong>        0            1        5.0005e+03        10000        5.0005e+03        2.8869e+03  \n    <strong>monthly_arpu           <\/strong>        0           68               492         4122          571.9246          340.6014  \n    <strong>tenure_months          <\/strong>        0            1                21          120           29.3102           27.4742  \n    <strong>contract_type          <\/strong>        0                                                                                  \n    <strong>num_late_payments_12m  <\/strong>        0            0                 0            7            0.5222            0.7579  \n    <strong>days_since_last_payment<\/strong>        0            0                38           90           39.3310           24.4180  \n    <strong>outstanding_balance    <\/strong>        0            5               126         5015          305.6132          413.7157  \n    <strong>complaints_count       <\/strong>        0            0                 0            2            0.1004            0.3177  \n    <strong>label_default_12m      <\/strong>        0            0                 0            1            0.1888            0.3914  \n\n","truncated":false}}
%---
%[output:95cdc50f]
%   data: {"dataType":"image","outputData":{"dataUri":"data:image\/png;base64,iVBORw0KGgoAAAANSUhEUgAAAH0AAAB9CAYAAACPgGwlAAAQAElEQVR4AezdWYhcxdcA8JqocV8QxV0S8UERxPVBcYGAigriiuACERXBoKBEIigBIYqi5EESUVQUXMAVEVQUDSiiD2oEQfEhRNGIiuKO+\/LN7345\/a+5c3umO317uqf7hpyuuqdOVZ2l6lTVrao7C3bffff\/GhgvHSxIzb+x00Bj9LEzeUqN0Rujj6EGxlDkpqc3Rh9DDYyhyE1Pb4xemwaagoZYAwvefvvtlMPTTz+dFi9e3BHLxx57bHrllVcKEO8oUw1Et99++xSec\/7x046Xhx56aBqvcPJfffXVNXA2tQhl1lk2XkO+0IFwaq2zP01z7\/vtt19auXLl7DmHlGLnnXdOK1asmNZwL7jggnTQQQel9evXp3feeWdOuH\/ppZfSF198kZYsWTKNn24ZqJP\/Bccdd1wKWL16dfrzzz8Tw7frLd0y20\/6119\/vcU7Ga699tr0888\/pz333DMdc8wxU6o+44wziuf33nuvCOfi55NPPkkbNmwo9Hn66af3VGWd\/E\/r6Tj76aef0rfffiuatDDK5aYCZnIphgZDRNAKPcMrkIuCW758eYIXB\/DSA8I1SgPldHQnnXRSy83nPP3xxx\/p008\/RVLw\/8Ybb6RDDjkkLVy4MF1\/\/fUJLVDuAQccUNBdcsklBf7EE09M6KUFeIanizfffLOo8+677054KtMoDP6tt94q6E4++WSodP755xdh\/JTlw0+klUMdUEfM5SrTxLO6gydhuVxlTRnTKUTmJ554ImmlCK688spCWfABehUFxHMeGhowmOM8X3XVVTkqnXfeeUUPCCSjUIRn4aWXXiraAukEgogGNDEx4bEAymUI7v25554rXHjwv8022xQ08YN\/PHneYYcdBAV89tln6ZZbbklles833HBDevfddwtPiFjZeBIHaC6++OLCje+7775pYuJ\/vEnffvvt02OPPSaaquTDf9lABfHkz6JFi9K2226b8s44iZ7yn050opwnBMoNveH51ltvnf4aVm9gaATGvlNPPbXlQi+66KJijELDhSq0DJdddlmLnnJ5CTR77bWXoAXGOuUBcQkHHnhgoTRjoGd5lRFum6HOOuuswn1LbwcXXnhh0cOD\/0ceeaQg1ZDVhX8A+c8\/\/wjSo48+mu65555i\/FVnwDfffFOk77TTTkVH+Pvvv4tnwyAlC\/\/7778Ch7\/TTjst7bjjjsWz+vH+66+\/JjR77713wn\/Ihy\/1oDEsHXXUUYnei8zZD13jFw0ZsqRW1PChfvwYppUr9Gwuo5MqW6eYMqZH5RIQRInRih5\/\/PEpvTPSq0KtlnvR0qrSjXUEAOJBs8cee6RddtmlGJufeeaZAk15Gh\/48ssv09Zbb13gKbKIbP7566+\/0g8\/\/FB4pqOPPnozNqVDDz00\/fvvv0WDophWwmREnslg2v\/nn3++cM8Unid+\/\/33xaPG8ttvvxV1\/fjjjwWOYY444oi01VZbJY2DUSWgVc+9996b8E8+eN6MjsJD6c2LJnu1tBx0hvy5Kh40ynvqqacKEuHGjRsLHukjaKaM6ZSrJ8iBgOEtEe677750xx13pLxXoqkCrkTFXKXWprdW0Umvws+CmzFZI4ieybME\/wwxMTFR9NSQLwpijIgL161bVxj766+\/LjxWlCcNhNE1PD1WT9q0aZOkxIUzGj4YvUAO4c8Uo1NS9ARGMe7q9RSlQUQvbCcHF8KVcEPo0VG+sFMwgTR2qVf98uFL49OAtNhQ6Oeff14YRuMCS5cuTTFGM5r8ytH7JyYmih4YvSxV\/LvtttsKwzGaupBw68IAZYkzOl1pFHpT4Hbdddeil2+33XbFvAVezzfmX3PNNQn\/5IPnCfAdwCvqndJyYIv8uSoeNMpiBzRC9tAwrVqCZspELtxMGC2ITA703khXYBWYMZthUjRaeeStom2H4+71NumUoAxlKZOCX3755SSUzhtJD4jhpyykxhr0yhGvgo8++qgYeycmJtKyZcuKHq\/3VtEGjq7CvQeOCxfHP941xImJifTdd98l\/Id84d6Df3MEQ6m8OZCXTHivSkcb7wQMMSbkyhR61ig1Jh0Rv1N6usyQN910UzH7NbH5+OOPoQsQ1zo96H3CHBRq5hw4Zd11113F+KxXVOUJ2jxUb9QTeN7GDFqjAIEvh5SzZs2aREjl4DloeIhXX321eNxtt92KMP8xmfvwww9bKD3+tddeKxqCnmtZF4nKEiezEJg3qJ\/xyvzrDNddd10xxOCrnJ7Lp6wcojPxUtGA83RxOrEszOWF57FMrsXxyrZTJnJcg8mSRERABnggjuGIo0MPxNFHOhp4kzEhQKMMaejQgxtvvLFw00LPQDq6AAIRTBq6wJdDvYvB0YGojzIY5YMPPijqMsuWN0L1obdygQfHH398uvnmm5MQaBRRt3cEaOQD4ieccEKK+gNH6cp98sknC4OLg0iXD+TySc+B3jSKfKIXfAhz2pBXmSBPt1Tkeab19LyAUYq\/+OKLhTjG1CIyBz9c8cEHH1wsc7nfXqqsg3+Nh\/cdG6Pr\/ca2dmvhXgzSLm+snY3h4aXa0c6Gr4N\/Rr\/\/\/vunv5yZrfL5nM71xTAzF3KECxfWUV8d\/Gs8A+\/p++yzT9L7+gHKTp396wuV+odRroEanVJMlNauXZv6AcpWR18sOkuh6lX\/MMo1cKPrCfS3atWqYm1sfZwD\/AMPPFCZhq5dujzKpnzlzzWoV\/34AHjNAd8vvPBCiy3P0oVl+hwnTbnKb2XuMjJQo+e8eqHhgEMZKObBBx8sDj+U0zy3S3\/\/\/ffz4gcWx0cV\/\/iOGTnmQn74Mn2OUx76XmBojN6LEE3e7jTQGL07fY0EdWP0kTBjd0I0Ru9OXyNBXRjdFpx3xHZmgD3xXLo83WaC14t5Onr5gPe7eVocppAmnqeNQXwoRVxg58smg3NxXtA7PWNHLAzEwI4fMZpDFKTIz7sxMnr57BydffbZrSM\/Got33Y7tAHE4ZTQwOA0s8D7Wq8l4VejZjk4cfnCU2MEAm\/DeH3uPbBNBY8C2RoNePpsKDgjASWNke80OFHr954QJnLQGBqeBwr3PVL0zYvaV7ekGXezrMryNfadUIk3ocINQw7Gro7F4BnDCBgangWlG534dsdFzgy291zEmz05xOBAgHhAnbBiXkQMvzBtEHpfWwGA0MMXo3LLx3RZkuPvBsNV7rUceeWTvhYxoCS2jM7iD8MZnW3i5vOHO4bh7JzjEA8KdL168OHH3gRfm7jyPS+snfPXVVx0XT3YHL01WgclpnnnUVieF0QnN4N5llw1e5c7D3Ve5c8oKd1\/lzqtw8tQN3mV3UqaG6sKjxm71YpVxzjnnFJcl5NcA+rE6sWFy+eWXq2LOYUEudH6eKjgx8zaGO06M1llvlxMYHI2x366PhuOkCK8AJ82Mf\/\/99y8UaK4gDidtWMDqhOeK4cwq45RTTikOVuKRXBoEmepcnTA6vakDeBZ2CD2RLSA0l+2oMtcWEC9hGDfW8I4Yq83lByGgLEpx4M6R3uc23yOTRoGM7CguEIeTNixgCalRx0Q150sjN1yVvVMMZ4YrE1c6inxwEe8mdCt1rgy\/gBGc4OTacshPZ+Y0OT6Euiy7v6YRBF7Ie0S54nDDBgzn4mU0eC495zGGK8ZFm6flDSKP5zSdxPX6OTN6JwyNOg0vx31rnN4qegNpOKpD7rkyZDe8FhO5bjKMIq3hyXhNNqHJK7fvGYQ7D3cPF5C78zwe6W6qRryOsI6l6NgbPVx32SDwVe4cnTRhlTsv4+o46aKugG6WopGnHI690bl1Kw4rD8oReob3LDTemsWX00xMrUgMBUAcTr5+QadL0Znqb4z+zjvJ\/S67gyZyxnMXAhib4kxMuf\/5ujohQxnG3ugUwsB2Gk3krGSsVuAD5vvqJOSIcAajB0kTjpoGGqMPwKKWcYN6BUvcxui0MMfA6CaHc1xtq7rG6C1VjE+kMfr42LolaWP0lirGJ9IYfYhsbayfC3Yao8+FljusY662Vwdg9A41MIZkZvRz0duHxuhzIewYtqNKkYfG6HPl2iq1sBlp69SJobjdsxk95RPf5QMWaL2zB+KRZ5jDoTH6XLm2mYzhupZDkDkNI8ON0rWtoTF6ruhBxG2dHnbYYemXX36ZUj28XTabMg5YOAkMh8hBi\/l4basxOutNgh7t5i4jTj4W\/7n7uToYWVS4+cf8Bmx+rD1ojD6pUgcgfPuV0Scfp\/2PkzJVJ2nykzJ5fFohHSIY21epgHiH2boiG3uj683nnntuevbZZ1t\/t6YrDc5C3K3hnKkzvwHd5p2FlVbyCBm9JVNXEUegfv\/999blhqrMzcHIKq3MY5xJmSPQllwuc5ipOz3j\/lqVOydquPsqd17GlQ9G6r297KXXfjCSq7NONakhXIAxz3hHMdLRRZqQgqSBcl5rV3ggjn6YID8K5UsbZupkhcenWTtXq3HwCvmhSYcgHYakHyAOJ187YHTltUufDV\/rwUiGvPPOO6f9YR54hwUZjVIwZT0rBIysd4zSOpZcASN7MFIrffjhhws5y9d23HUbl8+PcOeubZWvX+n1Dk0CjaBQ1OYftPBAfDN6qINiImdt6qqyv8hU5tblxubzI2WtzM2zoaAfNRVGdyEftKvAW6i41enKj1ueOW1MbPSUsqfIJzZ5PM\/fxP+ngTPPPLP10K\/9iMLorVpGKFLHna9BqCPv3SZ8+XNd\/HRkdDPW+CtB3L1L\/DkDvaxj83LqjNextPl\/fkbvd1ajV7nzcPdV7pyKwt1XufMqnDx1Qx1Lm7p5GpbyZjX6qH9+ZFgMMZd8zGp0vXmUPz8yl8oelrqmGN3bJxf5ymtRF\/q8mrQWtY7VEHIBRm0dm8s2ivEpRh9FARuZpmugMfp0nYw8pjH6yJt4uoCN0Sd1ku8S2mGzFzGJbv3P020wtRImI3YObUYB8UlUh\/87IxvYy5nO2JufVAzlHJwdRBNVxvNRZFupJGLkQe4i9uNV7Nj3dDtj+YrEfvjExERatGgRmxd\/pcIeu5XNIE7D9uNV7NgbvbBsmx9nCXiB8lvEeO3su3E2mPIlLFyb4oYG3Ri9ZAru1FazN5GRFK+VGZeRAy\/MG0Qelwb6MSYrtxdojJ5pz\/jur1p4A8nAWdIWR51u3eLMFRnr2D1sjL5ZsQxuIrdmzZppJ2PDnYe735ylCHJ3nseLxMmf8sHISVRP\/+vYPWyMPmkCBjdhWr58+RSD6+1ldz5JnsLdV7nzKpw8dUEdu4djb3RLMj08\/0pkbiCzdg3CEq6O07B52Z3Gu5sXzF7q2BudMRcuXJj8EQJr9ACNgfpsPlmy1fGZUMbbkjPvJpfy4qcOGHuj5zuEenwAY4eCc5ocL906P\/KIw7UDhuM12qW3w8sjb7v0bvFjb\/RuFTYK9I3RR8GKXcrQGL1LhY0CeWP0UbBilzI0Ru9SYaNA3hh9FKzYpQxbZvQuK+mUvM5lSad1jiPd+4J5jAAAA1pJREFUUBm97pcQ42jQTmQeKqPX\/RKiEwWMI81QGX2UDWDo2pJXsP3QSd+Nbgcr3meLzyYE5cxGM0zpZOpEPnLxZFvKu\/xbmrecr69Gd6rUVxVXr16dgDhcmYn82bjei3LysvodJwuZyAbE4fpRL73UZfi+Gp0S4uiRq1GbNm1KcDMphcG5QeFMdMOQRpZO5GMsMvXCM30op5cyIm9fje4kiUMIDiNEhXARbxcSkJKE7WiGAU+WTuRjrGGSpa9GZ5j8JEkelzYNMgQlMbzPcYhTXJY8NNFcpjzeDwadj6tDD303ei\/CM7ZvpK5duzYJ80YgLaAKX4dyeuE98jIU\/uK5l\/CKK65IdZTVd6NzgSFoHodz3mv9+vWiswIDE5rxNYIcqvDolK2OWQvvgSCXKY+rV\/14w3sPVUzJqjErV\/lTErp46KvRq9xdjsP4qlWr0rJly\/oCylZHF\/roijSXJTIGTr3q74dsylV+1Nlt2FejuyLk05mWMUAcLmcS81puP0DZeV11x8lCJrIBcbioR\/3DKFdfjW6ZRgkOHQJxuFDKTLdBg2aYQ7KQiWxAHC541hDcgo2XN+SNtKowf9FT9Q3eqjxbguur0THksGDVwUGnTdvdBpVvvkA7+ZyydfvVbRny+3YueRm2Sjb6QOclj9BScOXKlVWkPeP6bvR2HFKKo8XOlZdvg7bLM5\/w5Mq\/3+OZvPlkL5eHPniE8BRO4IKcpq74QIwe14Ni0hPCxPWheK4tHPKCGJwXiJsz\/WZ3IEYPoUJIb+y4s8CPYmh8dzlSj6+Sz\/d2fZUz5gDzekyvEnDccHqy8X3jxo2pfFkidOHTq4cffnhaunRp8lUM+JEb0wkV7jzcPdyoAYP7rLrxfLYxet26dYnXA+Jcvvx162Qg7p1QVe483H3dQg6qPAZjcGv1mQzus+q+t1vmE05aGd\/r80CMjmljm9eTFFO+DSp9vgPvtWLFiqSHW9bNJI9OsGHDhrRkyZIkHxCHkzZT3i1JG5jRjW0UUnUbdEsEGbY8\/gyKz6THX4KyHAPtJmgaBiP7i1GAJ4Trh1wDMzphuDwvIoBGADcqYL0d39MlX0D+JauyrIwcdHRTTq\/reaBGr0uIgZUzTytujD5PDdcL243Re9HePM37fwAAAP\/\/YNKK5gAAAAZJREFUAwC5PFWfXBVRTgAAAABJRU5ErkJggg==","height":100,"width":100}}
%---
%[output:426094fc]
%   data: {"dataType":"image","outputData":{"dataUri":"data:image\/png;base64,iVBORw0KGgoAAAANSUhEUgAAAH0AAAB9CAYAAACPgGwlAAAQAElEQVR4AezdWYgdRRcH8LpR44b7FuMWg6Aiikt8UIxKQEFFiEYJKEKCEcWAqEQUDD5IBMXgRiKIioogiAu+GMGHiMYFXOKDCKKiQRT3BxfiEtRvfmXqfjVt37l37toz0yHndvWpU9XnnH\/Vqequ6p5Z++677z81zSwfzAr1vxnngRr0GQd5CDXoNegz0AMz0OS6p9egz0APzECT655eg943D9QVVdgD43r6pZdeGl599dXw1ltvhWuvvfY\/aj\/22GMxT36Rnn322XDkkUfGMnk9RTl1RKGxnySXlx1jx\/933nlnvFYuHzOyn1SebGInnuv2YsOpp54aXn755aiDunJ6\/fXXw4UXXhgvma7XrQ3pOslOR9cq0z1esA8\/40A\/\/\/zzw+zZs2O1lImJDn8OOeSQcNttt7WVPuaYYwLD2gp2IEDfP\/74Izz33HNNabxB27DDDjuE66+\/vtnImxfvIrFkyZKw8847hw0bNnRRevJFNKYm6EAG3A8\/\/BDQ\/Pnzg1ZcVu2TTz4ZTjvttCbdc8894c8\/\/wzKqyeV+eqrr8Jll13WlFNOXlEOb7JENzq6xjvvvBOLu7a66Y\/kk4uZhR+6dGLDL7\/8Eq677rqmDU888UT4559\/wq677hoAVqh2Uqf0Pfnkk8P3338f3n333UmV7UZYRLziiiv+\/3CGAnvssUf48MMPw0svvRR7\/CmnnNJR3Vu2bAl6nBY7b968lmWAw4nt5FpWkGXQTY\/+9ttvm1yRhg2zZs0Ke++9d7ThkksuiY331e3D1tFHHx3lzzrrrHgUdYTT448\/Ptqwyy67hLvvvjvcf\/\/9sQcSOvPMM+OwJ4TzjwbeaDRCqotMN5R8zieff\/55yyo03KQ\/XQ07yuYFACoPSaOUJueczXQf19Mx3nvvvZDA0QqLlaugSGQ4G\/AaQDE\/nXcql+QnOh500EEx+4svvohHP7vvvrtDGFtACkKwHjlnzpxwzTXXxAYQM7f\/zJ07NzYGtmKddNJJgQ3KaEx4Go\/jXnvtFcsDR3077bQTdtBAYqLLn8MPPzyWzBtuZGQ\/wvGNN94Yr5\/Y9Fy7dm3UHy8BKo2AqxFL5\/TRRx+FZcuW\/dvTtSShMIUZjti8eXN0AqDygtJChFaUyDm+MspKI6H2qaeeak6GklwekslNlo4cmzAyXCOls\/JsAMLff\/8dvvvuu3D55ZeH1157LTrLmJ9CeepRO+64Y+DMpNP++++vmtjbG41GTAPddc4555x4bj6iDL7raFgxo8ufsoabV8XORYsWRRbAkg3SGqb5C5mjjjoqyogGZAxHqWHGjLGfW265JSxfvnwsFf4FPYXKHCSthUQZ6Pg5cb5xXcU5vyxNsXTxsvxOeADac889x4myodFoBIAceOCBQWPLbeAc4dkxtPj3xhtvhJ9\/\/jno0T\/++GNoNBqlkuYLrsPx++23X6lMOyY9NKiJ5JKd9HnwwQeboiZ9fA6vhQsXBr4go3ET0vF0QOkymuXiqaWUCYgAelGelyZBjviM53TpnPTofCKnFZY1DEozMC\/bIl3KbmeDsdfYfdddd4XU04Vx+qNU6YknnhgOOOCAQG\/UaDTCX3\/9FSduehf9kTlPKpOOvdqQ6hnGcdaCBQuahhYB0itbAUo5rS85Ta8y\/uB3SsZ\/8wAtPi8ruphPqKdsvNPT9Ej5KNmgLud0Ag4S\/huNRry70AOEdTKJ2PD222\/HU3MCYZHcJ598EsFOIRwvCmU\/epc5kOtO1gaNT\/msuv8kk53FuoV1uGiYmzZtitGJTLqbyP33n0rHGLNSBZ9++mmzF4zx438GCSMAUFFkFn44TS\/AXrx4cWglJ79IHJnCkPEyzREeeOCBOJ\/glBSy8rLJYQzXM5MNdM3lpDUsR0558803w2GHHeZ0HN13331xLE9Mt2Mff\/xxBB3vt99+i5NbaZRPwLq1QT2pQaf68HJi58aNGyMr9480W4V5MrAjpOPxIf9t27YNq5RmGRdUAGBh0riXep17Rz2Fw+69997gYiYwbofy2nbbbbd4Ss5tUzzZ\/nPDDTc0J3JmmdvZzYNwr2c2GdsTWvHVV189ztnbs+IhOeyEE06IzwfYsHXr1piX\/9BbT0y833\/\/PSWbDZTjUsNtNBpBI\/\/mm2+aoOtxwE0FixOwbm1Idx6pvlR\/ftSpzJfYl\/g6w6pVq8IzzzwTWa4vKseTsR\/pDz74YCxV\/n\/WueeeG7QQALs\/1QiSKGfcdNNNcYzz6FH4\/\/rrr+PEIcloIPvss098gAE89+BbtmyJdT799NPh2GOPDZRGxv3i\/EA9DBOKc3J\/7fryy0gj5QjXSzaINOpQXyqjjrPPPjs+XDn99NOD2TAZ6XxC6bYOH5n5A\/mMM86I5ZYuXZqqi0\/hNG6OJ5MyXFPZnNrZoLx61KfDqYtO6lCfcwRcGOEj9iorTzkdVb6GK\/+hhx4KreZp\/DFLQUA8\/vjjknHmGhPbf4yX7lM5WQHhRoUuRkQ41yspYYJjrMWTB+SffvopPm2i+Jdffhnw5PVK6vvss89iL0\/X67XOTsrzhyHFsMTmTsq0klFePepTbyu5ifgwSeFdJBbe3bnovDoF3IrlI+iAueOOO4LZbVGAQma6em\/KSzNVwGulKdSm\/DRGCVtaMsVSHl5K93o0punpaQLTa32dlDd\/MFyUzTU6KV+UUY\/61FvM6\/RceNfLc3mAr1u3rjkE5HkRdI\/1UJ6Rp\/Ve4xqeMZ6S0onS2ARcICe+Y94g8rS8XklvF9YY3WtdnZYXfvPw2mm5VnJ6u\/rU20qmE77yQnsifuGfsrIR9LKMYfEOPvjgOHEyeeqGlA+9\/xtIDXTrxqZURvlBKNYR6CmcU0C4F1KlE6VwnsJ94jvm4TxPy2PU6tWrw\/r167sm5dWjvioRnehWRdvagl4WzlO4LwvnHJ\/CfVk4z3kco1WvWbMmrFy5chzhPfLII+N4SSblyVdePa5bJaIT3eia9E5HvBdffDGqK534js7ZhZRXTxTs409b0N3KGcNNlvRktzxmiwCnhzGJcmbQ5513Xrydw5Nn5njooYfG1SB3CNJ48nJyG2gWmxOnPProoyHnpXTKe\/\/99\/NqKpkus40dCcxi\/jBsaws6cN1vmyC4FeBZ94GOyP2kWzZPgaxYvfDCC80HKiYSQLYyhaTxlJvJBHAdZVQ+GAe6HmomCchcIUCZDQK+7IFDPnMsljWzVg5J5\/XW6dF4YBzoo1GhvuqwPVCDPmyPV+B6NehjIJiEejjlESaynjDGbv63Fo+PinkWkfCRdLPQv4m2v8b3tkJ9FpjxoLsjufnmm+OiknmHhaGLLroo3nHwNZA9x7YFyYKSRR2NRJ47EmsJyiBpPHmdksevwwZ+xoNuocPDpjQBNWm1J84RcAB2d2KSO4gFJbP4GnSeHiLpnZ5DpLWF\/NKiwCgXlHJd+pme8T2dMy0S2fxhXEZCOn6i9ITRMwuyie+YP2HM0\/LQsHuxa7ajGvQxD1mHFr6N6cZtmyYmOzaPVVP6f86cOaX8dkz78NvJdJtfgz7mOWO28XosGd\/usd4g7DtH3S4oKdvto2LbtZQfBFUCdCHwyiuvDI6DMHKiOlPoLsrgl4VzcvIcy8J5GY\/sZMkz+cmW6VS+EqALgStWrBgJ6MK6pWOLRZzm6BzfuaMZtll8Mc9agkUkQwGSxlOuFWnYGnir\/A75PYlVAvSeLOixMFBvvfXW4P7bJM54\/vDDDzcXjdzKCf\/9WlACukbUo9o9FZ\/xoPMe4C00mchZWEr36PLQ8uXL465Y+RoBXiKLSPhIOvGrfKxBrzI6A9KtEqBfcMEFAzKvrrbMA5UA3ThXplzNG4wHKgH6YEyra23lgRr0Vp6Zxvwa9GkMbivTJgC9VZGaP9U9UINeAQSHPZGtQa8A6MPePVODXgHQPZYdZm+vQa8A6MNWoQZ92B6vwPVq0DMQ7InzKY\/iVuZBboHOLj+0ZA165mofNrLdOWPFT6DjDWoLdH6tYaVHAPqwTJvcdWySOO6448Kvv\/46riC+9XTLr7ZUeU0bj5AtVT7d4s1ey7H9\/KaO+gdFNejbPWsHrE9xAXE7q\/klqeIWqLRnzkcW7I61rSqVwUvpqh5r0MeQsdXJx4SBPnb6n\/9pTxxwgZwL5A0iT+cyVUvPeNBN3i6++OLw\/PPPxz9u0G+Ahnn\/3anuHYFuNmv\/WCIv+6VxzYWm8uzWZkdfkTQms6WMUjjXQLzxksvk4TxPJxmbPlN6MseR73tnjNBnHxiyn8zEhhHGwn7NbkfRKzReLzto0L60wRb75DTksnDO5hTuy8J5kTcl972n1p0MZXROnNav2e2wn0GzI9\/06DOobNHA8eVr3B6TslNUyLdH2+5s27M5AZLGU66MNOpOtz+PdN+777AztMyI1CCKrTuFQxHCxEePSeXxUrp45FyOKfJHeW73q4bQjy3QbGPjKO1x7bZj+rx58+IfsPERISEQCekKJ0pRALhATnzHvEHkaXn9pd5ro79v6hS3Muv1hjWkEeRXIouPpPO8qqbbgu5jgZT30j3D+v2Cn7q7pUFOdrrVaSqUawu6lm1ik2a3nkr18wW\/Xpw0yJf8etGr6mXbgt7KACFdOCyGc\/LyHMvCeRmPbDc0yMlON\/pMlTJtQXePbuXJpI1RFiVM7MxqnTuanPRjdqu+mgbvgbagm5z4LKh7WJM44\/ogX\/AbvMn1FdqCzkWABzbKx3d5aLrNbtk0nakj0KezA2aibTXobVGffgI16NMP07YW1aC3ddH0E6hBn36YtrWoBr2ti6afQA369MO0rUU16GMusmHCgydkLd3a+Bi7+T\/PL64wemKpHJJuFqpwYsaDDihboGyg8PAJeFdddVXzj+8C2W6aet97hVvxZFXztNEausUjZe18aTQawT4C59YUbKKwxmCFsX\/73tU+GprxPX0it1tkEgWKK4Pd7gya6FrDzKtBL3jbPj0vPHhrJWWlpWLRoLiUnDeIPJ3K2iKV0lU51qBnSBjf58+fH\/wdOgBnWV0np+wW6K4tnkIFAW4it27dupB2CSX1UzhP4T7xHfONnnlaHup0C3QxIgxyV1DlenrReI4bNAHcRpBVq1aNA1xvL4ZzuqRwXxbOy3jKsGui7c+GFTJk0SB3BVUO9KLxHDBIckumh+cbQ\/LrmbVrEGbxvex7B6h68rrztDwyOW9Q6cqBPkzjORWYs2fPDv4WrHv0RBqDfBtD3bL1Y9+7+qpAlQN92E7Jd\/3o8YmAnXTJZXK+fPf5qYw03mip\/dVnPOjtXTT9JGrQpx+mbS2qQW\/rouknUIM+\/TBta1ENelsXTT+BGvTph2lbi2rQ27po+gnUoFcI02o\/kauQo6aTKsN6BF339Aq1mmE9gq4k6MNq8RXCe6iqVBJ0f5xvWOPbUL1dkYsNHHRr1WnlSroidvdNDTa1s08DnmgtvW\/KdFjRQEG3f9yXkn2kCEnjdaIbR3UiN0oZtrCJbUgal9B2rQAAAutJREFUr6gTW4zXRf6ozgcKOiekTYa2IE3m09hTYVzvxb5WgGsgrfL6xR8o6PaM2W5k21FSGC+lJzrqGWgimVHnsaVb+1rpPozGPlDQGZbvGcvT8v5DBQYHVB343KY8nUzRcycznrMXpfKDOA4c9F6UZjyHJTKrx0N4U+HjgfSk72T8oLEP0raBgy4EJoPzNJ4dn5s3b5ZsSRy2YsWKgFavXh3Wr18fyTlSXj0tKxhwRm5TnqYT3fT0yaqQbFZePZMt305+oKCXhbucx6A1a9aElStXdk3Kq6edoYPIz21J9ScenehWRdsGCrqXAX0O220MksZLDnLkHC26W1JePaMgtrCJbUgaL+lCt27tUk75VFc\/jwMF3W0aJ9hejKTxkgETvfedZKp8ZAub2Iak8XKdbaUu\/iWMPD9P5\/6QzvP6mR4o6BS1LbhsizBntHrvW7mpQq3so7899YsXL5ZsS57seUPWe\/LehecbvLYFuxAYOOitdOIQLxF4g6T43nerMlONv2TJkrBt27aO1DYJTPf8fMI3eB0VnqTQSEBPLwKmSU\/SOb0omM77dhxBRcb4I444IrzyyisdXZ0v9HS+0SH0dOB3VHiSQiMBPemYXgT0xE4rT\/zpcHSvvWnTprB169aOzDFMbNy4Mfjw8tq1a4N364pv03RUUQdCIwW9A\/2mpIj5CsUnA5qJ26JFi4IxfdmyZWHp0qVh2o3pnJLCuZAmtOFNdWLLwoULw4YNGzo2JYVzPV3UQ9Ie0sjruKIOBUfS0xlVFs5TuO9Q90qKLViwIMydO7f5Fqw\/eKRBC9nG+SooPRLQGW6Sklpy8b1v+VOV3Kf7Jn66TfWHjjTw4gcPcvv4wmxdeBcpkDSevFy2H+mRgW68Y1TZe9\/9MGyq1XH77bdHlU3kkIbiFenI7PPPyEBnB6NSj9AI8KYbsSv\/M6Wt7DPk+Z5d8gfftJLtlT9S0HtVfuTlp6gCNehTFLhe1K5B78V7U7Ts\/wAAAP\/\/vPAOgwAAAAZJREFUAwCyANuB+WpCHQAAAABJRU5ErkJggg==","height":100,"width":100}}
%---
%[output:7a331cf2]
%   data: {"dataType":"image","outputData":{"dataUri":"data:image\/png;base64,iVBORw0KGgoAAAANSUhEUgAAAH0AAAB9CAYAAACPgGwlAAAQAElEQVR4AezdfaydU5cA8H3PvPqONy8dXkYMMYiJCmPiK6EJEgkJhpFgJELC0DFBJPWPzxD1EU0bRBBef5AwRKoGTduEREJjSBR\/INMYob4\/6o2WpqpGO\/f3tOv06dN97rnnno\/ec\/s0XWfvvfbaa6+91t5rfzz7eW5jzz333FSFY445ZtMrr7yy6YUXXtgur0pbp7fX32TXSSNl\/u21115p9913T2+99VYmt0YNuwayRv\/+++\/Tjz\/+OOxtq+VvoYGs0T\/55JM06t7TOeeck4477rgWRWv0sGoga3SNWbVqVfr973+f7r\/\/\/vTGG29sAy+99FLdGShpSCFr9IMOOihdcMEFhaFPOOGEVIXTTjutnu+H1ODEzho9FnKfffYZmhqmmAayRq8XclPMypXmZI1uIffMM8+k008\/faJzd6WaOjmZNJA1uhX7rFmzEjdfL+Q6N9fdd99drIeEnZfuf4ms0R3KWKxVF3CRloem\/+KNXcP555+fnn766WThOTZlnVvWQNboZYLJGr\/yyivTtddem3bZZZfJKuKklIveGkbLq6++Wrij2I8\/\/PDDyV582bJlBf6xxx5rNoDrlwfOPvvs9OyzzxY09957bwo+8tCpIHiWeWDG9UWeEC08iDyhcvKBuoxqtBdffDHStN9++6WnnnoqwRWIyg+8sgCvSIsjxQ9f+QHS8PLJAK998OIAXv5Y4JyjXCbqDJ3Li3qE0nQovxVfPNQfUJZDOeXxwQ8PdmAPcPvttyd6a5i7p02bJr8Jhx12WHr00UfTV199VeBmzJiRFi1aVLhRTHbbbbf05Zdfpvfee6\/I93P88cen4CPfWkAF8gAeFC5O0JNPPlm0CWgjP5BolIs0A19xxRWRbBvih28Q4nXmmWdGsghvueWWouMUiS0\/uXq0D34LSSKbdkQ6F1bLqF+Z5cuXJ4dfe++9dzr22GOLokJpePkFsvTDiIyJRwldyKEjlHHt4g3zc8zVF154YWFMxiOAA5oVK1YUPBjSiLrooouKdHVOR4fPE088UeT7EYeTJ33AAQcUu4Gjjz46bdiwId1zzz3FwY9Q+pRTTik6Flrw008\/pWuuuaagCR777LNPeuihhxLeaHQ+csNJl0EHlVaWHOh+\/vlnqCZceumlBX\/5wEiRqR5hQFmWoNGOqCPoymG5TMirjAXyRx99VAyS0SeaRREhvcPbPRXI0o+dlE5HT\/RFVqH0wQcfnIzyEnk2+uKLLxZ6K+b06EWMinG5RBiXIHfddVfatGlTkc34vAEXBhF0eipBNDhw3377LZICDjzwwOJ4VwPNydyUUNqTPQopCEd\/GDR4RDiKHtd\/bdJRybJkyZKijDZ4plAkKj9GIFmM4EpWkXznnXeap5ALFy5M2qft2lMQZH7KZchfLvP2228XHf+QQw4pBoKQrPAZVsmAgSfjggULRJPw448\/3qbzFBltfhp8\/SOPPJLmzp2bjASKLpf5\/PPP08aNGxO3csMNN6RGo5GMnJkzZ6bvvvsuTZ8+vUzejHtK55CniZhApNxZthTvecA1UqTTR6MnRnHPK6ow5MINEB7VKBZKw1dIO06WB49OqXOWmTSMBobWE40yBRAQhDJuvPHGwuhwIyMjgmaPf\/\/994tOUCDH+bNy5cr0yy+\/FL2ce6LoAFMNOcbDioKMjFa0RrWRxYOcccYZBZnRbwopEqM\/XCLXiC7qrbr1UbLiP7ccrlxIb9qhPQVB5mesMuTjyslH10Jp+AyrpFPC0xW5xYXkp4eyh2BkxkYT04Y4oLfCvRvFDGzxpTEyheYhldgLw4GyguC\/+eYb6HED5XJ7GsmtqzfAqBs3oy2EpiPT0pWjW7gtqGagLoloH7pdd90VqgAGYzht1XZyoC0yKz9lmlgcakfUUSEvku3KMBSDIRZKi+dg6dKlzfVW6E1Ij1w8Vx\/tgZOnPbnpqsFVRyXiDC2tx8XiKCqED68gPhbwGPfdd982CzP0DEuQWBvAAXVz5wQ96aSToMYEblCvDaKY8yItJH+0R1odixcvFi2AwZ5\/\/vki7keHnj9\/fjFf60xGNDzg9pUXB9LXX3+9aEt48803C0MFQbUMQzGYfG3RJvEcsMd5551XTK3lfDwtRuG0xzpLB5IGbKdd4kAdDQWMZiBOUeIWPxgyghGy7777KpMOPfTQYg9PISEIeuUQaIhze738119\/hUqUg4aLokwr8ieffLJQrrg89XFFXL498dq1a1O55+OPjoyYluuGVwd8GXQwo1JHtV5RltxlmuCLh+nFIk0IKLFMqzw6kKsvaOWhmT17dmIocQAfNNVwLNdepi3LkONJ\/waVPDBnzpykLUB76K1w72Wm4uY+2zUGpyyLMgu4devWJVseowMDtFWgaGVXjs7d1TwKZwBl9UB84dAx+Jo1a5KeSPAvvvgiwcmbKKhHWR1Nx9WeGaNnDnCRJ76joNWc3G95skaPBR2jzJs3r7gkaQXvpM5IsBjSMXLCUaae9umnn26Tjd7o58LLGeGWLaC4IT0x8uEiPpHQKOatqmW5fHlV\/CDTBod51\/zLM+rog6o\/a\/SofPXq1YV7orgPP\/yw2BfKM1\/rGOJVaKdMLl4ZxmVk8YByhyjHI38iIZfKzZWhnYzleqK8sIzvNl52053I0229ymeNbrRyw+F6GYqLlDYyeYBu9+Aqn0SwU4mSNToNWABwx06q9ESdwLbGiOGOjFR0nYJOo0y4e\/GAsjsvx+VbSF522WVJKF3DxDXQ0uiMauUZbi3ckfl6IvMPflV3TmxeRJhz52UcY19++eW10SmrS2hp9C75ZoubNuKUyimUtQEcYtuz\/fffv3hwYFUrDievht5qYEyjc+22OWXInXyNV6TyNGH\/XN768R6MbEULxOHGy7umG78GWhqdwY3KODwxl4ufc845SV67Kq4fPa0yPXDrZdqYJvDTCcp5ysAD8XJeHe+dBrJGt0pn8PJIVCVXDCcPDdywgbVBK+hHW1rVBd+P+sbDM2v08RQcVhrKfu6551IObr755p43ywDJ1QVnN9LzCsfBMGv0GNGOUy2qgo\/Rzb23e7oU9JMx\/Prrr5OHLkCcjOLg3XfflewlJHXgDTAupzt9Qql8LyBr9DCuI0KLqljI2afbu9u2Bc4ljF4IMigelH7HHXckoPOqVxyEYeB6BerAG4jjKw76UR\/+7SBrdCPdUxkLqnaArl0ldf7k0kDW6JNLxFqaXmugNnqvNToE\/GqjD4GRei1ibfRea3QI+GWNbvVuVZ47coWTh2YI2leLmNFA1ugZuho1uTTQlTTbGN2Zuv137Mc9FJEuA5xn67Z1XdVcF95hGtjG6B5y2Jd7sOLZt7tk0lXw0GSHSVxX3LUGtjF6cDOKb7rppuTI1Rxu\/jaPG\/FC6aCtw+HTQNbomsHY3LjHn+eeey5U8Qapo0R5BaL+GUoNZI1uJLsIacS7y+aNSh1A2vUmeWiGssW10Clr9LJeXHV2ral8X62cX8eHTwNZo7ve7Jqzm6tGtLcgXV\/SPOkY9dI1bKuBXQ44JrWC9\/4ykr6f9nct8xvTN786ti3H3qeyRnfFyTVnq3ZbNC\/Zua\/mrQyPVl2P7r0oU4PjH06claZf9HAWnl1\/XLrxv\/8qm7e5zCMDUULW6GpesGBB8T0Tho8tmjB37w19DVs1sHHt92n9u891BMps5dDfWEuj97faqc99\/bv\/NWr08cPGn1YNTCm10Qem6slTUUujuxvnxUUHMlWY6AGNRaCyZX6OfkMd4pEnHvg67K0Gska3N3cpkgG8n2617kg2jmddg7Zn71QU30HxuQ98rBWAo198dDLvo\/soARCHk9cN\/PGfb0173fhWFh7e+C\/prEW\/y+ZFmW7qnqxls0aPvbmDGCt55\/C2bwzN4GO9nz5WQ31BidFtCat0jNzrjxKU69jwv8tSJzDIhVVZzkHEs0avVuxgpvwWqcMaHaNK1y6t47SiwV\/n0smCBi7i3Ybrlv05dQL\/9\/X\/dFvlpC2fNboRzaWbg0luxMfRK8M5uMmNVrRjASPiE58C8dlLU0mU0bly8cDVYW80kDU61g5gHMRYUHnoohN4zm4ednBTHpHo2wHj4rdixYris5zWCsr4NquwhsFpoKXRGdVBTCy0HMwwuBcdnM51KmLww0dZaZ\/sNPLDo\/AE8kA5Ll1D7zTQ0ui9q2JsTjFVlF17lMjhIq8OJ66BptGNtuoe2pYtB+jQd1IteuXiWby0Sxrx\/TQPdHyIwDYNiMN1UsdkoW38ca+0+7\/e2xH8bt\/DBiZ+0+gWb15R4sLbATr0nUiJPm7j6EjWB9YJMX2YMhjZu3NAHK6TOiYLre2eY9VOYJCyN40+iEoZXoeJThXze9StA0SeeOCHMVy79K7UCQxyizhQow+j8aaizLXRp6JV27RpChm9TUvr7KYGdhqj\/82\/PZE6gWn\/cGJTSVMtMqbRncZZaQNbLenq0emwKKSThy1orcCHpW2dytnS6O7Dufp86623Ft9lx9jfehEO49FpJw9b0A5yNU2ng4Ss0R2cOB51TPrDDz805ckdnTYz68jQaCBr9KGRvhZ0QhrIGt0hiteXXJbYY489mox5AEen8tA0M+rIUGkga3QtcCLGvd92223JI1H33x2dMrg8NDUMpwZaGt3zbyPd5UhHo55\/OysfzmZ2I3XnZYfmgUu1abFCjxW7RdzcuXOTz17aulXp6\/RmDfz62dvp10\/fTr\/95dPt4J\/+\/k\/pb6dt2A6PVpmNq7\/azKTPv9mRbu6O1TtjhwzmcRcjbeV4gsDX4VYNrFv2aFrzn\/+RhfP++q1018zfsnlRZiun\/sWyRm9X3UQvRrbjW+cPRgNZo7v06EaLS5BVMeDkoanmTea0Y9VOwLw8mdvTjWxZo3PpVu4WcG6xRAXicPLQBH4Ywj+c+O+pExjkTZZB6y9rdEK4AevWq1sszt6BOJw8NMMA65b9Oa15cnSOzUBzjs3kRZlhaGOnMrY0OkaMa2SXAU7esMDGNV+nYkVtVV2BvTZ8lf7xT5ta5is3LO3sRM4xjd4Jo5q2Uw3sOPra6DtO9zus5pZGt2hzGmcur4KrzPbyO0zquuKuNJA1uoMXryr71kx5Po+4G60OarqqOVPYSV90MPEMSY3qgQayRvdGqgOYfhi2lcw8i9eVvZsOxOFa0df4iWsga3QHLw5gJs6285KM3M\/30zuXaOqWyBrdwYsDGM\/OBzV3e2Gxn++nT10Tdt6yrNEZmsE9R\/cMPebZCPu1kCu\/sFiOd96susRYGsga3VxusRYLt2ooD81YjPuVd9RRRxWPdz3inQiceeaZyV9aBMqTUxxcdtllXfHGrwrl+vz1R6AuIK9K32kaP23YCu1jWaO3L9YfCi4+OJfjcP6Inls7l19+eXrwwQcnDKFsCg+FiYNueefkGqs+ebkyneDOOOMM6ukImkbn0rlt99sjHu68GqJD01FNbYhz7ryMY3R\/tfCqq65KNWzVXUJXfgAABvdJREFUwZIlS9podvvsptG5a27b2XrEq2490ujQbM9u4hivJnsn3TYNiMOVOTK80V7DOyl0QCdlHY0n3jR6ldhINqKrIx9OXpW+27R30RnZkzwgDtct37r89hpoaXTGdhHSyB\/UX3Zwyza8ifj24vYO4w2emLa0tXecW3M66KCDktfCBlVfK0myRjeS3ZHjwgnqTpwOIF3+vFgrppMdT+na58uVvoRpe6rN\/ZSbHufNm5fU2896xsM7a\/RywTiSLS+qyvnDGGfg6MRLly5NTh\/h+tUWa5THH3+8YO8AqojswJ+s0eMY1n04yphKf9nBiHPoVO3E2tovOzhevvPOO5Mr5P2qoxO+WaM7hnUtyvzqzRZP2yyqzIMUNmfOnE7qmJS0pimCaWu\/R5\/FL1DfZICs0QnGyD4UyPDxQSChDwpSFJoahlMDLY0+nM0Zv9ThzsPdj7\/k8FPudEbnpXLuPNz98Ju0fQt2OqNTia2nBxsWqaeffnoa9IURMuxI2CmN7sDJls1jYwtV7+fpCDvSEIOsu6XRjQIrTgcZEXeCBSc9SCH7UZdFqUUq0An6UUeVp47lucWg6qvWH+mWRmdso4GAgzqGDaHqsL8ayBrdSHZcqGda3Q7sGLa\/ba25b9FA1uhb8opgKh7DFg3biX+yRp\/Kx7A7sa2bTc8a3V52qh\/DNjWwE0ayRqeH3DGsRZ09rb+25BweXTeABwgeFozWE5HuNPQ06+WXX07CVmWtUarPtMlgZwKGfXei7YsWLUpj6bExVmZVcYziMaQvTdnyVPO7SdstXHHFFd2wGFdZdTiR04EV8PqURatn67ZvdizXXXdd0jnkDxMw+NVXX508FR1L7gZlVwl0BD3eC4wYRb4bqhTG\/QdumELtOvzww1NcJpR2Mlc+nNEZeDMndcPUNp3XNbO1a9e2Fbuhl2s8Sr2b63NS5RFqo9FIGHF7r732WpoxY0YB0Rl0CHH5AVwlXkAciAdIg0gLdTwnY+pUtzR8yBO8dcSQVX61\/pkzZ0K3BJ7Kn\/1cvnx5QeNvv46MjKRVq7b+GWvbVKM9HsgUhFt+qvKEXEJ6IM8W0mYAZ8rxiTY0aEG0MQjpBB6gUy7y2oV0ojN7B3Dx4sXtyFNjZGQkabyCvhnnrydxc+D1118vvgDtHvb69eubzAi2cuXKNGvWrBQLPvSuHukY1QY1C7aIGF3K8iLcrHROHjdAXUaQB9RPFnUrp+HTpk3bvpZRDIM5b9C+8FR777132rRpU9KWUZJt\/vNq2yBGE8p5tKy+KngMbR00SrbdfzIdeeSR6ZJLLin+ECGjxhUtchloOrxpE19t4qbHa3gd9ayzzkqt6q8K1FzIUaL5muGDSBzuiCOOSI4PNdpI0UAjEp0KhUCc4cS7hbHkMWIB2cioLnVz0+I5iPOGHfU0zbuB9Ec2N31HRjYPtmOPPTZNnz69GDyRr028j5c60fcamkbnzrh6K3M9DYjDMYC0Xrlhw4ait+qR3KA\/u6WnytcR9NheCDmWPPgbiTpYKAqOosgnPpmATGTLyZTzNtrEI2ljrky3uIb7W+Y4FTBiuJgVK1Y0ef\/222+J+4RDI0NH0AmUo3ydAI24\/G4BX3WFPPgH9Op6NEOMjGwecVV5q3fo5GtvdHCdvAxc9njdMV7tQPvb0Uw0v6FH6VkaadXKDTKoEW6epWiunfssV4JGD2bo2L4deOCBY24XKG28nqAsT7neiMvHC8\/AGTXmz0i3C83l5nTlgla7tD03DdDTROb04J0Lcx1Pm7RNG3NlusU1Fi5cWPCI0CKMgRmaQHowXEFU+bEfZGhoyrKwKiud0AcffHDzsMQ2iELRV0FdIyNbR11ZnqA1kkIe+Tqpfbd89VsciedAm3gO00bkw1kcKqc8vLZaK7gaLd1v4GV5W597YWz1aZOOaO6X7jU0NBxTofmZUcJt2a4xou0UnJU5sHVCD4dGaD6Hp9hQIDfsJm3QwJsi1FeFaDxae078c\/LYLVjdR759dtT\/wQcfJN6nyjvSyljBh3LhyUhm8uOj\/a4qG9Xy+w3q4T1Mi9ZQZOBdH3jggeZq3HYO9EqW5kIOQ0oxws2jFGFURZyr58oJZ5WMlsIIGDB\/\/vykAeHu8RSPfPGAyJMWj8ajxRdOHeSBC2BweaCaP3v27HTqqac2lYWmDOh5JyvmMp4MwV996Mr53cRto6oy5XBlGeyO0ES92rx69epIjhmibdeGbYwe3MzrXKd5jTEYmlukDAb38f\/yaIlykz0kP28wkXe6s20bEJKHtFXuVXVZo1eZm5vLq0kdQseo0g1D2h7YIsncPQzykpGuezm\/Z41uRHDvephKjXhznbQRb6Hjmbu8YQOeyxTEDQ6L7HPmzGk5ZU2kDf8PAAD\/\/4Ri+PAAAAAGSURBVAMAshAKn4dgKFAAAAAASUVORK5CYII=","height":100,"width":100}}
%---
%[output:5f7b5ce3]
%   data: {"dataType":"tabular","outputData":{"columnNames":["tenure_band","GroupCount","mean_label_default_12m"],"columns":3,"dataTypes":["double","double","double"],"header":"5×3 table","name":"ans","rows":5,"type":"table","value":[["1","1642","0.2734"],["2","1508","0.1691"],["3","2284","0.1769"],["4","2577","0.1696"],["5","1989","0.1724"]]}}
%---
%[output:34c48d63]
%   data: {"dataType":"image","outputData":{"dataUri":"data:image\/png;base64,iVBORw0KGgoAAAANSUhEUgAAAH0AAAB9CAYAAACPgGwlAAAQAElEQVR4AezdfchmU78H8DWjkELejtejGYkpnjreivMHcjLlrUZIh9RMiAzjJDKh0Wi81BQnIRNFEYnpKEX5w0uEMjiaJBKThuEw3jsMnpnn+ex5ftezr33vfV37uua+7uvl3nf97rX2Wr+11m\/9vuv1t9be19y99957W0OzSwdzU\/M36zTQgD7rIE+pAb0BfRZqYBZWuenpDeizUAOzsMpNT29AnzYNNBmNsAaanj7C4AxKtAb0QWl2hPNtQB9hcAYlWgP6oDQ7wvk2oI8wOIMSrQF9UJod4Xwb0EcYnEGJNm6gD0oPsyrfBvRZBff2yjagb9fDrPo\/EqA\/8sgj6a677ppVih9mZYcOOsAXLFgwTB3MurKHBvoJJ5yQXnzxxbTvvvumb7\/9dtYpfpgVHhroKr1mzZq0bNmytGXLFo8NzZAGhgb622+\/ndauXTtD1WyKyWugI+gWV2+++WZCV111VbbYeuaZZ9L8+fPzeQzMf+CBB6Zjjz12Jmhsy6Cj1ONfJegWWIcffni69dZb088\/\/5xlazjmWbFiBWegpDK33HJLuv\/++xvqoAM6oqtewCgF3SLr4IMPTi+99FL6\/vvvW\/l99tlnWZg4PK2IAXhURC9ftWpVWrp06UTQww8\/nGnqv\/93brrpjZ1a9ORH22Hota7yoyO6yjKu+W97aTWZh8G2adOm9O67704Evffee5kK\/+\/\/56T1m9tJRK91jfyk7YVKQbfIoujTTjst7bXXXq389O5FixZlAOBpRTSesdJAKehqsHz58mwoX7lyZdp9993TJZdcku69994McHF4poNMGeeff36azjynQ65JzqMSdJV+4IEH0kknndRGDTg0M95UCrphnLXMNq1YPWHi8BTjmufx0EAp6OMh+lhIOZJCtoEexhhzd8zjDDN5Mrd\/8cUXqVnIjSSetYRqA918bQ5nD2eQeeyxx9rmc3FoyZIltTJvmEZTA22gh4h68cKFC5OFXIQ17uRooBT0yaleU5MyDVSCfsEFF6RXX301O2zJz+n8zeq9TJXjE1YKulO0Cy+8MAP8oosuShZu5veY65999tlmITc+GE+RtBR0t1n22GOP9PnnnycWM4u6Qw89NAMa4MyzGsaU3JqAsdBAKehFyb\/++uu0\/\/77t4I1CA2jFdB4ZloDO1ReKehW74b0sLrp8XGcqsf\/9NNPzb22HVL7cBOXgk6k2267LTtoYbCxddMIGG3s05966qls2MfX0PhpoBR08\/Xq1auzUzYGG9VikAH4Kaeckp5++mlBDY2pBkpBN1+bt8e0To3YXTRQCro5PS5R6PVd8miix0wDpaBbwLl7ZfH2xBNPZPt1RpmgxjgzZigXxC0FXU9nezeHl5E4PIW8mscx0UAp6GMieyNmnxroAHqfOTbJRl4DDeh9QOSeuTVPkYT3kd2MJ2lAL1E58IqAehaOVj70P6Vv3fTztklJ8QMPakAvqBiowCt7nUo48P+yz7ZU9paKOOkLWY7cYynotmy2ZW6+FiUWJg5PMW4SnoEGvCpQDzjggKyaVW+pZJEj\/q8U9BGXeUbEG2dQuymoDXSHKwwwDlb6vQ0beciHv0oAlj6vPeML8qZsFX8TPn0aaAPd4QpjTNyQcVvGc5EcvpSJ4IrVcccdl+6+++6M+IWV8bLv77LLLhlf5F+Vb1n6Jqx\/DbSBHtmwtrG6OVKNsDoukH\/88ce0bt267CRu48aNSVh72u1P8+bNyzwbNmzI3ObfzGmgBbqFmQVaDLWdXHz4i2K6XeNqlStWEScs\/Hl3v\/32S3p6Pqzxz4wGWqBH746htpNrFMBfJqKrVRGe90dYuG7gWDdYP2hgVQ3JajrSNO70aKAF+vRkVz8XI4DbOG7bamD8N95445Tv2cQWqX7ODWc3DZSCbujW8\/TAMhKHpyxzYEZ43h9h4Vq0eS89poLnn38+7bnnnun4448Plszt92sLWeKKf0YPe\/EiCa9IMlHBpaAbug3hemCerOp96O+hhx7KrkMXNVE2nJeFFdPF82+\/\/ZYGvbADLMtalcVNfMgzqW4p6FWV1RheeOGF5EUI++wi3zvvvJMOOeSQZJuG+IUV+aS1R499vGd5alDKKPJP5zNQ9fBuFrfpLHPU8uoJ9BDe\/Tn77HgO14VJIF933XUJ8QsTD1hAM+Ma0m+44Ybkk2WmD7dz8LiBy50JmmSLWzf99Qy6ubzTvfcw8JgW+EMAQJvDY+8fz\/iQOGHB37vbpKirgVLQAWuxphcW6bDDDkvNvfe66h1NvlLQzatlCzk9srn3PppA9iJVKei9ZNDwjp8GKkG3+m7eTx8\/QOtIXAq6lbYtlPmcxYy1zImbfTrbuteVTQF1Cmh4Rk8DpaDbjtmWeVvVihrQbOWABnjzfvroAdmLRKWgFzNgVcubVDUIDaPI1zyPhwZKQdejDem2bqqhx3vFybMe32mfjn+yaPJqUwq6arKOOfpkKmVQ0Qgcg9q2Nft0GhpfqgTdXM5KFlY1p2IAb\/bp4wt2SN4C3dDNCsc2nvcHY+NOjgZaoE9OlVKKkzSnaXkSPkn17LcuLdAt3nyIwAd\/zd3mc3579SIZEYwG\/RY6yHSAne3n5d302wIdo\/nbvB1GGAYZz0Vil9dIpBk1ArrePZvPy7th0gZ6MAMUsFbtETZu7mw+L++GVSnokch2LYZ2CzzPLkIw0wZP4\/argeGlqwTdK0Zutgzrx\/iGp5LJL7kUdIs0Frhh\/hjf5Kt+eDUsBX144jQlz4QGSkG3kLN9c5rW\/BjfTMAws2WUgk4E2zfD+8oB\/xifshqaWQ1Ugk4MW7biHl1jEDdMir24\/XiRxA1TtnEouyPoo1gBoFZZ3Ly1cumll46i2CMlUyno9uSxP8+7woctPdD17qLFzU9T+0lq8cOWcbjldy+9DXRGF8aXRYsWJabY\/NDuWbh4fN2z7s7B2BONir97in9ylFnc1m+e80+GxlepgTbQr7jiioyRawWfPfzjn2fhHsPl75fctvWVijqfKum3jCZduQZaoOu9LHBW7C5QlLEL\/+STT7J30PCX8dQNA3jdT5XUzbPhq6eBFuguOrrw2C2Z+3L48Hfj7RTvoqVbthpS8AkLf+MOTgMt0AdXRHXObtlGbN4fYY07GA0MFfQ6VTrmmGOS1XpQrM7\/ss+2FHTREVvTf\/zr1vQvu21rZVkVV0xfTLuj8UV5L\/37FvKss87K6tAt705po\/55N\/JrVbqmZ6ig54fzvJ\/smzZtSkzBl112WdvHd+3Rxf\/nkVvTHf\/+14z4\/+vftiYkDgkTzxWOhAOAK3wQ8UV5PZOZDYHbqWy8+II8SxPPRVccHdGVfOvSFNCrrkjF1kp83cw78ZUN5\/kwFVm1alVaunRpQx10QEd01UnXxbgW6LZkbsvk9+ZV\/oULF5Z+c6aYeadnX6nweRJbN8QvLJ9GZbTkht7NRr0yPdBRXmd1\/C3Q6zBPJ4\/PkgDZZ0oQv7C6ZTjzd0EzRiB+Yd3Sz58\/PzEwRbq8UUj6l19+Ofuhoueeey4tXrw45d\/cdbEklfzJA78vZGnAwcKCGeVwH3zwwURO\/Hjy8W+88UZ6\/fXXU8SJHxQNDXQVWr58eYrRhF9YNwpFxY3d4Hd7Vxjl4onwortixYosyNu4rIwWRhqBxiDdDz\/8kP2kqDd6GKG++eabhNd8euSRR2YNQhl58gLIPvvsk30SzXSk8cjLm7+MT+p4xx13pKOPPjr5gpa6ahzi4\/LpnXfembZt25ZOPPHErFGSJxN0AP+GCnqv9aFMpuBQFGXmCYi\/\/\/57su7IgxJ+vemII45IbAwopjT2Aj1M2IcffpiJpdf52lW8wvX444+nV155JQPm\/fffbzVW5RsNNm\/enBibNA7p3EWQNkavr776Kv36669pt912S+rBOPXpp58mJ5kKFK9B\/Pnnn+mtt95Kjz76aKoaWfDvCI0V6Cq6ZcuWpPfxFwmI9913X\/rjjz8SIxJA8nTttdem7777LtsN4I303tsDho8XRliZ60OGwBUHaL2Vvw5pCAANXvKFP9y5c+cmPGvXrk1GDzJqsL2WFflVuWMFOiV88MEH2efK9MxipYRZH+iJO+20U\/Kc55Ge8s8888x8cGIVNEps3bo168EiP\/roo3TOOedkX7P2jKST\/sorr8zme8NzvjfuvPPOmWymEOZqvT2GaWVosBqXz6H6Hp88Y2qxn991113Txx9\/nMkjziig0S5evDj7dp8GYE1gpBDfL40V6Cq5\/O\/rAACZiykhT8LEXXPNNSn\/8qV0QXq1+T8PljigeElzzpw52dwsLE\/4pZNeOH5laEh6JUAvv\/zyrNHYegrzpev47Kn0evHFF1+c\/XCxb+ctWLAguYDK71qaUei1116TfRtFWRqAHZYy2xh6fBg70NVPpVWeEvIkTByeKgoFArjII+7UU09NJ5988pQtKX4g48mni96Yj9MwyQX4mNPz6SMNniCjRnFkyZcznf7RAn06a9bkVamBBvRK1UxuRAP65GJbWbMG9ErVTG5EC3TbgtheTG5169fMtui8886rnyDHaaWOckF9e+VT3HqyD9i7x84ltn11C8lAl+nZZ59dN83E8wH89ttvT8Xj3roVt1JHdfmr+ABuW5ePB\/jVV1+dfZQ5Vv4siqtXr57yUyj5dHl\/Bno+oPEPXwMaHSOML27\/8ssvbQIx37JIhnFHpIMe1sSwCQjrRHP1cvtJRgL2Xi1JAgcGMXxw8QkvI3GGmCeffLJ1IOE5P10U84s88eCVRz5vrRwJ48obn3QIP1ljmON6xo+K5eEXjvjldc8997TkpWTKRno5QwwbvrIjjXKD5CG8jKRB4vBVlSW+jEwrDnxMuez5eR42gLxNIB9X5lcfdVNXOiL\/XJl4iEIYEwjqYIN1yxDCZe0SXpaxMI3GgQF+p1LCmCO5wDj33HPbfm1RmXi1TiZLN3E1APwElV\/e0DJv3rzMkiWNAxcNlUGDYoQ5vPAsD3K2yb9sWXZdSbj8kfxZ0aQlrw8iaijKvPnmm5MhUzlLlixJwtWfHvA7OdPj1Ete3aiqrKp0MFFuVXwxnCxO6DZs2FCMaj0fddRR6frrr88shnNbof\/wUBoAfAOWAgRzPas4QIQViZJYmoSzWjlhcjGCYjSk008\/vc2O7fzciRh+\/vzwFGUoVzzSKGNIE668\/HVtpk98yqwjv\/QONqQhr4and6u\/sDz5Smb+uaw++fiiv5eyimm7PWuQOgB86KWK3wWMiJ8CuuNFV5wNbYaCIM9VGQrXUxxG8COtTutjf\/aMgGmokaeDEQcUwtetW5cdS2qxnvEBOYQURnHA4e9EbNh15C\/K2ynPaBxxXp8fMTqli7heyoo0dVyAw8WoGR2uKl3+VG8K6IZRP4dpaDOU5amObbusUL2dYJSmxcnTEBk9HZh6rR6qDMNhHvCyPKvCDjrooOznPKdTfrKQi9zqoWdpuL2CXyVzP+F5wE0HveQxBXQ9MRUQPwAAAa9JREFU1FxXHNK6Zap3GSWCT+OZM2dOdvatB1txmjtDQCNA9HRpKFZjO+OMMzxOOfDIAmv8+\/LLL1M\/8tfIOmMhf4CvkZZNBxnjAP8F4Bo2eXotKgNd1w\/QKD96ox4aGVqNWoVWVdJ8SBj8eCyqNm7c2JrHI3\/x8hXPH6Rc04PrQsWhPXjquOvXr88uEQJGOZGmm\/zBxyWHITkavh5tWjLtiFc\/gFsHGKWEzRSpE90BvNuQXiVTBjqFYzD8Ak7rMXyZd7kIqH5LraqSgHIJAK\/zYXNwrEDlJ17+4sO4oEcaBZSNQo5whfVDylNOL\/Lny1FHgBrGNfQ1a9akvPxRP+Xk082E30UOI6S5XB3zBLs6MrRAjzkrWo8K6S1BdfaGN910U7YlkCYADyE8C0eUqRxlKid4uBpLEXRpkXgkXlp5eEbyycvoWVlBxbj8c6f0waf8yIvrWboyEofEkSPy8IzKwoQXSeOTFn\/EyVf5ZZTXR\/CX6SoDPRiG7Ro+TS0EHbYstcofU6aRAN08ZVVsCjGUjqkux0bsaQHd8GMYMhz1U3PGDkP+juTRT7mzNc3fAAAA\/\/9k3tHTAAAABklEQVQDAMJWp5+D4bsaAAAAAElFTkSuQmCC","height":100,"width":100}}
%---
%[output:66b2336f]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Iteration limit reached."}}
%---
%[output:7bd7e074]
%   data: {"dataType":"text","outputData":{"text":"AUC featBase: 0.7388\nAUC featNew:  0.7509\n","truncated":false}}
%---
%[output:68c4b69c]
%   data: {"dataType":"text","outputData":{"text":"    <strong>Fold<\/strong>    <strong>AUC_Base<\/strong>    <strong>AUC_New<\/strong>    <strong>Difference<\/strong>\n    <strong>____<\/strong>    <strong>________<\/strong>    <strong>_______<\/strong>    <strong>__________<\/strong>\n\n     1      0.73567     0.74601     0.010339 \n     2      0.73082     0.74712     0.016296 \n     3      0.72827     0.73994     0.011666 \n     4      0.73932     0.75316     0.013844 \n     5      0.76038     0.76839    0.0080164 \n\n","truncated":false}}
%---
%[output:4bf9165b]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Iteration limit reached."}}
%---
%[output:3b228e57]
%   data: {"dataType":"text","outputData":{"text":"Warning in set 'New minus logs', fold 1\n","truncated":false}}
%---
%[output:48355924]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Iteration limit reached."}}
%---
%[output:80c71622]
%   data: {"dataType":"text","outputData":{"text":"Warning in set 'New (all)', fold 1\n","truncated":false}}
%---
%[output:28049a3b]
%   data: {"dataType":"text","outputData":{"text":"             <strong>Set<\/strong>             <strong>CV_AUC<\/strong> \n    <strong>_____________________<\/strong>    <strong>_______<\/strong>\n\n    \"Base\"                    0.7388\n    \"Base+is_new\"            0.74659\n    \"New minus logs\"         0.75117\n    \"New (all)\"              0.75088\n    \"Final (capped late)\"    0.75167\n\n","truncated":false}}
%---
%[output:71793516]
%   data: {"dataType":"text","outputData":{"text":"Final model CV AUC: 0.7517\n","truncated":false}}
%---
%[output:0696d608]
%   data: {"dataType":"text","outputData":{"text":"    <strong>group<\/strong>    <strong>GroupCount<\/strong>    <strong>mean_pred<\/strong>    <strong>mean_actual<\/strong>\n    <strong>_____<\/strong>    <strong>__________<\/strong>    <strong>_________<\/strong>    <strong>___________<\/strong>\n\n      1         1000       0.048831        0.044   \n      2         1000       0.067389        0.058   \n      3         1000       0.085565        0.085   \n      4         1000        0.10507        0.112   \n      5         1000        0.12525        0.109   \n      6         1000        0.15128        0.156   \n      7         1000        0.18862        0.195   \n      8         1000        0.23985        0.245   \n      9         1000        0.32607        0.323   \n     10         1000        0.54987        0.561   \n\n","truncated":false}}
%---
%[output:7ee1fd99]
%   data: {"dataType":"text","outputData":{"text":"Offers before budget: 1136, total L: R1413202\n","truncated":false}}
%---
%[output:69cbf3f7]
%   data: {"dataType":"text","outputData":{"text":"Funded: 763 loans, R999886 disbursed, expected profit R67813\n","truncated":false}}
%---
