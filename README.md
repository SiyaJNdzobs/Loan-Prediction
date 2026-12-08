# Loan-Prediction
# DIRISA MATLAB Challenge 2026: Short-term loan offers

  We determine default risk for each customer on test, decide if 6 or 12 month loan term would be more profitable and allocate funds on customers with higher profit until total R1,000,000 budget is exhausted.

# Files
Challange.m: the full script. Reads train.csv and test.csv to generate submission.csv. Place all three files in the same directory to run the script.

submission.csv: columns customer_id, p_i, L_i, n_i.

figure_p_distribution.png: Probability distribution of customers prediction of default who were offered a loan in comparison to those that weren’t.

# Preprocessing
The data had no missing values. contract_type was converted to categorical.
balance_ratio: outstanding_balance / monthly_arpu. Tells how many months of customer spending they owe on loan.
We split train.csv 80/20 into training and validation sets (cvpartition, rng(1)).

# Model
We used binomial logistic regression (fitglm) as suggested.
The most predictive variable of default is number of late payments, each of which increases default risk by 2.8 times.
With balance_ratio validation AUC is 0.758 and without it’s 0.753, therefore we included it in the final model.
The average default rate predicted by the model is 0.187 compared to the actual default rate of 0.196.
The final model was retrained on all 10,000 customers.
# Decision rules
L_max = min(2 x monthly_arpu, R10,000).
We calculated expected profit (section 7 formula) for 6 and 12 months, and offered the customer the term with the higher profit. Customers with expected profit less than 0 were not offered loans.
We then ordered the loans with positive profit in descending order based on profit per rand and funded them up to the budget (section 9).

Why did we fund only 12 month loans? 20% higher return on the 6 months difference with only 5% more funding cost. Loss from default and R30 fee are the same for both. Expected value for a 12 month loan is therefore always more profitable than a 6 month loan. 208 customers would be profitable to fund on a 6 month loan compared to 1,132 on a 12 month loan.

# Results
	
Customers funded	756 of 1,132 profitable (all on 12 months)
Total lent	R998,502
Expected portfolio profit	R64,348
Highest default probability funded	0.155
