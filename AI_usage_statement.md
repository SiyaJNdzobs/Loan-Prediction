# AI Usage and Learning Resources Statement
**DIRISA MATLAB Challenge 2026**  
**Team OptiMinds | Sol Plaatje University**

## 1. AI Tools Used

The team used the following AI-assisted tools during the development of the solution:

- **ChatGPT (OpenAI):** Used to understand challenge requirements, plan the modelling approach, explain MATLAB concepts, troubleshoot errors and review project documentation.
- **Claude (Anthropic):** Used as an additional learning and problem-solving assistant to explore approaches, clarify technical concepts and support development.
- **MATLAB Copilot:** Used for coding suggestions, programming assistance and troubleshooting when development challenges arose.

## 2. Academic Learning and Additional Resources

In addition to AI-assisted tools, the team applied knowledge and practical skills acquired through academic coursework and independent learning.

- **Introduction to Computational Mathematics:** Applied MATLAB programming skills and computational concepts learned through this university module to support data exploration, mathematical analysis, calculations and problem-solving.
- **MATLAB Works YouTube Tutorials:** Used online tutorials to strengthen our understanding of MATLAB, explore practical implementations and learn how to apply relevant functions and techniques to the challenge.

These learning resources helped the team connect theoretical knowledge with practical problem-solving throughout the project.

## 3. How AI Tools Were Used

AI tools supported different stages of the project, including:

- Breaking down the challenge brief into manageable development tasks.
- Explaining MATLAB functions and concepts, including `readtable`, `groupsummary`, `cvpartition`, `perfcurve`, logistic regression and model calibration.
- Providing coding suggestions, examples and code structures for exploratory data analysis, feature engineering, cross-validation and model comparison.
- Supporting the development and debugging of expected-profit calculations, lending allocation and submission validation.
- Assisting with MATLAB Online and Git/GitHub setup and troubleshooting.
- Reviewing and improving the README and project documentation.

## 4. Verification and Independent Evaluation

AI-generated suggestions and coding assistance were evaluated rather than accepted without verification. The team ran the code in MATLAB Online, examined the outputs and used the results to guide modelling decisions.

Our verification process included:

- Comparing the engineered nine-feature model against the original seven-feature baseline using five-fold cross-validation.
- Examining tenure-related default patterns that motivated the `is_new` feature.
- Testing logarithmic transformations and excluding them when they did not improve cross-validation performance.
- Examining the correlation between the raw late-payment count and `late_capped`, retaining the latter because the two features were highly correlated (0.9988).
- Comparing model performance across validation folds and evaluating predicted versus observed default rates through calibration groups.
- Checking the final submission against the challenge constraints, including the 2,000 customer records and the R1,000,000 lending budget.

The team also reviewed MATLAB outputs and assessed whether the final modelling and lending decisions were consistent with the challenge objectives.

## 5. Team Contribution and Responsibility

Team OptiMinds remained responsible for the development, execution, evaluation and final decisions throughout the project.

The team combined academic knowledge from Introduction to Computational Mathematics, practical learning from MATLAB Works tutorials, independent experimentation and AI-assisted support to develop the solution.

AI tools served as supplementary learning, coding-assistance and troubleshooting resources. The team was responsible for running the code, interpreting results, evaluating suggested approaches and determining which methods to retain.

**The team takes responsibility for the submitted code, model evaluation, lending decisions and final deliverables.**
