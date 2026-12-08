# Automobile Insurance Fraud Detection using Linear Discriminant Analysis
  **Tools:** R, MASS, caret, ggplot2, pROC
  **Method:** Linear Discriminant Analysis (LDA)
  
## Project overview
This project applies Linear Discriminant Analysis to an automobile insurance claims dataset to explore whether numeric claim and policy attributes can distinguish fraudulent claims from genuine claims.
The analysis uses six numeric predictors: WeekOfMonth, Age, RepNumber, Deductible, DriverRating, and Year. The target variable is FraudFound_P (0 = no fraud; 1 = fraud).

## Workflow
1. Load the dataset and prepare the binary target as a factor.
2. Select the six numeric predictors used in the analysis.
3. Split the data into training (70%) and test (30%) sets using a stratified split and a fixed random seed.
4. Fit an LDA model using the training data.
5. Predict the test set and evaluate the predictions with a confusion matrix.
6. Visualise the discriminant score distributions and ROC curve; calculate ROC-AUC.
   
## Key findings
In the reported run:
- The test set contained 4,349 genuine claims and 276 fraudulent claims.
- The model classified every test observation as NoFraud.
- Accuracy was 94.03%, but fraud sensitivity was 0%.
- Specificity was 100%, balanced accuracy was 50%, and Cohen's Kappa was 0.
- The ROC-AUC was 0.533, only marginally above chance-level discrimination.
The headline accuracy is misleading because the dataset is imbalanced: approximately 6% of claims are fraudulent. The model's failure to identify any fraudulent claims shows why accuracy should not be interpreted alone in rare-event classification.

## Visualisations
### LDA score distribution
![LDA Score Distribution](lda_score_distribution.png)
The score distributions for genuine and fraudulent claims overlap substantially, indicating weak separation between the two classes.

### ROC curve
![LDA ROC Curve](lda_roc_curve.png)
The reported AUC of 0.533 indicates that the model's ability to rank fraudulent claims above genuine claims is only slightly better than chance.

## Limitations and possible improvements
- The fraud class is underrepresented, which contributes to the model favouring the majority class.
- The six selected predictors are mostly administrative or demographic and may not capture claim behaviours associated with fraud.
- Several potentially useful categorical variables were not included in this version because they require encoding.
- LDA relies on distributional and shared-covariance assumptions and may not capture more complex class boundaries.
Potential next steps include encoding relevant categorical variables, addressing class imbalance, tuning the classification threshold, and comparing LDA with logistic regression or tree-based models. These are proposed improvements, not results claimed by this project.

