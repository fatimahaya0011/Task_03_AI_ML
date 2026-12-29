# Customer Churn Prediction

Predicts whether a telecom customer is likely to leave.

## Dataset
IBM Telco Customer Churn sample data: 7,043 rows, 21 columns. Downloaded from IBM's GitHub repository
(IBM/telco-customer-churn-on-icp4d). It is sample data, not records from a named real company.

## Workflow (and why)
1. Remove the ID column, then 22 duplicate rows. The ID is only a label. Two different customers
   could share all other values, so this removal is a judgement call.
2. Fill blank TotalCharges with 0. These customers have 0 months, so they have paid nothing.
3. Add two features: number of services, and average monthly spend.
4. Split 80/20 before training, so the test set checks the model on unseen customers.
5. Scale numbers and encode text inside a pipeline, so nothing is learned from held-out data.
6. Try feature selection (best 20 columns or all).
7. Tune each model with 5-fold cross validation: train on four parts, check on the fifth, repeat.
8. Choose a cut-off for each model on training data. Missing a leaving customer matters,
   and the default 0.5 is not always the best choice.

## Model selection
Decision Tree, Random Forest, SVM and Gradient Boosting were compared. The winner was chosen by
cross-validation ROC-AUC (how well leavers are ranked above stayers; 0.5 is guessing, 1 is perfect).
XGBoost (optional) was not used.

## Results
| Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Gradient Boosting | 0.850 | 0.842 | 0.786 | 0.582 | 0.680 | 0.627 |
| Random Forest | 0.848 | 0.842 | 0.778 | 0.562 | 0.726 | 0.634 |
| SVM | 0.835 | 0.830 | 0.752 | 0.523 | 0.710 | 0.602 |
| Decision Tree | 0.834 | 0.820 | 0.789 | 0.599 | 0.618 | 0.608 |

- Gradient Boosting and Random Forest are practically tied. The gap is much smaller than the
  variation between folds.
- Always guessing "stays" gives 0.735 accuracy, so accuracy alone is misleading.
- Feature selection did not help: every model did best with all columns.
- Contract type mattered most, then months as a customer. The two new features were not in the top ten.

## Limitations
- About 4 in 10 customers flagged as leaving actually stay.
- About 3 in 10 leaving customers are missed.
- The data has no dates, so we cannot test on future customers.
- Important features show links, not causes.

## Future improvements
- Choose the cut-off using the real cost of losing a customer and of making an offer.
- Check whether the predicted percentages match real churn rates.
- Test on newer data.

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py
