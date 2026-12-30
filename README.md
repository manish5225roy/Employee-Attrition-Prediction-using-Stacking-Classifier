# Employee Attrition Prediction using Stacking Classifier

## Project Overview

Employee attrition is the departure of employees from an organization. This project implements a supervised binary classification model that predicts whether an employee belongs to the attrition (Yes) or non-attrition (No) class using a historical HR dataset.

The main approach is **Stacking Classification**, an ensemble learning technique that combines multiple base models through a trained meta-model. The notebook compares stacking with the individual base classifiers and a majority-class baseline.

This is an educational machine learning project, not a system for individual employment decisions.

## Dataset

- **File:** `HR_Employee_Attrition.csv`
- **Records:** 1,470
- **Columns:** 35 (including the target)
- **Target:** `Attrition` (Yes = 1, No = 0)
- **Class distribution:** No = 1,233 (83.88%), Yes = 237 (16.12%)
- **Missing values:** 0
- **Duplicate rows:** 0

The dataset includes job roles, departments, overtime, monthly income, job satisfaction, work-life balance, and other employment-related attributes.

## Technologies Used

- Python
- NumPy
- pandas
- Matplotlib
- scikit-learn
- Jupyter Notebook

## Project Workflow

1. Load and inspect the CSV dataset.
2. Clean the dataset and encode the target variable.
3. Remove the employee identifier, constant columns, and selected demographic fields.
4. Split the data into 80% training and 20% testing sets using stratification.
5. Perform exploratory data analysis on the training data.
6. Preprocess numerical and categorical features through leakage-safe pipelines.
7. Train the Stacking Classifier using five-fold stratified cross-validation.
8. Compare the stack with its base learners and a majority-class baseline.
9. Evaluate the models using classification metrics and visualizations.
10. Demonstrate prediction on a held-out feature row.

## Model Architecture

| Level | Algorithm |
|---|---|
| Base learner 1 | Logistic Regression |
| Base learner 2 | Random Forest Classifier |
| Base learner 3 | Gradient Boosting Classifier |
| Meta learner | Logistic Regression |

The three base learners generate out-of-fold predicted probabilities using five-fold stratified cross-validation. The meta learner learns how to combine these probabilities. Each base learner has its own preprocessing pipeline.

Balanced class weighting is used for the base Logistic Regression, Random Forest and the meta Logistic Regression. Gradient Boosting is trained without class weighting. The notebook excludes Age, Gender and MaritalStatus as a conservative modeling choice; this alone does not establish fairness.

## Evaluation Metrics

- Accuracy
- Balanced Accuracy
- Precision (Attrition = Yes)
- Recall (Attrition = Yes)
- F1 Score (Attrition = Yes)
- ROC AUC
- Average Precision
- Confusion Matrix
- Classification Report

## Model Performance

The following results were obtained by executing the supplied notebook on its stratified test set of 294 records (247 No, 47 Yes), with random state 42.

| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1 Score | ROC AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.8401 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1599 |
| Logistic Regression | 0.7653 | 0.7139 | 0.3659 | 0.6383 | 0.4651 | 0.7801 | 0.5433 |
| Random Forest | 0.8469 | 0.5385 | 0.6667 | 0.0851 | 0.1509 | 0.7642 | 0.4454 |
| Gradient Boosting | 0.8639 | 0.6089 | 0.7333 | 0.2340 | 0.3548 | 0.8083 | 0.4979 |
| **Stacking Classifier** | **0.7687** | **0.7331** | **0.3765** | **0.6809** | **0.4848** | **0.8017** | **0.5600** |

Stacking achieved the highest recall, F1, balanced accuracy and average precision among the evaluated models. It correctly identified 32 of 47 positive cases. Gradient Boosting achieved the highest accuracy and ROC AUC. Stacking's relatively low precision and 53 false positives show the trade-off associated with detecting more minority-class cases.

Results can vary with the library versions and data split.

## Visualizations

The notebook contains:

- Attrition class distribution
- Attrition rate by overtime status
- Attrition rate by job role
- Monthly income box plot by attrition class
- Model performance comparison
- Stacking Classifier confusion matrix
- ROC curves
- Precision-recall curves

## Repository Structure

```text
Employee-Attrition-Prediction/
├── HR_Employee_Attrition(1).csv
├── Employee_Attrition_Prediction_Stacking_Classifier.ipynb
└── README.md
```

## How to Run

1. Place the CSV file and notebook in the same directory.
2. Install the Python dependencies:

   ```bash
   pip install numpy pandas matplotlib scikit-learn jupyter
   ```

3. Open Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

4. Open `Employee_Attrition_Prediction_Stacking_Classifier.ipynb`.
5. Select **Kernel → Restart & Run All** (or run the cells sequentially).

The notebook displays the training-data plots, test metrics, confusion matrix, ROC and precision-recall curves, and an example prediction. No extra dataset or pre-trained model file is required.

## Limitations and Future Scope

- The small, imbalanced historical dataset may not generalize to other organizations or time periods.
- A single test split gives a limited estimate of model performance.
- Future work can investigate repeated cross-validation, hyperparameter tuning, threshold selection, probability calibration, and fairness evaluation using a separate final test set.
- The model predicts associations rather than causes and should not be used to make individual employment decisions.

## Conclusion

Stacking combines several complementary classifiers through a learned meta-model. On the supplied dataset, it improved minority-class recall and F1 relative to the individual models, although it did not achieve the highest accuracy. This project demonstrates why multiple evaluation metrics are necessary for imbalanced binary classification.