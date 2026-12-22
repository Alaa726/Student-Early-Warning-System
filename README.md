# Student Early Warning System

## A Machine Learning-Based Decision Support System for Early Student Dropout Prediction

## 1. Project Overview

The Student Early Warning System is a machine learning-based decision support application designed to help academic advisors identify students who may be at risk of dropping out and recommend appropriate academic support.

The system supports human decision-making rather than replacing academic advisors.

## 2. Dataset

This project uses the "Predict Students' Dropout and Academic Success" dataset.

- **Source:** UCI Machine Learning Repository
- **Dataset URL:** https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Records:** 4,424
- **Original features:** 36
- **Primary model features:** 30
- **Training samples:** 3,539
- **Testing samples:** 885

### Original Authors

Valentim Realinho, Mónica Vieira Martins, Jorge Machado, and Luís Baptista.

### Citation

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021).
Predict Students' Dropout and Academic Success [Dataset].
UCI Machine Learning Repository.
https://doi.org/10.24432/C5MC89

## 3. Classification Problem

The original target is transformed into a binary classification problem:

- 0: Non-Dropout (Graduate or Enrolled)
- 1: Dropout

Two prediction scenarios are defined:

- Enrollment-only prediction.
- Enrollment and first-semester prediction.

Second-semester features are excluded to prevent temporal data leakage.

## 4. Machine Learning Models

The project implements and investigates six machine learning classifiers:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Decision Tree
5. Random Forest
6. Naive Bayes

A baseline classifier and a NumPy-based KNN implementation are also included.

## 5. Experimental Methodology

The project includes:

- Data analysis and preprocessing.
- Missing-value handling.
- Categorical feature encoding.
- Numerical feature scaling.
- Feature selection.
- Stratified 5-fold cross-validation.
- Baseline model comparison.
- Underfitting and overfitting analysis.
- Class imbalance experiments.
- Hyperparameter optimization.
- Decision threshold optimization.
- Robustness testing.
- Final model evaluation.
- Misclassification and error analysis.

Preprocessing is included inside the cross-validation pipelines to reduce data leakage.

The experiments use a fixed random state of 42 where applicable.

## 6. Model Comparison

The following results represent the best reported cross-validation F1-scores after hyperparameter tuning.

| Model | Validation F1-score |
|---|---:|
| Logistic Regression | 0.7623 |
| SVM | 0.7539 |
| Random Forest | 0.7509 |
| Decision Tree | 0.7244 |
| KNN | 0.6764 |
| Naive Bayes | 0.6738 |

Logistic Regression was selected based on its validation performance and subsequent threshold and robustness analyses.

## 7. Final Model

- Selected model: Logistic Regression
- Regularization parameter C: 1
- Decision threshold: 0.35
- Prediction stage: After the first semester
- Input features: 30

### Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 85.88% |
| Precision | 76.95% |
| Recall | 79.93% |
| F1-score | 78.41% |
| ROC-AUC | 91.24% |
| Average Precision | 87.32% |
| True Negatives | 533 |
| False Positives | 68 |
| False Negatives | 57 |
| True Positives | 227 |

The assumed classification error cost is:

Total Cost = 2 × FN + FP

The resulting test classification cost is 182.

## 8. Application Features

The Streamlit application provides:

- An interactive dashboard.
- Student information entry.
- Dropout risk prediction.
- Input validation.
- Academic support recommendations.
- Model performance metrics.
- Evaluation and robustness visualizations.

Risk scores are uncalibrated model estimates rather than confirmed probabilities of future dropout.

## 9. Installation and Setup

### Prerequisites

- Python 3.9.6 (development environment)
- Git
- Internet connection for downloading dependencies and the dataset

### Step 1: Clone the Repository

```bash
git clone https://github.com/Alaa726/Student-Early-Warning-System.git
cd Student-Early-Warning-System
git checkout feature/evaluation-and-app
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
```

### Step 4: Prepare the Dataset

Download the original dataset from:

https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

Extract the downloaded dataset and place the original CSV file inside the project's data directory.

The required file path is:

```text
data/data.csv
```

The CSV must retain its original column names and semicolon delimiter.

### Step 5: Generate Model Results and Artifacts

From the project root, run:

```bash
python -m src.models.additional_models_tuning
python -m src.models.logistic_threshold_analysis
python -m src.models.logistic_robustness_testing
python -m src.models.final_evaluation
python -m src.models.error_analysis
```

The final evaluation script generates the trained model artifact and evaluation results.

The application requires:

```text
artifacts/final_model.joblib
results/final_test_metrics.json
```

### Step 6: Launch the Application

```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the application in a browser:

http://127.0.0.1:8501

## 10. Project Structure

```text
Student-Early-Warning-System/
├── artifacts/
├── data/
│   └── data.csv
├── results/
├── src/
│   ├── data/
│   └── models/
├── app.py
├── data_dictionary.md
├── decisions.md
├── requirements.txt
├── .gitignore
└── README.md
```

The dataset and trained model artifacts are excluded from Git tracking and must be obtained or generated locally.

## 11. Application Testing

Functional tests confirmed:

- Successful application launch.
- Dashboard display.
- Empty input validation.
- Elevated-risk prediction with a score of 0.984.
- Below-threshold prediction with a score of 0.031.
- Rejection of invalid academic inputs.

The prediction tests used hypothetical student profiles.

## 12. Limitations

- The dataset represents a specific educational institution and context.
- Enrolled students may drop out later, introducing label uncertainty.
- False negatives and false positives remain possible.
- The model's risk scores have not been calibrated.
- Fairness across demographic groups has not been established.
- External validation is required before institutional deployment.
- The classification error costs are experimental assumptions.
- The independence of the final test evaluation requires verification because earlier model scripts accessed the test partition.

## 13. Project Documentation

- `data_dictionary.md`: Dataset feature definitions.
- `decisions.md`: Experimental decisions, results, and application tests.
- `results/`: Generated experimental results and visualizations.
- `requirements.txt`: Pinned Python dependencies.

## 14. Intended Use

This project is an academic machine learning prototype. Predictions should support constructive student interventions and must not be used to penalize students or make automatic exclusion decisions.
## Individual Contributions

### Kinda Abu Jaish

- Implementation and evaluation of Decision Tree, Random Forest, and Naive Bayes.
- Hyperparameter optimization using GridSearchCV.
- Decision Tree overfitting and underfitting analysis.
- Class imbalance analysis using class weighting.
- Decision threshold optimization and classification error cost analysis.
- Robustness testing under missing values, noise, and distribution shifts.
- Final Logistic Regression model evaluation and error analysis.
- Correction of the evaluation protocol and documentation of test-set limitations.
- Streamlit application development and functional testing.
- Project documentation, dependency management, and GitHub integration.

### Alaa Zitawe

- Project initialization and repository organization.
- Dataset loading, exploration, and preprocessing.
- Binary target definition and dataset preparation.
- Implementation of KNN, Logistic Regression, and SVM.
- Implementation of KNN from scratch and verification against Scikit-learn.
- Raw versus scaled feature experiments.
- Feature selection experiments.
- KNN overfitting and underfitting analysis.
- Hyperparameter optimization of KNN, Logistic Regression, and SVM.
- Dataset documentation and data dictionary preparation.

## AI Assistance Disclosure

ChatGPT was used as a supporting tool for technical clarification, code development, debugging, and documentation improvements. The students actively participated in implementing the system, conducting experiments, evaluating results, and testing the application. The students take full responsibility for the submitted work and its reproducibility.