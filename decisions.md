# Project Decisions Log

## 1. Classification Problem
- Type: Binary Classification.
- Positive class: Dropout (1).
- Negative class: Enrolled + Graduate (0).
- All 4,424 records will be retained.
- Rationale: Retaining Enrolled students better reflects the intended student population.

## 2. Target Definition Limitation
- Enrolled students have not completed their academic outcomes.
- Some may eventually drop out.
- This may introduce label noise into the negative class.
- This limitation will be discussed in the final report.

## 3. Prediction Timing
- Primary model: After the first semester.
- Comparison model: At enrollment.
- Primary model features: Enrollment information + first-semester information.
- Enrollment model features: Enrollment information only.
- All second-semester features will be excluded.

## 4. Sensitivity Analysis
- Primary definition: Dropout vs. (Enrolled + Graduate).
- Alternative definition: Dropout vs. Graduate only.
- Model performance will be compared under both definitions.
- The alternative definition excludes Enrolled records.

## 5. Data Leakage Prevention
- Features must be available at the prediction time.
- Second-semester information will not be used.
- Enrollment-time socioeconomic and macroeconomic features are included based on the original dataset documentation.
- Features from later semesters are excluded to prevent data leakage.
- Target is never used as an input feature.

## 6. Evaluation
- Accuracy will not be used as the only evaluation metric.
- Precision, Recall, F1-score, ROC-AUC, and PR-AUC will be considered.
- The baseline will be calculated from the actual target distribution.
- Stratified splitting will be used to preserve class proportions.

## 7. Dataset
- Source: UCI Machine Learning Repository.
- Dataset: Predict Students' Dropout and Academic Success.
- Original records: 4,424.
- Original features: 36.
- Original target: 3 classes.
- Dataset license: CC BY 4.0.
- Missing values: None detected.
- Duplicate rows: None detected.

## 8. Feature Availability and Selection

### 8.1 Enrollment-Time Features

The following 18 features are considered available at enrollment:

- Marital status
- Application mode
- Application order
- Course
- Daytime/evening attendance
- Previous qualification
- Previous qualification (grade)
- Nacionality
- Mother's qualification
- Father's qualification
- Mother's occupation
- Father's occupation
- Admission grade
- Displaced
- Educational special needs
- Gender
- Age at enrollment
- International

### 8.2 Additional Enrollment-Time Features

The following 6 socioeconomic and macroeconomic features are considered available at enrollment according to the original dataset documentation:

- Debtor
- Tuition fees up to date
- Scholarship holder
- Unemployment rate
- Inflation rate
- GDP

These features are included in both models.

### 8.3 First-Semester Features

The following 6 features are used only in the primary model, which predicts after the end of the first semester:

- Curricular units 1st sem (credited)
- Curricular units 1st sem (enrolled)
- Curricular units 1st sem (evaluations)
- Curricular units 1st sem (approved)
- Curricular units 1st sem (grade)
- Curricular units 1st sem (without evaluations)

### 8.4 Second-Semester Features

All 6 second-semester features are excluded from both models because they are unavailable at the intended prediction times:

- Curricular units 2nd sem (credited)
- Curricular units 2nd sem (enrolled)
- Curricular units 2nd sem (evaluations)
- Curricular units 2nd sem (approved)
- Curricular units 2nd sem (grade)
- Curricular units 2nd sem (without evaluations)

### 8.5 Feature Selection Summary

- Enrollment model: 24 enrollment-time features.
- Primary model: 24 enrollment-time features + 6 first-semester features (30 features total).
- All 6 second-semester features are excluded from both models.
- Target is used only as the prediction label, never as an input feature.

## 9. Outlier Analysis
- Potential outliers were investigated using the Interquartile Range (IQR) method.
- Potential outliers were identified in numerical features.
- No records will be removed solely because they were flagged as potential outliers.
- Values will be retained unless they are confirmed to be invalid or erroneous.

## 10. KNN From Scratch Verification

- KNN was implemented from scratch using NumPy.
- Euclidean distance was used to calculate distances.
- The number of neighbors was set to k=5.
- The implementation was compared against Scikit-learn KNeighborsClassifier.
- Both implementations achieved an accuracy of 81.13%.
- All test predictions were identical.
- Number of different predictions: 0.

Conclusion:
The scratch implementation produced exactly the same predictions
as the Scikit-learn implementation on the fixed test set.


## 11. Raw vs. Scaled Features Experiment

- Model: K-Nearest Neighbors (KNN).
- k = 5.
- Distance metric: Euclidean.
- Validation: Stratified 5-Fold Cross-Validation.
- Random state: 42.
- Dataset: Primary dataset (30 features).

### Results

| Metric | Scaled | Raw |
|---|---:|---:|
| Accuracy | 0.8053 | 0.7816 |
| Precision | 0.8003 | 0.7305 |
| Recall | 0.5250 | 0.5075 |
| F1-score | 0.6338 | 0.5987 |

### Conclusion

StandardScaler achieved better mean performance across all
four evaluation metrics compared with using raw numerical features.

Scaling improved KNN performance because KNN relies on
distance calculations, which can be affected by differences
in numerical feature scales.

Therefore, StandardScaler will be retained for the scaled
KNN experiments and subsequent model evaluation.

## 12. All Features vs. Selected Features Experiment

- Model: K-Nearest Neighbors (KNN).
- k = 5.
- Distance metric: Euclidean.
- Feature selection method: SelectKBest with f_classif.
- Number of selected features: 50.
- Original number of features after preprocessing: 237.
- Validation: Stratified 5-Fold Cross-Validation.
- Random state: 42.
- Dataset: Primary dataset (30 original input features before One-Hot Encoding).

### Results

| Metric | All Features (237) | Selected Features (50) |
|---|---:|---:|
| Accuracy | 0.8053 | 0.8169 |
| Precision | 0.8003 | 0.8099 |
| Recall | 0.5250 | 0.5629 |
| F1-score | 0.6338 | 0.6634 |

### Conclusion

Using the 50 selected features improved the mean performance
across all four evaluation metrics compared with using all
237 features.

Feature selection was performed inside the cross-validation
pipeline to prevent data leakage.

Therefore, the selected-features approach will be retained
for further KNN experiments, while recognizing that other
feature counts may produce different results.

## 13. KNN Overfitting and Underfitting Analysis

- Model: K-Nearest Neighbors (KNN).
- Distance metric: Euclidean.
- Features: 50 selected features using SelectKBest (f_classif).
- Validation: Stratified 5-Fold Cross-Validation.
- Random state: 42.
- Evaluation metric: F1-score.
- Tested k values: 1, 3, 5, 7, 11, 15, 21, 31.

### Results

| K | Training F1 | Validation F1 | Gap |
|---:|---:|---:|---:|
| 1 | 1.0000 | 0.6292 | 0.3708 |
| 3 | 0.8032 | 0.6570 | 0.1462 |
| 5 | 0.7540 | 0.6634 | 0.0906 |
| 7 | 0.7217 | 0.6660 | 0.0557 |
| 11 | 0.6914 | 0.6518 | 0.0397 |
| 15 | 0.6740 | 0.6467 | 0.0272 |
| 21 | 0.6584 | 0.6399 | 0.0185 |
| 31 | 0.6370 | 0.6253 | 0.0117 |

### Analysis

- K=1 showed strong overfitting, with perfect training F1 but considerably lower validation F1.
- Increasing K reduced the gap between training and validation performance.
- K=7 achieved the highest mean validation F1-score (0.6660).
- Larger K values, particularly 21 and 31, showed signs of underfitting as both training and validation F1 decreased.

### Conclusion

K=7 achieved the best validation F1-score among the tested values and provided a better balance between training and validation performance.

However, the final KNN hyperparameter will be determined during the dedicated hyperparameter tuning stage.

## Hyperparameter Tuning

### Objective
Hyperparameter tuning was performed to identify the best configurations for Logistic Regression, KNN, and SVM.

### Experimental Setup
- Cross-validation: Stratified 5-Fold.
- Random state: 42.
- Scoring metric: F1-score.
- Search method: GridSearchCV.
- Tuning was performed using the training set only.
- Preprocessing was included inside each pipeline to prevent data leakage.

### Search Spaces

**1. Logistic Regression**
- Alpha: [0.01, 0.1, 1, 10, 100]

**2. KNN**
- Number of neighbors: [3, 5, 7, 11, 15]
- Weights: [uniform, distance]
- Distance parameter (p): [1, 2]
- Feature selection: SelectKBest with 50 features.

**3. SVM**
- Kernel: [linear, rbf]
- C: [0.1, 1, 10]
- Gamma for RBF: [scale, auto]

### Results

| Model | Best Parameters | Best CV F1-score |
|---|---|---:|
| Logistic Regression | alpha=1 | 0.7623 |
| KNN | n_neighbors=7, p=1, weights=distance | 0.6764 |
| SVM | C=1, kernel=linear | 0.7539 |

### Conclusion
Logistic Regression achieved the highest cross-validation F1-score (0.7623), followed by SVM (0.7539) and KNN (0.6764).

These results represent cross-validation performance on the training data. Final model selection and evaluation must be completed using the agreed evaluation procedure and the held-out test set.

## 14. Decision Tree Baseline Experiment

### Experimental Setup

- Model: DecisionTreeClassifier
- Criterion: Gini
- Maximum depth: None
- Random state: 42
- Dataset: Primary dataset (30 original features).
- Validation: Stratified 5-Fold Cross-Validation.
- Scaling: Not applied.
- Preprocessing: Included inside the pipeline.
- Held-out test set: Not used in this experiment.

### Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Accuracy | 0.7830 | 0.0132 |
| Precision | 0.6625 | 0.0189 |
| Recall | 0.6614 | 0.0382 |
| F1-score | 0.6615 | 0.0256 |
| ROC-AUC | 0.7510 | 0.0189 |
| Average Precision | 0.5473 | 0.0226 |

### Overfitting Analysis

- Mean Training F1-score: 1.0000
- Mean Validation F1-score: 0.6615
- Performance Gap: 0.3385

### Conclusion

The unrestricted Decision Tree achieved perfect training performance but substantially lower validation performance, indicating strong overfitting. Hyperparameter tuning will be performed to control model complexity and improve generalization. These results will serve as a reference for subsequent experiments.

writing{variant="document" id="63921"}
## 15. Random Forest Baseline Experiment

### Experimental Setup

- Model: RandomForestClassifier
- Number of trees: 100
- Criterion: Gini
- Maximum depth: None
- Random state: 42
- Dataset: Primary dataset (30 original features).
- Validation: Stratified 5-Fold Cross-Validation.
- Scaling: Not applied.
- Preprocessing: Included inside the pipeline.
- Held-out test set: Not used.

### Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Accuracy | 0.8469 | 0.0079 |
| Precision | 0.8329 | 0.0293 |
| Recall | 0.6561 | 0.0152 |
| F1-score | 0.7336 | 0.0116 |
| ROC-AUC | 0.8939 | 0.0080 |
| Average Precision | 0.8400 | 0.0099 |

### Overfitting Analysis

- Mean Training F1-score: 1.0000
- Mean Validation F1-score: 0.7336
- Performance Gap: 0.2664

### Conclusion

Random Forest outperformed the baseline Decision Tree in most evaluation metrics and reduced the training-validation performance gap. However, overfitting remains present, and recall decreased slightly. Further hyperparameter tuning and threshold analysis will be conducted to improve generalization and dropout detection.
## 16. Naive Bayes Baseline Experiment

### Experimental Setup

- Model: GaussianNB
- Variance smoothing: 1e-9
- Dataset: Primary dataset (30 original features).
- Validation: Stratified 5-Fold Cross-Validation.
- Random state (CV): 42
- Scaling: Applied.
- Preprocessing: Included inside the pipeline.
- Held-out test set: Not used.

### Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Accuracy | 0.3405 | 0.0038 |
| Precision | 0.3246 | 0.0018 |
| Recall | 0.9745 | 0.0101 |
| F1-score | 0.4870 | 0.0032 |
| ROC-AUC | 0.5081 | 0.0043 |
| Average Precision | 0.3249 | 0.0016 |

### Model Performance Analysis

- Mean Training F1-score: 0.4978
- Mean Validation F1-score: 0.4870
- Performance Gap: 0.0108

### Conclusion

Gaussian Naive Bayes achieved high recall but very low precision and accuracy, suggesting excessive positive predictions. Its ROC-AUC was close to random discrimination. The low training and validation F1-scores suggest possible underfitting or model mismatch. Violations of the Gaussian distribution and conditional independence assumptions may contribute to these results. Further investigation and variance smoothing optimization will be conducted. This unsuccessful baseline experiment is retained for comparison and reproducibility.

## 17. Decision Tree Underfitting and Overfitting Experiment

### Objective

Investigate the effect of maximum tree depth on model complexity, underfitting, overfitting, and generalization performance.

### Experimental Setup

- Model: DecisionTreeClassifier
- Criterion: Gini
- Maximum depth values: 1, 2, 3, 4, 5, 7, 10, 15, 20, and None.
- Random state: 42
- Dataset: Primary dataset.
- Validation: Stratified 5-Fold Cross-Validation.
- Evaluation metric: F1-score.
- Scaling: Not applied.
- Preprocessing: Included inside the pipeline.
- Held-out test set: Not used.

### Results

- Best maximum depth: 2
- Best validation F1-score: 0.7244
- Unrestricted tree training F1-score: 1.0000
- Unrestricted tree validation F1-score: 0.6615
- Unrestricted tree performance gap: 0.3385
- Validation F1 improvement: 6.29 percentage points.

### Generated Outputs

- results/tree_depth_results.csv
- results/tree_depth_experiment.png

### Conclusion

The experiment demonstrated that increasing tree depth improves training performance but may reduce validation performance. A depth of 1 showed relative underfitting, while deeper trees demonstrated clear overfitting. A maximum depth of 2 achieved the highest validation F1-score among the tested configurations. Restricting tree complexity improved generalization compared with the unrestricted baseline. Final performance will be assessed after model selection and hyperparameter tuning.

writing{variant="document" id="58319"}
## 18. Class Imbalance Experiment

### Objective

Investigate the effect of class weighting on dropout prediction performance, particularly recall, precision, and F1-score.

### Training Class Distribution

- Non-Dropout (Class 0): 67.87%
- Dropout (Class 1): 32.13%

### Experimental Setup

- Models: Decision Tree and Random Forest.
- Decision Tree maximum depth: 2.
- Random Forest number of trees: 100.
- Class weight configurations: None and balanced.
- Random state: 42.
- Dataset: Primary dataset.
- Validation: Stratified 5-Fold Cross-Validation.
- Scaling: Not applied.
- Preprocessing: Included inside the pipeline.
- Held-out test set: Not used.

### Results

| Model | Class Weight | Accuracy | Precision | Recall | F1-score | ROC-AUC | Average Precision |
|---|---|---:|---:|---:|---:|---:|---:|
| Decision Tree | None | 0.8214 | 0.7197 | 0.7300 | 0.7244 | 0.8125 | 0.6686 |
| Decision Tree | Balanced | 0.7909 | 0.6410 | 0.7995 | 0.7109 | 0.8201 | 0.6466 |
| Random Forest | None | 0.8469 | 0.8329 | 0.6561 | 0.7336 | 0.8939 | 0.8400 |
| Random Forest | Balanced | 0.8452 | 0.8352 | 0.6464 | 0.7284 | 0.8925 | 0.8369 |

### Conclusion

Class weighting improved Decision Tree recall by 6.95 percentage points but reduced precision and F1-score. For Random Forest, class weighting slightly reduced recall and F1-score.

The results demonstrate that class imbalance handling does not necessarily improve every model. Higher recall may be desirable in an early warning system because missed dropout cases can delay academic intervention. However, excessive false positives may increase the workload of academic advisors.

Both class weighting configurations will be considered during hyperparameter tuning. The final decision will consider validation performance, threshold analysis, and the relative costs of false negatives and false positives.

### Generated Output

- results/class_imbalance_results.csv

## 19. Hyperparameter Tuning of Additional Models

### Objective

Optimize Decision Tree, Random Forest, and Gaussian Naive Bayes to improve validation performance and reduce overfitting.

### Experimental Setup

- Optimization method: GridSearchCV.
- Validation: Stratified 5-Fold Cross-Validation.
- Selection metric: F1-score.
- Random state: 42.
- Dataset: Primary dataset.
- Preprocessing: Included inside the pipeline.
- Total parameter configurations: 102.
- Total cross-validation fits: 510.
- Held-out test set: Not used.

### Best Hyperparameters

#### Decision Tree

- max_depth: 2
- min_samples_split: 2
- min_samples_leaf: 1
- class_weight: None

#### Random Forest

- n_estimators: 200
- max_depth: 15
- min_samples_leaf: 5
- class_weight: balanced

#### Gaussian Naive Bayes

- var_smoothing: 0.1

### Optimized Model Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree | 0.8214 | 0.7197 | 0.7300 | 0.7244 | 0.8125 | 0.6686 |
| Random Forest | 0.8387 | 0.7462 | 0.7564 | 0.7509 | 0.8908 | 0.8398 |
| Naive Bayes | 0.8042 | 0.7273 | 0.6289 | 0.6738 | 0.8494 | 0.7594 |

### Before and After Optimization

| Model | Baseline F1 | Optimized F1 | Improvement |
|---|---:|---:|---:|
| Decision Tree | 0.6615 | 0.7244 | 0.0629 |
| Random Forest | 0.7336 | 0.7509 | 0.0173 |
| Naive Bayes | 0.4870 | 0.6738 | 0.1868 |

### Overfitting Analysis

| Model | Training F1 | Validation F1 | Performance Gap |
|---|---:|---:|---:|
| Decision Tree | 0.7256 | 0.7244 | 0.0013 |
| Random Forest | 0.8287 | 0.7509 | 0.0779 |
| Naive Bayes | 0.6817 | 0.6738 | 0.0079 |

### Conclusion

Hyperparameter tuning improved the validation F1-score of all three models compared with their original baselines. Decision Tree and Random Forest showed substantial reductions in their training-validation performance gaps.

Random Forest achieved the highest validation F1-score among the three optimized models. Naive Bayes achieved the largest improvement over its baseline after variance smoothing optimization.

The optimized Random Forest also improved dropout recall, which is particularly important for early academic intervention.

These results represent model-selection cross-validation performance rather than independent final test performance. Final model selection will consider all project classifiers, decision thresholds, and the relative costs of prediction errors.

### Generated Outputs

- results/decision_tree_grid_search.csv
- results/random_forest_grid_search.csv
- results/naive_bayes_grid_search.csv
- results/additional_models_tuning_results.csv
- results/additional_models_best_params.json

## 20. Decision Threshold Analysis

### Objective

Investigate the effect of different decision thresholds on dropout detection performance and the relative costs of classification errors.

### Experimental Setup

- Model: Optimized Random Forest.
- Validation: Stratified 5-Fold Cross-Validation.
- Prediction method: Out-of-fold probability estimates.
- Threshold range: 0.10 to 0.90.
- Threshold step: 0.05.
- False Negative Cost: 2.
- False Positive Cost: 1.
- Held-out test set: Not used.

The assumed error cost function is:

Total Cost = 2 × FN + FP

### Results at the Selected Threshold

| Metric | Value |
|---|---:|
| Threshold | 0.50 |
| Accuracy | 0.8387 |
| Precision | 0.7452 |
| Recall | 0.7564 |
| F1-score | 0.7508 |
| True Negatives | 2108 |
| False Positives | 294 |
| False Negatives | 277 |
| True Positives | 860 |
| Total Cost | 848 |

### Conclusion

Lower decision thresholds increased recall but reduced precision, while higher thresholds increased precision at the expense of recall.

Under the assumed error cost ratio of 2:1, the minimum-cost threshold was 0.50. Therefore, the default threshold was provisionally retained for the optimized Random Forest model.

The cost ratio represents an experimental assumption rather than a measured institutional cost. The selected threshold must be confirmed during final model selection.

These results are based on pooled out-of-fold predictions from the training dataset and do not represent independent test performance. The predicted probability estimates are not necessarily calibrated.

### Generated Outputs

- results/threshold_analysis_results.csv
- results/threshold_selection.json
- results/threshold_analysis.png

## 21. Robustness Testing

### Objective

Evaluate the robustness of the optimized Random Forest model under imperfect input conditions, including missing values, numerical noise, and distribution shifts.

### Experimental Setup

- Model: Optimized Random Forest.
- Decision threshold: 0.50.
- Validation: Stratified 5-Fold Cross-Validation.
- Random seed: 42 + fold number.
- Training data: Original unmodified data.
- Evaluation data: Modified copies of validation folds.
- Held-out test set: Not used.

### Evaluation Scenarios

- Clean Data: Original validation data used as a reference.
- Missing Values: Approximately 10% of input values randomly replaced with missing values.
- Numerical Noise: Gaussian noise with a standard deviation equal to 10% of the training feature standard deviation.
- Distribution Shift: Numerical features shifted by 0.5 times their training standard deviation.

### Results

| Scenario | Accuracy | Precision | Recall | F1-score | ROC-AUC | Average Precision | F1 Drop |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean Data | 0.8387 | 0.7462 | 0.7564 | 0.7509 | 0.8908 | 0.8398 | 0.0000 |
| Missing Values | 0.8341 | 0.7571 | 0.7142 | 0.7345 | 0.8827 | 0.8220 | 0.0163 |
| Numerical Noise | 0.8336 | 0.7368 | 0.7520 | 0.7439 | 0.8882 | 0.8359 | 0.0069 |
| Distribution Shift | 0.8327 | 0.7977 | 0.6429 | 0.7116 | 0.8729 | 0.8108 | 0.0392 |

### Conclusion

The optimized Random Forest demonstrated relatively stable performance under the simulated missing-value and numerical-noise scenarios.

Numerical noise produced the smallest reduction in F1-score, while distribution shift produced the largest reduction.

Distribution shift reduced recall from 0.7564 to 0.6429, indicating an increased risk of missing students who may require academic intervention.

These findings highlight the importance of monitoring changes in student populations and input data distributions before deploying the system in a real academic environment.

The perturbation levels are experimental assumptions rather than measured real-world conditions. Some numerical perturbations may generate unrealistic feature values. Therefore, these results demonstrate robustness only under the simulated scenarios and do not guarantee generalization to other institutions.

### Generated Outputs

- results/robustness_fold_results.csv
- results/robustness_results.csv
- results/robustness_analysis.png

## 22. Hyperparameter Tuning Reproducibility Check

The Logistic Regression hyperparameter was corrected from `alpha` to `C` to ensure compatibility with scikit-learn 1.6.1.

The hyperparameter tuning experiment was successfully reproduced using the same training dataset, cross-validation strategy, and random seed.

| Model | Best Parameters | Validation F1-score |
|---|---|---:|
| Logistic Regression | C=1 | 0.7623 |
| KNN | n_neighbors=7, p=1, weights=distance | 0.6764 |
| SVM | C=1, kernel=linear | 0.7539 |

The reproduced F1-scores matched the previously documented results.

writing{variant="document" id="58392"}
## 23. Logistic Regression Threshold Optimization

### Objective

Optimize the decision threshold of Logistic Regression to improve dropout detection and reduce the assumed classification error costs.

### Experimental Setup

- Model: Logistic Regression.
- Regularization parameter: C = 1.
- Validation: Stratified 5-Fold Cross-Validation.
- Random state: 42.
- Prediction method: Out-of-fold probability estimates.
- Threshold range: 0.10 to 0.90.
- Threshold step: 0.05.
- False Negative Cost: 2.
- False Positive Cost: 1.
- Held-out test set: Not used in this experiment.

### Results

| Metric | Default Threshold | Optimized Threshold |
|---|---:|---:|
| Threshold | 0.50 | 0.35 |
| Accuracy | 0.8587 | 0.8488 |
| Precision | 0.8301 | 0.7564 |
| Recall | 0.7045 | 0.7810 |
| F1-score | 0.7621 | 0.7685 |
| TN | 2238 | 2116 |
| FP | 164 | 286 |
| FN | 336 | 249 |
| TP | 801 | 888 |
| Total Cost | 836 | 784 |

### Conclusion

The threshold of 0.35 achieved both the highest F1-score and the minimum classification cost among the evaluated thresholds.

Compared with the default threshold, recall improved by approximately 7.65 percentage points, and false negatives decreased from 336 to 249.

The total assumed classification cost decreased by approximately 6.22%.

Although accuracy and precision decreased, the optimized threshold improved dropout detection, which aligns with the objective of the early warning system.

Therefore, Logistic Regression with C = 1 and a decision threshold of 0.35 was selected for subsequent robustness testing and final evaluation.

The error cost ratio is an experimental assumption. These results represent development-stage cross-validation performance rather than independent test performance. Probability estimates have not been verified through calibration analysis.

### Generated Outputs

- results/logistic_threshold_results.csv
- results/logistic_threshold_selection.json
- results/logistic_threshold_analysis.png

## 24. Logistic Regression Robustness Testing

### Objective

Evaluate the robustness of the selected Logistic Regression model under simulated data quality problems and distribution changes.

### Experimental Setup

- Model: Logistic Regression.
- Regularization parameter: C = 1.
- Decision threshold: 0.35.
- Validation: Stratified 5-Fold Cross-Validation.
- Random state: 42.
- Missing values: Randomly mask approximately 10% of validation data entries.
- Numerical noise: Gaussian noise with a standard deviation equal to 10% of the training feature standard deviation.
- Distribution shift: Increase numerical features by 0.5 training standard deviations.
- Data perturbations were applied only to validation data copies.
- Held-out test set: Not used in this experiment.

### Results

| Scenario | Precision | Recall | F1-score | F1 Drop |
|---|---:|---:|---:|---:|
| Clean Data | 0.7572 | 0.7810 | 0.7686 | 0.0000 |
| Missing Values (10%) | 0.7471 | 0.7362 | 0.7409 | 0.0277 |
| Numerical Noise | 0.7579 | 0.7696 | 0.7633 | 0.0053 |
| Distribution Shift | 0.7782 | 0.7529 | 0.7648 | 0.0038 |

### Conclusion

The selected Logistic Regression model demonstrated relatively stable performance across the simulated robustness scenarios.

Missing values caused the largest F1-score reduction of 2.77 percentage points. Numerical noise and distribution shift resulted in smaller reductions of 0.53 and 0.38 percentage points, respectively.

These findings support the selection of Logistic Regression for subsequent final evaluation and integration into the decision support application.

However, these experiments represent simulated conditions and do not guarantee equivalent performance under real-world distribution changes or at other educational institutions.

### Generated Outputs

- results/logistic_robustness_fold_results.csv
- results/logistic_robustness_results.csv
- results/logistic_robustness_analysis.png

## 25. Final Model Evaluation

### Selected Model

- Model: Logistic Regression.
- Regularization parameter: C = 1.
- Decision threshold: 0.35.
- Random state: 42.
- Input features: Enrollment and first-semester features.
- Training samples: 3539.
- Testing samples: 885.

### Model Selection

Logistic Regression was selected based on its cross-validation performance, threshold optimization results, and robustness under simulated data perturbations.

The model configuration was fixed before the final evaluation. The complete preprocessing and classification pipeline was fitted using the training dataset.

### Final Test Results

| Metric | Value |
|---|---:|
| Accuracy | 0.8588 |
| Precision | 0.7695 |
| Recall | 0.7993 |
| F1-score | 0.7841 |
| ROC-AUC | 0.9124 |
| Average Precision | 0.8732 |
| True Negatives | 533 |
| False Positives | 68 |
| False Negatives | 57 |
| True Positives | 227 |
| Total Error Cost | 182 |

### Conclusion

The selected model correctly identified 227 out of 284 actual dropout cases, achieving a recall of 79.93% and an F1-score of 78.41%.

The ROC-AUC of 91.24% indicates strong discrimination between dropout and non-dropout cases on the evaluated dataset.

The model missed 57 dropout cases and generated 68 false alerts. These errors highlight the importance of human oversight and further error analysis.

The system is intended to support academic advisors rather than replace professional judgment.

The results are specific to the evaluated dataset. Previous use of the test partition during earlier development stages must be verified before describing it as an untouched independent test set.

### Generated Outputs

- results/final_test_metrics.csv
- results/final_test_metrics.json
- results/final_test_predictions.csv
- results/final_confusion_matrix.png
- results/final_roc_curve.png
- results/final_precision_recall_curve.png
- artifacts/final_model.joblib

## 26. Error Analysis

### Objective

Analyze the classification errors of the final Logistic Regression model and identify its limitations.

### Results

| Metric | Value |
|---|---:|
| Total Test Samples | 885 |
| Correct Predictions | 760 |
| Incorrect Predictions | 125 |
| True Negatives | 533 |
| False Positives | 68 |
| False Negatives | 57 |
| True Positives | 227 |
| False Negative Rate | 20.07% |
| False Positive Rate | 11.31% |
| Overall Error Rate | 14.12% |

### Findings

The model missed 57 actual dropout cases and generated 68 false alerts.

The distribution of misclassified scores showed that some errors occurred near the decision threshold of 0.35, while others occurred considerably farther away.

This indicates that threshold adjustment alone cannot eliminate all classification errors.

### Limitations

- Some students at risk of dropout may remain undetected.
- False alerts may increase the workload of academic advisors.
- Predicted dropout scores have not been verified through calibration analysis.
- The model should support academic advisors rather than replace human judgment.
- Further feature-level analysis and external validation are required.

The final model configuration was not modified based on the test results.

### Generated Outputs

- results/error_analysis_summary.csv
- results/misclassified_cases.csv
- results/error_analysis_outcomes.png
- results/error_score_distribution.png

## Application Testing

### Objective

Verify that the Streamlit application correctly integrates the trained Logistic Regression model, validates user inputs, and provides appropriate academic support recommendations.

### Test Results

| Test Case | Expected Result | Actual Result | Status |
|---|---|---|---|
| Application Launch | Application opens successfully | Application launched | PASS |
| Dashboard | Display model information and metrics | Displayed correctly | PASS |
| Empty Inputs | Reject incomplete data | Validation warning displayed | PASS |
| Elevated Risk | Score above 0.35 | Risk score: 0.984 | PASS |
| Below-Threshold Risk | Score below 0.35 | Risk score: 0.031 | PASS |
| Invalid Academic Input | Reject approved units exceeding enrolled units | Error message displayed | PASS |
| Model Performance | Display evaluation metrics and charts | All metrics, classification outcomes, confusion matrix, ROC curve, precision-recall curve, robustness chart, and model limitations displayed successfully | PASS |
### Conclusion

The completed tests confirm that the application successfully integrates the trained model, validates the tested input conditions, and provides recommendations based on the selected decision threshold of 0.35.

The prediction tests used hypothetical student profiles. Risk scores are uncalibrated model estimates and require human review.
### Final Application Testing Verification

**Testing Date:** December 22, 2026

**Testing Method:** Manual functional testing using the Streamlit interface.

The Model Performance page was successfully tested. All six evaluation metrics and classification outcomes were consistent with the reported final model results. The confusion matrix, ROC curve, precision-recall curve, robustness testing chart, and model limitations were displayed successfully.

All seven documented functional test cases have passed.

**Final Functional Testing Status: PASS**

This verification confirms the tested application functionality and does not replace independent model validation.
## Evaluation Protocol Correction

During the final project review, six experimental scripts were identified as directly evaluating models on the held-out test partition:

- `baseline.py`
- `knn_comparison.py`
- `knn_from_scratch.py`
- `logistic_regression.py`
- `scaling_experiment.py`
- `svm.py`

These scripts were updated to use five-fold stratified cross-validation exclusively on the training partition, with a fixed random seed of 42.

Preprocessing is fitted independently within each training fold where applicable to prevent preprocessing leakage into validation folds.

The original model configurations and dataset split were preserved.

The corrected scripts were executed successfully. The custom KNN implementation achieved 100% prediction agreement with Scikit-learn across the five validation folds.

### Evaluation Limitation

The held-out test partition had been accessed during earlier experiments. Although the corrected evaluation protocol prevents further test-set use in these experimental scripts, it cannot retroactively eliminate previous exposure.

Therefore, the reported final test results should be interpreted with this limitation. Independent external validation is recommended before real-world deployment.
## Final Model Comparison

All six classifiers were compared using 5-fold stratified cross-validation and F1-score.

| Model | CV F1-score |
|---|---:|
| Logistic Regression | 0.7623 |
| SVM | 0.7539 |
| Random Forest | 0.7509 |
| Decision Tree | 0.7244 |
| KNN | 0.6764 |
| Naive Bayes | 0.6738 |
| Baseline | 0.0000 |

Logistic Regression achieved the highest mean validation F1-score and was selected as the final model.

The final decision threshold was 0.35.

## Evaluation Limitation

Earlier exploratory scripts accessed the holdout test set. These scripts were subsequently revised to use cross-validation on training data. However, the previous test-set exposure remains a limitation, and independent external validation is recommended.


## Final Quality Assurance and Automated Testing

**Date:** December 22, 2026

| Verification | Result | Status |
|---|---|---|
| Reproducibility Test | All reported final evaluation metrics reproduced | PASS |
| Data Split Verification | No overlapping training and testing indices | PASS |
| Feature Leakage Check | Target and second-semester features excluded | PASS |
| Dependency Verification | No broken requirements reported | PASS |
| Python Syntax Verification | Compilation completed successfully | PASS |
| Application Functional Testing | All documented functional test cases passed | PASS |
| KNN Automated Unit Testing | 10 out of 10 tests passed in 0.157 seconds | PASS |

The automated KNN tests cover distance calculation, nearest-neighbor selection, majority voting, multiple predictions, changes in K, tie-breaking, and equivalence with Scikit-learn on controlled samples.

These checks confirm reproducibility and correctness within the tested scope. The previously documented test-set independence limitation remains applicable.

### Edge Case Testing

**Testing Date:** December 22, 2026

| Test Case | Risk Score | Classification | Status |
|---|---:|---|---|
| Zero enrolled units | 0.337 | Below Threshold | PASS |
| Minimum grade (0), zero approved units | 0.817 | Elevated Risk | PASS |
| Maximum grade (20), all units approved | 0.031 | Below Threshold | PASS |
| Approved units exceeding enrolled units | N/A | Input rejected | PASS |

The application successfully handled all tested boundary conditions and rejected inconsistent academic inputs.

The zero-enrollment case produced a score close to the decision threshold, highlighting the importance of human review.

These synthetic test cases verify application functionality and decision consistency, not predictive accuracy or probability calibration.

**Final Quality Assurance Status: All documented checks passed within their tested scope.**
