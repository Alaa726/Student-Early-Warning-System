# Data Dictionary

## 1. Dataset Overview

The dataset used in this project is the UCI Machine Learning Repository dataset: **Predict Students' Dropout and Academic Success**.

- Total records: 4,424
- Total columns: 37
- Input features: 36
- Original target: `Target`
- Original target classes: Graduate, Dropout, Enrolled
- Data format: CSV
- Delimiter: Semicolon (`;`)

The features are grouped according to their meaning and availability at the intended prediction time.

## 2. Feature Descriptions

### 2.1 Enrollment and Background Features

These features describe students' personal, academic, and socioeconomic background and are available at enrollment.

| # | Feature | Type | Description |
|---|---|---|---|
| 1 | Marital status | Categorical | Student's marital status. |
| 2 | Application mode | Categorical | Method or channel used to apply for admission. |
| 3 | Application order | Numerical (Ordinal) | Order in which the student selected the course. |
| 4 | Course | Categorical | Degree program selected by the student. |
| 5 | Daytime/evening attendance | Binary | Whether the student attends daytime or evening classes. |
| 6 | Previous qualification | Categorical | Student's previous academic qualification. |
| 7 | Previous qualification (grade) | Numerical | Grade obtained in the previous qualification. |
| 8 | Nacionality | Categorical | Student's nationality. |
| 9 | Mother's qualification | Categorical | Mother's highest academic qualification. |
| 10 | Father's qualification | Categorical | Father's highest academic qualification. |
| 11 | Mother's occupation | Categorical | Mother's occupation category. |
| 12 | Father's occupation | Categorical | Father's occupation category. |
| 13 | Admission grade | Numerical | Grade obtained by the student during admission. |
| 14 | Displaced | Binary | Indicates whether the student is displaced. |
| 15 | Educational special needs | Binary | Indicates whether the student has special educational needs. |
| 16 | Debtor | Binary | Indicates whether the student has outstanding debts. |
| 17 | Tuition fees up to date | Binary | Indicates whether tuition fees are up to date. |
| 18 | Gender | Binary | Student's gender as encoded in the dataset. |
| 19 | Scholarship holder | Binary | Indicates whether the student holds a scholarship. |
| 20 | Age at enrollment | Numerical | Student's age at the time of enrollment. |
| 21 | International | Binary | Indicates whether the student is an international student. |

### 2.2 First-Semester Features

These features describe academic performance during the first semester. They become available after the first semester and are included in the primary prediction scenario.

| # | Feature | Type | Description |
|---|---|---|---|
| 22 | Curricular units 1st sem (credited) | Numerical | Number of first-semester curricular units credited to the student. |
| 23 | Curricular units 1st sem (enrolled) | Numerical | Number of curricular units in which the student enrolled during the first semester. |
| 24 | Curricular units 1st sem (evaluations) | Numerical | Number of curricular units evaluated during the first semester. |
| 25 | Curricular units 1st sem (approved) | Numerical | Number of curricular units successfully completed during the first semester. |
| 26 | Curricular units 1st sem (grade) | Numerical | Average grade obtained in first-semester curricular units. |
| 27 | Curricular units 1st sem (without evaluations) | Numerical | Number of first-semester curricular units without evaluations. |

### 2.3 Second-Semester Features

These features describe academic performance during the second semester. They are excluded from the primary prediction model because they are unavailable at the intended prediction time.

| # | Feature | Type | Description |
|---|---|---|---|
| 28 | Curricular units 2nd sem (credited) | Numerical | Number of second-semester curricular units credited to the student. |
| 29 | Curricular units 2nd sem (enrolled) | Numerical | Number of curricular units in which the student enrolled during the second semester. |
| 30 | Curricular units 2nd sem (evaluations) | Numerical | Number of curricular units evaluated during the second semester. |
| 31 | Curricular units 2nd sem (approved) | Numerical | Number of curricular units successfully completed during the second semester. |
| 32 | Curricular units 2nd sem (grade) | Numerical | Average grade obtained in second-semester curricular units. |
| 33 | Curricular units 2nd sem (without evaluations) | Numerical | Number of second-semester curricular units without evaluations. |

### 2.4 Economic Indicators

These features represent economic conditions associated with the observation period.

| # | Feature | Type | Description |
|---|---|---|---|
| 34 | Unemployment rate | Numerical | National unemployment rate associated with the observation period. |
| 35 | Inflation rate | Numerical | National inflation rate associated with the observation period. |
| 36 | GDP | Numerical | Gross Domestic Product indicator associated with the observation period. |

## 3. Target Variable

The original dataset contains a three-class target variable named `Target`.

| Original Value | Description |
|---|---|
| Dropout | Student dropped out. |
| Enrolled | Student is still enrolled. |
| Graduate | Student successfully graduated. |

For this project, the original target is transformed into a binary classification target:

| Binary Value | Meaning |
|---|---|
| 1 | Dropout |
| 0 | Non-Dropout (Enrolled or Graduate) |

All 4,424 records are retained.

**Important limitation:** Students labeled as `Enrolled` may drop out later. Therefore, combining `Enrolled` and `Graduate` into the Non-Dropout class may introduce label uncertainty.

## 4. Data Types and Encoding

The data types shown in the original CSV do not always represent the actual statistical nature of a feature.

- **Numerical:** Represents measurable quantities or counts.
- **Categorical:** Represents groups or categories, even when encoded using integers.
- **Binary:** Represents two possible states, commonly encoded as 0 and 1.
- **Ordinal:** Represents values with a meaningful order.

Categorical variables encoded as integers should not automatically be treated as continuous numerical measurements.

## 5. Prediction-Time Availability

The project considers two prediction scenarios:

1. **Enrollment-only scenario:** Uses features available at the time of enrollment, including the background and economic indicators.
2. **Primary scenario:** Uses enrollment features together with first-semester academic performance.

Second-semester features are excluded from both scenarios because they are unavailable at the intended prediction time.

This separation helps prevent temporal data leakage and ensures that predictions rely only on information available at the specified stage.

## 6. Source

UCI Machine Learning Repository — Predict Students' Dropout and Academic Success.

https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success