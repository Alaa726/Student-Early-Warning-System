
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.split_data import split_data


# Categorical features (17 features)
CATEGORICAL_FEATURES = [
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Gender",
    "Debtor",
    "Tuition fees up to date",
    "Scholarship holder",
    "International"
]


# Numerical enrollment-time features (7 features)
NUMERICAL_ENROLLMENT_FEATURES = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Unemployment rate",
    "Inflation rate",
    "GDP"
]


# First-semester numerical features (6 features)
NUMERICAL_FIRST_SEMESTER_FEATURES = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)"
]


def create_preprocessor(numerical_features, scale=True):

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    # Apply StandardScaler only when scale=True
    if scale:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor


def preprocess_data(scale=True):

    (
        X_enrollment_train,
        X_enrollment_test,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test
    ) = split_data()

    # Create separate preprocessors for the two datasets
    enrollment_preprocessor = create_preprocessor(
        NUMERICAL_ENROLLMENT_FEATURES,
        scale=scale
    )

    primary_numerical_features = (
        NUMERICAL_ENROLLMENT_FEATURES
        + NUMERICAL_FIRST_SEMESTER_FEATURES
    )

    primary_preprocessor = create_preprocessor(
        primary_numerical_features,
        scale=scale
    )

    # Fit on training data only, then transform testing data
    X_enrollment_train_processed = (
        enrollment_preprocessor.fit_transform(X_enrollment_train)
    )

    X_enrollment_test_processed = (
        enrollment_preprocessor.transform(X_enrollment_test)
    )

    X_primary_train_processed = (
        primary_preprocessor.fit_transform(X_primary_train)
    )

    X_primary_test_processed = (
        primary_preprocessor.transform(X_primary_test)
    )

    return (
        X_enrollment_train_processed,
        X_enrollment_test_processed,
        X_primary_train_processed,
        X_primary_test_processed,
        y_train,
        y_test,
        enrollment_preprocessor,
        primary_preprocessor
    )


if __name__ == "__main__":

    (
        X_enrollment_train,
        X_enrollment_test,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test,
        enrollment_preprocessor,
        primary_preprocessor
    ) = preprocess_data()

    print("Enrollment Model:")
    print("Training Shape:", X_enrollment_train.shape)
    print("Testing Shape:", X_enrollment_test.shape)

    print("\nPrimary Model:")
    print("Training Shape:", X_primary_train.shape)
    print("Testing Shape:", X_primary_test.shape)

    print("\nTarget Shapes:")
    print("Training:", y_train.shape)
    print("Testing:", y_test.shape)
