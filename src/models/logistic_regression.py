
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)

def train_and_evaluate():

    (
        _,
        _,
        X_primary_train,
        _,
        y_train,
        _
    ) = split_data()

    numerical_features = (
        NUMERICAL_ENROLLMENT_FEATURES
        + NUMERICAL_FIRST_SEMESTER_FEATURES
    )

    pipeline = Pipeline([
        (
            "preprocessor",
            create_preprocessor(
                numerical_features,
                scale=True
            )
        ),
        (
            "model",
            LogisticRegression(
                max_iter=2000,
                random_state=42
            )
        )
    ])

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision"
    }

    results = cross_validate(
        pipeline,
        X_primary_train,
        y_train,
        cv=cv,
        scoring=scoring,
        error_score="raise"
    )

    print(
        "========= LOGISTIC REGRESSION CV RESULTS ========="
    )

    for metric in scoring:

        values = results[f"test_{metric}"]

        print(
            f"{metric.upper()}: "
            f"{np.mean(values):.4f} "
            f"(+/- {np.std(values):.4f})"
        )

    predictions = cross_val_predict(
        pipeline,
        X_primary_train,
        y_train,
        cv=cv
    )

    print("\nAggregated Validation Confusion Matrix:")

    print(
        confusion_matrix(
            y_train,
            predictions,
            labels=[0, 1]
        )
    )

    print("\nValidation Classification Report:")

    print(
        classification_report(
            y_train,
            predictions,
            target_names=["Non-Dropout", "Dropout"],
            zero_division=0
        )
    )

if __name__ == "__main__":
    train_and_evaluate()