
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    make_scorer,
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
        ("preprocessor", create_preprocessor(
            numerical_features,
            scale=True
        )),
        ("model", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale"
        ))
    ])

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score, zero_division=0
        ),
        "recall": make_scorer(
            recall_score, zero_division=0
        ),
        "f1": make_scorer(
            f1_score, zero_division=0
        ),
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

    predictions = cross_val_predict(
        pipeline,
        X_primary_train,
        y_train,
        cv=cv
    )

    print("========= SVM CV RESULTS =========")

    for metric in scoring:
        scores = results[f"test_{metric}"]

        print(
            f"{metric.upper()}: "
            f"{scores.mean():.4f} "
            f"(+/- {scores.std():.4f})"
        )

    print("\nAggregated Validation Confusion Matrix:")
    print(confusion_matrix(y_train, predictions))

    print("\nValidation Classification Report:")
    print(classification_report(
        y_train,
        predictions,
        target_names=["Non-Dropout", "Dropout"],
        zero_division=0
    ))

if __name__ == "__main__":
    train_and_evaluate()