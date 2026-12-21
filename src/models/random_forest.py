from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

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

    preprocessor = create_preprocessor(
        numerical_features,
        scale=False
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            criterion="gini",
            random_state=42,
            n_jobs=-1
        ))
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
        model,
        X_primary_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True
    )

    print("========== RANDOM FOREST RESULTS ==========")
    print("Stratified 5-Fold Cross-Validation")

    for metric in scoring:
        mean = results[f"test_{metric}"].mean()
        std = results[f"test_{metric}"].std()

        print(f"{metric}: {mean:.4f} (+/- {std:.4f})")

    print("\nTraining F1:",
          round(results["train_f1"].mean(), 4))

    print("Validation F1:",
          round(results["test_f1"].mean(), 4))


if __name__ == "__main__":
    train_and_evaluate()