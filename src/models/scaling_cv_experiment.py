
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)


def evaluate_scaling_cv(X_train, y_train, scale):

    numerical_features = (
        NUMERICAL_ENROLLMENT_FEATURES
        + NUMERICAL_FIRST_SEMESTER_FEATURES
    )

    # Preprocessing and KNN inside one pipeline
    model = Pipeline([
        (
            "preprocessor",
            create_preprocessor(
                numerical_features,
                scale=scale
            )
        ),
        (
            "knn",
            KNeighborsClassifier(
                n_neighbors=5,
                metric="euclidean"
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
        "f1": "f1"
    }

    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    return results


def run_scaling_cv_experiment():

    (
        X_enrollment_train,
        X_enrollment_test,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test
    ) = split_data()

    print("========== RAW VS SCALED: 5-FOLD CV ==========")

    # Scaled features
    scaled_results = evaluate_scaling_cv(
        X_primary_train,
        y_train,
        scale=True
    )

    # Raw features
    raw_results = evaluate_scaling_cv(
        X_primary_train,
        y_train,
        scale=False
    )

    metrics = ["accuracy", "precision", "recall", "f1"]

    for metric in metrics:

        scaled_mean = scaled_results[f"test_{metric}"].mean()
        scaled_std = scaled_results[f"test_{metric}"].std()

        raw_mean = raw_results[f"test_{metric}"].mean()
        raw_std = raw_results[f"test_{metric}"].std()

        print(f"\n{metric.upper()}")

        print(
            f"Scaled: {scaled_mean:.4f} "
            f"(+/- {scaled_std:.4f})"
        )

        print(
            f"Raw:    {raw_mean:.4f} "
            f"(+/- {raw_std:.4f})"
        )


if __name__ == "__main__":
    run_scaling_cv_experiment()
