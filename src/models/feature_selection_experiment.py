
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)


def evaluate_knn_feature_selection(X_train, y_train, select_features):
    numerical_features = (
        NUMERICAL_ENROLLMENT_FEATURES
        + NUMERICAL_FIRST_SEMESTER_FEATURES
    )

    preprocessor = create_preprocessor(
        numerical_features,
        scale=True
    )

    steps = [
        ("preprocessor", preprocessor)
    ]

    if select_features:
        steps.append(
            ("feature_selection", SelectKBest(
                score_func=f_classif,
                k=50
            ))
        )

    steps.append(
        ("knn", KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean"
        ))
    )

    pipeline = Pipeline(steps)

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
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    return {
        metric: (
            results[f"test_{metric}"].mean(),
            results[f"test_{metric}"].std()
        )
        for metric in scoring
    }


def run_feature_selection_experiment():
    (
        X_enrollment_train,
        X_enrollment_test,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test
    ) = split_data()

    all_features_results = evaluate_knn_feature_selection(
        X_primary_train,
        y_train,
        select_features=False
    )

    selected_features_results = evaluate_knn_feature_selection(
        X_primary_train,
        y_train,
        select_features=True
    )

    print("\n========== ALL FEATURES VS SELECTED FEATURES ==========")

    for metric in all_features_results:
        all_mean, all_std = all_features_results[metric]
        selected_mean, selected_std = selected_features_results[metric]

        print(f"\n{metric.upper()}")
        print(f"All Features:      {all_mean:.4f} (+/- {all_std:.4f})")
        print(f"Selected Features: {selected_mean:.4f} (+/- {selected_std:.4f})")


if __name__ == "__main__":
    run_feature_selection_experiment()
