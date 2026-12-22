
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)

def evaluate_knn_scaling(scale):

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
            scale=scale
        )),
        ("knn", KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean"
        ))
    ])

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "Accuracy": "accuracy",
        "Precision": make_scorer(
            precision_score, zero_division=0
        ),
        "Recall": make_scorer(
            recall_score, zero_division=0
        ),
        "F1-score": make_scorer(
            f1_score, zero_division=0
        ),
        "ROC-AUC": "roc_auc"
    }

    results = cross_validate(
        pipeline,
        X_primary_train,
        y_train,
        cv=cv,
        scoring=scoring,
        error_score="raise"
    )

    return {
        metric: (
            results[f"test_{metric}"].mean(),
            results[f"test_{metric}"].std()
        )
        for metric in scoring
    }

def run_scaling_experiment():

    scaled_results = evaluate_knn_scaling(scale=True)
    raw_results = evaluate_knn_scaling(scale=False)

    print("========= RAW VS SCALED FEATURES (CV) =========")

    print("\nScaled Features (StandardScaler):")

    for metric, (mean, std) in scaled_results.items():
        print(f"{metric}: {mean:.4f} (+/- {std:.4f})")

    print("\nRaw Features (Without StandardScaler):")

    for metric, (mean, std) in raw_results.items():
        print(f"{metric}: {mean:.4f} (+/- {std:.4f})")

if __name__ == "__main__":
    run_scaling_experiment()
