
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

from src.data.split_data import split_data

def evaluate_baseline():

    (
        _,
        _,
        X_primary_train,
        _,
        y_train,
        _
    ) = split_data()

    baseline = DummyClassifier(
        strategy="most_frequent"
    )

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
        "roc_auc": "roc_auc"
    }

    results = cross_validate(
        baseline,
        X_primary_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    print("========= BASELINE CV RESULTS =========")

    for metric in scoring:
        scores = results[f"test_{metric}"]

        print(
            f"{metric.upper()}: "
            f"{scores.mean():.4f} "
            f"(+/- {scores.std():.4f})"
        )

if __name__ == "__main__":
    evaluate_baseline()