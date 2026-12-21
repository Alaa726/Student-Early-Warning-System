from pathlib import Path

import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)


def run_experiment():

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

    print("========== TRAINING CLASS DISTRIBUTION ==========")
    print(y_train.value_counts())
    print("\nClass Percentages:")
    print((y_train.value_counts(normalize=True) * 100).round(2))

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

    results = []

    for class_weight in [None, "balanced"]:

        models = {
            "Decision Tree": DecisionTreeClassifier(
                criterion="gini",
                max_depth=2,
                class_weight=class_weight,
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                class_weight=class_weight,
                random_state=42,
                n_jobs=-1
            )
        }

        for model_name, classifier in models.items():

            model = Pipeline([
                ("preprocessor", create_preprocessor(
                    numerical_features,
                    scale=False
                )),
                ("classifier", classifier)
            ])

            scores = cross_validate(
                model,
                X_primary_train,
                y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True
            )

            result = {
                "Model": model_name,
                "Class Weight": str(class_weight)
            }

            for metric in scoring:
                result[metric] = scores[
                    f"test_{metric}"
                ].mean()

            result["Training F1"] = (
                scores["train_f1"].mean()
            )

            result["Performance Gap"] = (
                result["Training F1"] - result["f1"]
            )

            results.append(result)

    results_df = pd.DataFrame(results)

    print("\n========== CLASS IMBALANCE RESULTS ==========")
    print(results_df.round(4).to_string(index=False))

    project_root = Path(__file__).resolve().parents[2]

    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)

    results_df.to_csv(
        output_dir / "class_imbalance_results.csv",
        index=False
    )


if __name__ == "__main__":
    run_experiment()