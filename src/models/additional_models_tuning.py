from pathlib import Path
import json
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)


def run_tuning():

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

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = {
        "Decision Tree": {
            "classifier": DecisionTreeClassifier(
                random_state=42
            ),
            "scale": False,
            "params": {
                "classifier__max_depth": [2, 3, 5, 7, 10],
                "classifier__min_samples_split": [2, 10],
                "classifier__min_samples_leaf": [1, 5, 10],
                "classifier__class_weight": [None, "balanced"]
            }
        },

        "Random Forest": {
            "classifier": RandomForestClassifier(
                random_state=42,
                n_jobs=1
            ),
            "scale": False,
            "params": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [5, 10, 15, None],
                "classifier__min_samples_leaf": [1, 5],
                "classifier__class_weight": [None, "balanced"]
            }
        },

        "Naive Bayes": {
            "classifier": GaussianNB(),
            "scale": True,
            "params": {
                "classifier__var_smoothing": [
                    1e-9, 1e-8, 1e-7, 1e-6,
                    1e-5, 1e-4, 1e-3, 1e-2,
                    1e-1, 1.0
                ]
            }
        }
    }

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision"
    }

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)

    results = []
    best_parameters = {}

    for model_name, config in models.items():

        print(f"\n========== TUNING {model_name} ==========",
              flush=True)

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor(
                numerical_features,
                scale=config["scale"]
            )),
            ("classifier", config["classifier"])
        ])

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=config["params"],
            scoring=scoring,
            refit="f1",
            cv=cv,
            n_jobs=2,
            return_train_score=True,
            verbose=1,
            error_score="raise"
        )

        search.fit(X_primary_train, y_train)

        best_index = search.best_index_
        cv_results = search.cv_results_

        result = {
            "Model": model_name
        }

        for metric in scoring:
            result[metric] = cv_results[
                f"mean_test_{metric}"
            ][best_index]

            result[f"{metric}_std"] = cv_results[
                f"std_test_{metric}"
            ][best_index]

        result["Training F1"] = cv_results[
            "mean_train_f1"
        ][best_index]

        result["Performance Gap"] = (
            result["Training F1"] - result["f1"]
        )

        results.append(result)

        best_parameters[model_name] = search.best_params_

        print("\nBest Parameters:")
        print(search.best_params_)

        print("\nBest Validation F1:",
              round(search.best_score_, 4))

        print("Training F1:",
              round(result["Training F1"], 4))

        print("Performance Gap:",
              round(result["Performance Gap"], 4))

        file_name = model_name.lower().replace(" ", "_")

        pd.DataFrame(cv_results).to_csv(
            output_dir / f"{file_name}_grid_search.csv",
            index=False
        )

    results_df = pd.DataFrame(results)

    print("\n========== FINAL TUNING RESULTS ==========")
    print(results_df.round(4).to_string(index=False))

    results_df.to_csv(
        output_dir / "additional_models_tuning_results.csv",
        index=False
    )

    with open(
        output_dir / "additional_models_best_params.json",
        "w"
    ) as file:
        json.dump(best_parameters, file, indent=4)


if __name__ == "__main__":
    run_tuning()