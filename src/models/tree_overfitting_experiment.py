from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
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

    depths = [1, 2, 3, 4, 5, 7, 10, 15, 20, None]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    for depth in depths:

        model = Pipeline([
            ("preprocessor", create_preprocessor(
                numerical_features,
                scale=False
            )),
            ("classifier", DecisionTreeClassifier(
                criterion="gini",
                max_depth=depth,
                random_state=42
            ))
        ])

        scores = cross_validate(
            model,
            X_primary_train,
            y_train,
            cv=cv,
            scoring="f1",
            return_train_score=True
        )

        train_f1 = scores["train_score"].mean()
        validation_f1 = scores["test_score"].mean()

        results.append({
            "Max Depth": str(depth),
            "Training F1": train_f1,
            "Validation F1": validation_f1,
            "Validation Std": scores["test_score"].std(),
            "Performance Gap": train_f1 - validation_f1
        })

    results_df = pd.DataFrame(results)

    print("========== DECISION TREE DEPTH EXPERIMENT ==========")
    print(results_df.round(4).to_string(index=False))

    best_index = results_df["Validation F1"].idxmax()
    best_result = results_df.loc[best_index]

    print("\nBest Maximum Depth:",
          best_result["Max Depth"])

    print("Best Validation F1:",
          round(best_result["Validation F1"], 4))

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)

    results_df.to_csv(
        output_dir / "tree_depth_results.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["Max Depth"],
        results_df["Training F1"],
        marker="o",
        label="Training F1"
    )

    plt.plot(
        results_df["Max Depth"],
        results_df["Validation F1"],
        marker="s",
        label="Validation F1"
    )

    plt.xlabel("Maximum Tree Depth")
    plt.ylabel("F1-score")
    plt.title("Decision Tree: Underfitting and Overfitting")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "tree_depth_experiment.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    run_experiment()