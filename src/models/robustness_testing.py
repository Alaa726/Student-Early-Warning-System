from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)


def run_robustness_testing():

    (
        _,
        _,
        X_primary_train,
        _,
        y_train,
        _
    ) = split_data()

    X = X_primary_train.reset_index(drop=True)
    y = y_train.reset_index(drop=True)

    numerical_features = (
        NUMERICAL_ENROLLMENT_FEATURES
        + NUMERICAL_FIRST_SEMESTER_FEATURES
    )

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)

    with open(
        output_dir / "additional_models_best_params.json"
    ) as file:
        best_params = json.load(file)["Random Forest"]

    with open(
        output_dir / "threshold_selection.json"
    ) as file:
        threshold = json.load(file)["minimum_cost_threshold"]

    model = Pipeline([
        ("preprocessor", create_preprocessor(
            numerical_features,
            scale=False
        )),
        ("classifier", RandomForestClassifier(
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.set_params(**best_params)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        print(f"Running Fold {fold}/5", flush=True)

        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()

        y_fold_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        fitted_model = clone(model)
        fitted_model.fit(X_train, y_fold_train)

        rng = np.random.default_rng(42 + fold)

        # Scenario 1: Clean data
        clean_data = X_val.copy()

        # Scenario 2: Missing values
        missing_data = X_val.copy()

        missing_mask = rng.random(
            missing_data.shape
        ) < 0.10

        missing_data = missing_data.mask(missing_mask)

        # Scenario 3: Numerical noise
        noisy_data = X_val.copy()

        # Scenario 4: Distribution shift
        shifted_data = X_val.copy()

        for column in numerical_features:

            if column not in X_val.columns:
                continue

            std = X_train[column].std()

            if pd.isna(std) or std == 0:
                continue

            noisy_data[column] = (
                noisy_data[column].astype(float)
                + rng.normal(
                    0,
                    0.10 * std,
                    size=len(noisy_data)
                )
            )

            shifted_data[column] = (
                shifted_data[column].astype(float)
                + 0.50 * std
            )

        scenarios = {
            "Clean Data": clean_data,
            "Missing Values (10%)": missing_data,
            "Numerical Noise": noisy_data,
            "Distribution Shift": shifted_data
        }

        for scenario, scenario_data in scenarios.items():

            probabilities = fitted_model.predict_proba(
                scenario_data
            )[:, 1]

            predictions = (
                probabilities >= threshold
            ).astype(int)

            results.append({
                "Fold": fold,
                "Scenario": scenario,
                "Accuracy": accuracy_score(
                    y_val, predictions
                ),
                "Precision": precision_score(
                    y_val, predictions,
                    zero_division=0
                ),
                "Recall": recall_score(
                    y_val, predictions,
                    zero_division=0
                ),
                "F1": f1_score(
                    y_val, predictions,
                    zero_division=0
                ),
                "ROC-AUC": roc_auc_score(
                    y_val, probabilities
                ),
                "Average Precision": average_precision_score(
                    y_val, probabilities
                )
            })

    results_df = pd.DataFrame(results)

    summary = results_df.groupby(
        "Scenario", sort=False
    ).mean(numeric_only=True).drop(columns="Fold")

    clean_f1 = summary.loc["Clean Data", "F1"]

    summary["F1 Drop"] = clean_f1 - summary["F1"]

    print("\n========== ROBUSTNESS RESULTS ==========")

    print(summary.round(4).to_string())

    results_df.to_csv(
        output_dir / "robustness_fold_results.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "robustness_results.csv"
    )

    summary[["Precision", "Recall", "F1"]].plot(
        kind="bar",
        figsize=(11, 6)
    )

    plt.title("Random Forest Robustness Testing")
    plt.ylabel("Score")
    plt.xlabel("Data Scenario")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "robustness_analysis.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    run_robustness_testing()