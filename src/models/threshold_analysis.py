from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)


def run_threshold_analysis():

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

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)

    with open(
        output_dir / "additional_models_best_params.json"
    ) as file:
        best_params = json.load(file)["Random Forest"]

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

    probabilities = cross_val_predict(
        model,
        X_primary_train,
        y_train,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    thresholds = np.round(
        np.arange(0.10, 0.91, 0.05), 2
    )

    FN_COST = 2
    FP_COST = 1

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_train,
            predictions,
            labels=[0, 1]
        ).ravel()

        results.append({
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_train, predictions
            ),
            "Precision": precision_score(
                y_train, predictions,
                zero_division=0
            ),
            "Recall": recall_score(
                y_train, predictions,
                zero_division=0
            ),
            "F1": f1_score(
                y_train, predictions,
                zero_division=0
            ),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Total Cost": FN_COST * fn + FP_COST * fp
        })

    results_df = pd.DataFrame(results)

    print("========== THRESHOLD ANALYSIS ==========")
    print(results_df.round(4).to_string(index=False))

    default_result = results_df.loc[
        results_df["Threshold"] == 0.50
    ].iloc[0]

    best_f1_result = results_df.loc[
        results_df["F1"].idxmax()
    ]

    best_cost_result = results_df.sort_values(
        ["Total Cost", "F1"],
        ascending=[True, False]
    ).iloc[0]

    print("\n========== DEFAULT THRESHOLD ==========")
    print(default_result.round(4))

    print("\n========== BEST F1 THRESHOLD ==========")
    print(best_f1_result.round(4))

    print("\n========== MINIMUM COST THRESHOLD ==========")
    print(best_cost_result.round(4))

    results_df.to_csv(
        output_dir / "threshold_analysis_results.csv",
        index=False
    )

    summary = {
        "model": "Random Forest",
        "default_threshold": 0.5,
        "best_f1_threshold": float(
            best_f1_result["Threshold"]
        ),
        "minimum_cost_threshold": float(
            best_cost_result["Threshold"]
        ),
        "false_negative_cost": FN_COST,
        "false_positive_cost": FP_COST
    }

    with open(
        output_dir / "threshold_selection.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    plt.figure(figsize=(10, 6))

    for metric in ["Precision", "Recall", "F1"]:
        plt.plot(
            results_df["Threshold"],
            results_df[metric],
            marker="o",
            label=metric
        )

    plt.axvline(
        0.5,
        linestyle="--",
        color="gray",
        label="Default Threshold"
    )

    plt.axvline(
        best_cost_result["Threshold"],
        linestyle="--",
        color="red",
        label="Minimum Cost Threshold"
    )

    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.title("Random Forest Threshold Analysis")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "threshold_analysis.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    run_threshold_analysis()