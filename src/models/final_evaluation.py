from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)


def run_final_evaluation():

    (
        _,
        _,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test
    ) = split_data()

    project_root = Path(__file__).resolve().parents[2]

    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)

    model_dir = project_root / "artifacts"
    model_dir.mkdir(exist_ok=True)

    with open(
        output_dir / "logistic_threshold_selection.json"
    ) as file:
        config = json.load(file)

    threshold = config["minimum_cost_threshold"]

    numerical_features = (
        NUMERICAL_ENROLLMENT_FEATURES
        + NUMERICAL_FIRST_SEMESTER_FEATURES
    )

    model = Pipeline([
        ("preprocessor", create_preprocessor(
            numerical_features
        )),
        ("classifier", LogisticRegression(
            C=config["C"],
            max_iter=3000,
            random_state=42
        ))
    ])

    # Train on the complete training set
    model.fit(X_primary_train, y_train)

    # Evaluate on the test set
    probabilities = model.predict_proba(
        X_primary_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "Model": "Logistic Regression",
        "C": config["C"],
        "Threshold": threshold,
        "Training Samples": len(y_train),
        "Testing Samples": len(y_test),
        "Accuracy": accuracy_score(
            y_test, predictions
        ),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_test, probabilities
        ),
        "Average Precision": average_precision_score(
            y_test, probabilities
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Total Cost": int(
            config["false_negative_cost"] * fn
            + config["false_positive_cost"] * fp
        )
    }

    print("========== FINAL TEST EVALUATION ==========")

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print("\n========== CLASSIFICATION REPORT ==========")

    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Non-Dropout", "Dropout"],
        zero_division=0
    ))

    # Save evaluation metrics
    pd.DataFrame([metrics]).to_csv(
        output_dir / "final_test_metrics.csv",
        index=False
    )

    with open(
        output_dir / "final_test_metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    # Save predictions for error analysis
    prediction_results = pd.DataFrame({
        "Actual": np.asarray(y_test),
        "Predicted": predictions,
        "Dropout Score": probabilities
    })

    prediction_results["Error Type"] = np.select(
        [
            (prediction_results["Actual"] == 0)
            & (prediction_results["Predicted"] == 0),

            (prediction_results["Actual"] == 0)
            & (prediction_results["Predicted"] == 1),

            (prediction_results["Actual"] == 1)
            & (prediction_results["Predicted"] == 0)
        ],
        ["TN", "FP", "FN"],
        default="TP"
    )

    prediction_results.to_csv(
        output_dir / "final_test_predictions.csv",
        index=False
    )

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=[0, 1],
        display_labels=["Non-Dropout", "Dropout"],
        cmap="Blues"
    )

    plt.title("Final Model Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        output_dir / "final_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # ROC Curve
    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
        name="Logistic Regression"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    plt.title("Final Model ROC Curve")
    plt.tight_layout()

    plt.savefig(
        output_dir / "final_roc_curve.png",
        dpi=300
    )

    plt.close()

    # Precision-Recall Curve
    PrecisionRecallDisplay.from_predictions(
        y_test,
        probabilities,
        name="Logistic Regression"
    )

    plt.title("Final Model Precision-Recall Curve")
    plt.tight_layout()

    plt.savefig(
        output_dir / "final_precision_recall_curve.png",
        dpi=300
    )

    plt.close()

    # Save the complete trained pipeline
    model_bundle = {
        "model": model,
        "threshold": threshold,
        "feature_names": list(X_primary_train.columns),
        "model_name": "Logistic Regression",
        "positive_class": 1
    }

    joblib.dump(
        model_bundle,
        model_dir / "final_model.joblib"
    )

    print("\n========== EVALUATION COMPLETED ==========")
    print("Results saved successfully.")
    print("Final model saved successfully.")


if __name__ == "__main__":
    run_final_evaluation()