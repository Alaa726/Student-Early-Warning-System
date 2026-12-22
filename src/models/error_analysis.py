from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def run_error_analysis():

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "results"

    predictions = pd.read_csv(
        output_dir / "final_test_predictions.csv"
    )

    threshold = 0.35

    # Count classification outcomes
    counts = predictions["Error Type"].value_counts()

    tn = int(counts.get("TN", 0))
    fp = int(counts.get("FP", 0))
    fn = int(counts.get("FN", 0))
    tp = int(counts.get("TP", 0))

    total = len(predictions)

    # Calculate error rates
    false_negative_rate = fn / (fn + tp)
    false_positive_rate = fp / (fp + tn)
    overall_error_rate = (fp + fn) / total

    print("========== ERROR ANALYSIS ==========")

    print(f"Total Samples: {total}")
    print(f"Correct Predictions: {tn + tp}")
    print(f"Incorrect Predictions: {fp + fn}")

    print(f"\nTrue Negatives: {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives: {tp}")

    print(f"\nFalse Negative Rate: {false_negative_rate:.4f}")
    print(f"False Positive Rate: {false_positive_rate:.4f}")
    print(f"Overall Error Rate: {overall_error_rate:.4f}")

    # Extract incorrectly classified cases
    errors = predictions[
        predictions["Error Type"].isin(["FP", "FN"])
    ].copy()

    errors["Distance From Threshold"] = (
        errors["Dropout Score"] - threshold
    ).abs()

    errors["Near Threshold"] = (
        errors["Distance From Threshold"] <= 0.10
    )

    false_negatives = errors[
        errors["Error Type"] == "FN"
    ]

    false_positives = errors[
        errors["Error Type"] == "FP"
    ]

    # Summarize error characteristics
    summary = errors.groupby("Error Type").agg(
        Count=("Dropout Score", "size"),
        Mean_Score=("Dropout Score", "mean"),
        Minimum_Score=("Dropout Score", "min"),
        Maximum_Score=("Dropout Score", "max"),
        Near_Threshold_Count=("Near Threshold", "sum")
    )

    print("\n========== ERROR CHARACTERISTICS ==========")
    print(summary.round(4).to_string())

    print("\n========== FALSE NEGATIVE CASES ==========")
    print(false_negatives.sort_values(
        "Dropout Score"
    ).head(5).round(4).to_string(index=False))

    print("\n========== FALSE POSITIVE CASES ==========")
    print(false_positives.sort_values(
        "Dropout Score", ascending=False
    ).head(5).round(4).to_string(index=False))

    # Save results
    summary.to_csv(
        output_dir / "error_analysis_summary.csv"
    )

    errors.to_csv(
        output_dir / "misclassified_cases.csv",
        index=False
    )

    # Classification outcome chart
    plt.figure(figsize=(8, 5))

    plt.bar(
        ["TN", "FP", "FN", "TP"],
        [tn, fp, fn, tp],
        color=["seagreen", "orange", "crimson", "steelblue"]
    )

    plt.title("Final Model Classification Outcomes")
    plt.ylabel("Number of Students")
    plt.xlabel("Classification Outcome")

    for i, value in enumerate([tn, fp, fn, tp]):
        plt.text(
            i, value + 5, str(value),
            ha="center"
        )

    plt.tight_layout()

    plt.savefig(
        output_dir / "error_analysis_outcomes.png",
        dpi=300
    )

    plt.close()

    # Distribution of scores for incorrect predictions
    plt.figure(figsize=(10, 6))

    plt.hist(
        false_negatives["Dropout Score"],
        bins=20,
        alpha=0.7,
        label="False Negatives",
        color="crimson"
    )

    plt.hist(
        false_positives["Dropout Score"],
        bins=20,
        alpha=0.7,
        label="False Positives",
        color="orange"
    )

    plt.axvline(
        threshold,
        color="black",
        linestyle="--",
        label="Decision Threshold (0.35)"
    )

    plt.title("Dropout Scores of Misclassified Cases")
    plt.xlabel("Predicted Dropout Score")
    plt.ylabel("Number of Students")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "error_score_distribution.png",
        dpi=300
    )

    print("\n========== ERROR ANALYSIS COMPLETED ==========")

    plt.show()


if __name__ == "__main__":
    run_error_analysis()