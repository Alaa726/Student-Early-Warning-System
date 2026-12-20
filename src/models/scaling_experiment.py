
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.data.preprocess_data import preprocess_data


def evaluate_knn_scaling(scale):

    (
        X_enrollment_train,
        X_enrollment_test,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test,
        enrollment_preprocessor,
        primary_preprocessor
    ) = preprocess_data(scale=scale)

    knn = KNeighborsClassifier(
        n_neighbors=5,
        metric="euclidean"
    )

    knn.fit(X_primary_train, y_train)

    predictions = knn.predict(X_primary_test)

    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0)
    }


def run_scaling_experiment():

    scaled_results = evaluate_knn_scaling(scale=True)
    raw_results = evaluate_knn_scaling(scale=False)

    print("========== RAW VS SCALED FEATURES ==========")

    print("\nScaled Features (StandardScaler):")
    for metric, value in scaled_results.items():
        print(f"{metric}: {value:.4f}")

    print("\nRaw Features (Without StandardScaler):")
    for metric, value in raw_results.items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    run_scaling_experiment()
