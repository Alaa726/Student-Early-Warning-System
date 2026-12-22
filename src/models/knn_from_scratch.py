
import numpy as np

from sklearn.model_selection import StratifiedKFold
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

def euclidean_distance(x1, x2):
    distance = np.sqrt(np.sum((x1 - x2) ** 2))
    return distance

def get_neighbors(X_train, new_student, k):

    distances = []

    for i in range(len(X_train)):
        distance = euclidean_distance(
            X_train[i], new_student
        )
        distances.append((distance, i))

    distances.sort(key=lambda x: x[0])

    neighbors_indices = [
        index for distance, index in distances[:k]
    ]

    return neighbors_indices

def predict_class(neighbors_indices, y_train):

    neighbor_labels = y_train[neighbors_indices]

    prediction = np.bincount(
        neighbor_labels
    ).argmax()

    return prediction

def predict(X_train, y_train, X_test, k):

    predictions = []

    for new_student in X_test:

        neighbors = get_neighbors(
            X_train, new_student, k
        )

        prediction = predict_class(
            neighbors, y_train
        )

        predictions.append(prediction)

    return np.array(predictions)

def evaluate_scratch_knn():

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

    scores = {
        "Accuracy": [],
        "Precision": [],
        "Recall": [],
        "F1-score": []
    }

    total_cm = np.zeros((2, 2), dtype=int)

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_primary_train, y_train),
        start=1
    ):

        X_train = X_primary_train.iloc[train_idx]
        X_val = X_primary_train.iloc[val_idx]

        y_fold_train = y_train.iloc[
            train_idx
        ].to_numpy()

        y_val = y_train.iloc[val_idx].to_numpy()

        preprocessor = create_preprocessor(
            numerical_features,
            scale=True
        )

        X_train = preprocessor.fit_transform(X_train)
        X_val = preprocessor.transform(X_val)

        if hasattr(X_train, "toarray"):
            X_train = X_train.toarray()

        if hasattr(X_val, "toarray"):
            X_val = X_val.toarray()

        predictions = predict(
            X_train,
            y_fold_train,
            X_val,
            k=5
        )

        scores["Accuracy"].append(
            accuracy_score(y_val, predictions)
        )

        scores["Precision"].append(
            precision_score(
                y_val, predictions, zero_division=0
            )
        )

        scores["Recall"].append(
            recall_score(
                y_val, predictions, zero_division=0
            )
        )

        scores["F1-score"].append(
            f1_score(
                y_val, predictions, zero_division=0
            )
        )

        total_cm += confusion_matrix(
            y_val, predictions, labels=[0, 1]
        )

        print(f"Fold {fold} completed")

    print("\n========= KNN FROM SCRATCH CV RESULTS =========")

    for metric, values in scores.items():

        print(
            f"{metric}: {np.mean(values):.4f} "
            f"(+/- {np.std(values):.4f})"
        )

    print("\nAggregated Validation Confusion Matrix:")
    print(total_cm)

if __name__ == "__main__":
    evaluate_scratch_knn()