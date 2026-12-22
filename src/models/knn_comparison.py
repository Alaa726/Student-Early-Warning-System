
import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)

from src.models.knn_from_scratch import predict


def compare_knn():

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

    sklearn_scores = []
    scratch_scores = []
    total_differences = 0
    total_predictions = 0

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_primary_train, y_train), start=1
    ):

        X_train = X_primary_train.iloc[train_idx]
        X_val = X_primary_train.iloc[val_idx]

        y_fold_train = y_train.iloc[train_idx].to_numpy()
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

        knn = KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean"
        )

        knn.fit(X_train, y_fold_train)

        sklearn_predictions = knn.predict(X_val)

        scratch_predictions = np.asarray(
            predict(
                X_train,
                y_fold_train,
                X_val,
                k=5
            )
        ).ravel()

        sklearn_accuracy = accuracy_score(
            y_val, sklearn_predictions
        )

        scratch_accuracy = accuracy_score(
            y_val, scratch_predictions
        )

        differences = np.sum(
            scratch_predictions != sklearn_predictions
        )

        sklearn_scores.append(sklearn_accuracy)
        scratch_scores.append(scratch_accuracy)

        total_differences += differences
        total_predictions += len(y_val)

        print(f"\nFold {fold}")
        print(f"Scikit-learn Accuracy: {sklearn_accuracy:.4f}")
        print(f"Scratch Accuracy: {scratch_accuracy:.4f}")
        print(f"Different Predictions: {differences}")

    print("\n========= KNN CV COMPARISON =========")

    print(
        f"Scikit-learn Mean Accuracy: "
        f"{np.mean(sklearn_scores):.4f} "
        f"(+/- {np.std(sklearn_scores):.4f})"
    )

    print(
        f"Scratch Mean Accuracy: "
        f"{np.mean(scratch_scores):.4f} "
        f"(+/- {np.std(scratch_scores):.4f})"
    )

    print("Predictions Match:", total_differences == 0)

    print(
        "Number of Different Predictions:",
        total_differences
    )

    print(
        f"Prediction Agreement: "
        f"{1 - total_differences / total_predictions:.4%}"
    )


if __name__ == "__main__":
    compare_knn()
