import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from src.data.preprocess_data import preprocess_data
from src.models.knn_from_scratch import predict


def compare_knn():

    (
        X_enrollment_train,
        X_enrollment_test,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test,
        enrollment_preprocessor,
        primary_preprocessor
    ) = preprocess_data()

    # Convert labels to NumPy arrays
    y_train = y_train.to_numpy()
    y_test = y_test.to_numpy()

    # Train Scikit-learn KNN
    knn = KNeighborsClassifier(
        n_neighbors=5,
        metric="euclidean"
    )

    knn.fit(X_primary_train, y_train)

    # Scikit-learn predictions
    sklearn_predictions = knn.predict(X_primary_test)

    # KNN from scratch predictions
    scratch_predictions = predict(
        X_primary_train,
        y_train,
        X_primary_test,
        k=5
    )

    # Compare results
    print("========== KNN COMPARISON ==========")

    print("\nScikit-learn KNN Accuracy:",
          accuracy_score(y_test, sklearn_predictions))

    print("Scratch KNN Accuracy:",
          accuracy_score(y_test, scratch_predictions))

    print("\nPredictions Match:",
          np.array_equal(scratch_predictions, sklearn_predictions))

    print("Number of Different Predictions:",
          np.sum(scratch_predictions != sklearn_predictions))


if __name__ == "__main__":
    compare_knn()