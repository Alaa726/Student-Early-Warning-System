import numpy as np

from src.data.preprocess_data import preprocess_data
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
def euclidean_distance(x1, x2):
    distance = np.sqrt(np.sum((x1 - x2) ** 2))
    return distance

def get_neighbors(X_train, new_student, k):
    distances = []

    for i in range(len(X_train)):
        distance = euclidean_distance(X_train[i], new_student)
        distances.append((distance, i))

    distances.sort(key=lambda x: x[0])

    neighbors_indices = [index for distance, index in distances[:k]]

    return neighbors_indices

def predict_class(neighbors_indices, y_train):
    neighbor_labels = y_train[neighbors_indices]

    prediction = np.bincount(neighbor_labels).argmax()

    return prediction

def predict(X_train, y_train, X_test, k):
    predictions = []

    for new_student in X_test:
        neighbors = get_neighbors(X_train, new_student, k)

        prediction = predict_class(neighbors, y_train)

        predictions.append(prediction)

    return np.array(predictions)

if __name__ == "__main__":

    (
        X_train,
        X_test,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test,
        enrollment_preprocessor,
        primary_preprocessor
    ) = preprocess_data()

    predictions = predict(
        X_primary_train,
        y_train.to_numpy(),
        X_primary_test,
        k=5
    )

    print("Predictions Shape:", predictions.shape)
    print("Actual Labels Shape:", y_test.shape)
    print("\n========== KNN FROM SCRATCH RESULTS ==========")

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions, zero_division=0))
    print("Recall:", recall_score(y_test, predictions, zero_division=0))
    print("F1-score:", f1_score(y_test, predictions, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))