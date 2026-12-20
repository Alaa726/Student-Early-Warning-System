
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.data.preprocess_data import preprocess_data


def train_and_evaluate():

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

    model = LogisticRegression(
        max_iter=2000,
        random_state=42
    )

    model.fit(X_primary_train, y_train)

    predictions = model.predict(X_primary_test)

    print("========== LOGISTIC REGRESSION RESULTS ==========")
    print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_test, predictions, zero_division=0):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))


if __name__ == "__main__":
    train_and_evaluate()
