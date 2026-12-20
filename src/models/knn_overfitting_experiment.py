
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import f1_score
from sklearn.base import clone

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)


K_VALUES = [1, 3, 5, 7, 11, 15, 21, 31]


def create_knn_pipeline(k):
    numerical_features = (
        NUMERICAL_ENROLLMENT_FEATURES
        + NUMERICAL_FIRST_SEMESTER_FEATURES
    )

    preprocessor = create_preprocessor(
        numerical_features,
        scale=True
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("feature_selection", SelectKBest(
            score_func=f_classif,
            k=50
        )),
        ("knn", KNeighborsClassifier(
            n_neighbors=k,
            metric="euclidean"
        ))
    ])


def evaluate_knn(k, X_train, y_train, cv):
    training_scores = []
    validation_scores = []

    pipeline = create_knn_pipeline(k)

    for train_indices, validation_indices in cv.split(X_train, y_train):
        X_fold_train = X_train.iloc[train_indices]
        X_fold_validation = X_train.iloc[validation_indices]

        y_fold_train = y_train.iloc[train_indices]
        y_fold_validation = y_train.iloc[validation_indices]

        fold_model = clone(pipeline)

        fold_model.fit(X_fold_train, y_fold_train)

        train_predictions = fold_model.predict(X_fold_train)
        validation_predictions = fold_model.predict(X_fold_validation)

        training_scores.append(
            f1_score(y_fold_train, train_predictions)
        )

        validation_scores.append(
            f1_score(y_fold_validation, validation_predictions)
        )

    return (
        sum(training_scores) / len(training_scores),
        sum(validation_scores) / len(validation_scores)
    )


def run_knn_overfitting_experiment():
    (
        X_enrollment_train,
        X_enrollment_test,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test
    ) = split_data()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    print("\n========== KNN OVERFITTING VS UNDERFITTING ==========")
    print("\nK\tTraining F1\tValidation F1\tGap")

    for k in K_VALUES:
        train_f1, validation_f1 = evaluate_knn(
            k,
            X_primary_train,
            y_train,
            cv
        )

        gap = train_f1 - validation_f1

        print(
            f"{k}\t{train_f1:.4f}\t\t"
            f"{validation_f1:.4f}\t\t{gap:.4f}"
        )


if __name__ == "__main__":
    run_knn_overfitting_experiment()
