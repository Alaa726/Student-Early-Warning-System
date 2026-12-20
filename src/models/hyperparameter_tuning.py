
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.data.split_data import split_data
from src.data.preprocess_data import (
    create_preprocessor,
    NUMERICAL_ENROLLMENT_FEATURES,
    NUMERICAL_FIRST_SEMESTER_FEATURES
)


def tune_model(name, pipeline, param_grid, X_train, y_train, cv):

    print(f"\n========== TUNING {name} ==========")

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    print(f"\nBest Parameters: {search.best_params_}")
    print(f"Best CV F1-score: {search.best_score_:.4f}")

    return search.best_estimator_


def main():

    (
        X_enrollment_train,
        X_enrollment_test,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test
    ) = split_data()

    numerical_features = (
        NUMERICAL_ENROLLMENT_FEATURES
        + NUMERICAL_FIRST_SEMESTER_FEATURES
    )

    preprocessor = create_preprocessor(numerical_features)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # 1. Logistic Regression
    logistic_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(
            alpha=1.0,
            max_iter=3000,
            random_state=42
        ))
    ])

    logistic_grid = {
        "model__alpha": [0.01, 0.1, 1, 10, 100]
    }

    best_logistic = tune_model(
        "LOGISTIC REGRESSION",
        logistic_pipeline,
        logistic_grid,
        X_primary_train,
        y_train,
        cv
    )

    # 2. KNN
    knn_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("feature_selection", SelectKBest(
            score_func=f_classif,
            k=50
        )),
        ("model", KNeighborsClassifier())
    ])

    knn_grid = {
        "model__n_neighbors": [3, 5, 7, 11, 15],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2]
    }

    best_knn = tune_model(
        "KNN",
        knn_pipeline,
        knn_grid,
        X_primary_train,
        y_train,
        cv
    )

    # 3. SVM
    svm_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", SVC())
    ])

    svm_grid = [
        {
            "model__kernel": ["linear"],
            "model__C": [0.1, 1, 10]
        },
        {
            "model__kernel": ["rbf"],
            "model__C": [0.1, 1, 10],
            "model__gamma": ["scale", "auto"]
        }
    ]

    best_svm = tune_model(
        "SVM",
        svm_pipeline,
        svm_grid,
        X_primary_train,
        y_train,
        cv
    )

    print("\n========== TUNING COMPLETED ==========")


if __name__ == "__main__":
    main()
