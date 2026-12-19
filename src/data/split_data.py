
from sklearn.model_selection import train_test_split

from src.data.prepare_data import prepare_data


def split_data():
    X_enrollment, X_primary, y = prepare_data()

    # Split enrollment-time dataset
    X_enrollment_train, X_enrollment_test, y_train, y_test = train_test_split(
        X_enrollment,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Split primary dataset using the same target split
    X_primary_train = X_primary.loc[X_enrollment_train.index]
    X_primary_test = X_primary.loc[X_enrollment_test.index]

    return (
        X_enrollment_train,
        X_enrollment_test,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test
    )


if __name__ == "__main__":
    (
        X_enrollment_train,
        X_enrollment_test,
        X_primary_train,
        X_primary_test,
        y_train,
        y_test
    ) = split_data()

    print("Enrollment Training Shape:", X_enrollment_train.shape)
    print("Enrollment Testing Shape:", X_enrollment_test.shape)

    print("\nPrimary Training Shape:", X_primary_train.shape)
    print("Primary Testing Shape:", X_primary_test.shape)

    print("\nTraining Target Distribution:")
    print(y_train.value_counts())

    print("\nTesting Target Distribution:")
    print(y_test.value_counts())
