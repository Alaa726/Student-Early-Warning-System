
from src.data.load_data import load_dataset


# Enrollment-time features (24 features)
ENROLLMENT_FEATURES = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Gender",
    "Age at enrollment",
    "International",
    "Debtor",
    "Tuition fees up to date",
    "Scholarship holder",
    "Unemployment rate",
    "Inflation rate",
    "GDP"
]

# First-semester features (6 features)
FIRST_SEMESTER_FEATURES = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)"
]


def prepare_data():
    df = load_dataset()

    # Create binary target: Dropout = 1, others = 0
    y = (df["Target"] == "Dropout").astype(int)

    # Enrollment-only dataset
    X_enrollment = df[ENROLLMENT_FEATURES].copy()

    # Primary dataset: enrollment + first-semester features
    primary_features = ENROLLMENT_FEATURES + FIRST_SEMESTER_FEATURES
    X_primary = df[primary_features].copy()

    return X_enrollment, X_primary, y


if __name__ == "__main__":
    X_enrollment, X_primary, y = prepare_data()

    print("Enrollment Model Shape:", X_enrollment.shape)
    print("Primary Model Shape:", X_primary.shape)
    print("Target Shape:", y.shape)

    print("\nBinary Target Distribution:")
    print(y.value_counts().sort_index())

    print("\nTarget Percentages:")
    print((y.value_counts(normalize=True).sort_index() * 100).round(2))
