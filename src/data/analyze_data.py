
from src.data.load_data import load_dataset


def analyze_dataset():
    df = load_dataset()

    print("\n========== TARGET DISTRIBUTION ==========")
    print(df["Target"].value_counts())
    print("\nTarget percentages:")
    print((df["Target"].value_counts(normalize=True) * 100).round(2))

    print("\n========== NUMERICAL SUMMARY ==========")
    print(df.describe().T)

    print("\n========== CATEGORICAL SUMMARY ==========")
    print(df.describe(include="str").T)

    print("\n========== UNIQUE VALUES ==========")
    for column in df.columns:
        print(f"{column}: {df[column].nunique()} unique values")

    print("\n========== OUTLIER ANALYSIS ==========")

    numerical_columns = [
        "Previous qualification (grade)",
        "Admission grade",
        "Age at enrollment",
        "Curricular units 1st sem (grade)"
    ]

    for column in numerical_columns:
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ]

        print(f"\n{column}")
        print(f"Lower Bound: {lower_bound:.2f}")
        print(f"Upper Bound: {upper_bound:.2f}")
        print(f"Potential Outliers: {len(outliers)}")


if __name__ == "__main__":
    analyze_dataset()
