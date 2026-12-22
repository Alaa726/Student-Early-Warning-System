from src.data.load_data import load_dataset


def inspect_dataset():
    df = load_dataset()

    print("Dataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    print("\nTarget Distribution:")
    print(df["Target"].value_counts())


if __name__ == "__main__":
    inspect_dataset()