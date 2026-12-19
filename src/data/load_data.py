import pandas as pd
from pathlib import Path


def load_dataset():
    project_root = Path(__file__).resolve().parents[2]
    data_path = project_root / "data" / "data.csv"

    df = pd.read_csv(data_path, sep=";")
    df.columns = df.columns.str.strip()

    return df