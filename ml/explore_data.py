from pathlib import Path
import pandas as pd

data_path = Path("data/spam.csv")

if not data_path.exists():
    print("Error: data/spam.csv nahi mili. Pehle file data folder mein rakho.")
else:
    # SMS Spam Collection aksar latin-1 encoding mein hoti hai
    df = pd.read_csv(data_path, encoding="latin-1")

    print("Shape (rows, columns):", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())