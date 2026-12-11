from pathlib import Path
import pandas as pd

input_path = Path("data/spam.csv")
output_path = Path("data/cleaned_spam.csv")

df = pd.read_csv(input_path, encoding="latin-1")

# Sirf zaroori columns rakho aur naam clean karo
df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})

# Empty ya missing messages hatao (agar hon)
df = df.dropna(subset=["label", "message"])

# Duplicate rows remove karo
before_dups = len(df)
df = df.drop_duplicates(subset=["message"]).reset_index(drop=True)
after_dups = len(df)

# Labels ko numeric mein convert karo: ham -> 0, spam -> 1
df["target"] = df["label"].map({"ham": 0, "spam": 1})

# Agar kisi unknown label ki wajah se NaN ban gaya ho toh drop karo
df = df.dropna(subset=["target"])
df["target"] = df["target"].astype(int)

print(f"Rows before deduplication: {before_dups}")
print(f"Rows after deduplication:  {after_dups}")
print("\nClass distribution (label & target):")
print(df.groupby(["label", "target"]).size())

df.to_csv(output_path, index=False)
print(f"\nCleaned dataset saved to: {output_path}")