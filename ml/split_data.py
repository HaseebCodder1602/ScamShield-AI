from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

data_path = Path("data/cleaned_spam.csv")
df = pd.read_csv(data_path)

# X = message text, y = numeric target (0 or 1)
X = df["message"]
y = df["target"]

# 80% train, 20% test — stratify=y se dono sets mein ham/spam ratio barabar rahega
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

train_df = pd.DataFrame({"message": X_train, "target": y_train})
test_df = pd.DataFrame({"message": X_test, "target": y_test})

train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print("Train shape:", train_df.shape)
print("Test shape: ", test_df.shape)
print("\nTrain target distribution:")
print(train_df["target"].value_counts())
print("\nTest target distribution:")
print(test_df["target"].value_counts())