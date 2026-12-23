from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts_v2"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

# Existing cleaned dataset path apne repo ke mutabiq adjust kar lena
base_df = pd.read_csv(DATA_DIR / "cleaned_sms_spam.csv")[["label", "text"]]
ru_df = pd.read_csv(DATA_DIR / "roman_urdu_scams.csv")[["label", "text"]]

df = pd.concat([base_df, ru_df], ignore_index=True)
df = df.dropna(subset=["label", "text"]).drop_duplicates(subset=["text"]).reset_index(drop=True)

y = df["label"].map({"ham": 0, "spam": 1})

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=8000,
    sublinear_tf=True,
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB(alpha=0.3)
model.fit(X_train_vec, y_train)

preds = model.predict(X_test_vec)
print("Spam F1:", round(f1_score(y_test, preds), 4))
print(classification_report(y_test, preds, target_names=["ham", "spam"]))

joblib.dump(vectorizer, ARTIFACT_DIR / "tfidf_vectorizer.joblib")
joblib.dump(model, ARTIFACT_DIR / "multinomial_nb.joblib")