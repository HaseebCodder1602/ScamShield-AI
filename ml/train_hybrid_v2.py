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

LABEL_MAP = {
    "ham": 0,
    "spam": 1,
    0: 0,
    1: 1,
    "0": 0,
    "1": 1,
}

TEXT_CANDIDATES = ("text", "message", "sms", "clean_text", "cleaned_text", "content", "v2")
LABEL_CANDIDATES = ("label", "category", "target", "class", "v1")


def load_dataset(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    cols_lower = {c.lower().strip(): c for c in raw.columns}

    label_col = next((cols_lower[c] for c in LABEL_CANDIDATES if c in cols_lower), None)
    text_col = next((cols_lower[c] for c in TEXT_CANDIDATES if c in cols_lower), None)

    if not label_col or not text_col:
        raise ValueError(f"Could not find label/text columns in {path}. Columns: {list(raw.columns)}")

    df = pd.DataFrame({
        "label": raw[label_col],
        "text": raw[text_col],
    })
    df["text"] = df["text"].astype(str).str.strip()
    df["label_num"] = df["label"].map(LABEL_MAP)
    df = df.dropna(subset=["label_num", "text"])
    df = df[df["text"] != ""]
    df["label_num"] = df["label_num"].astype(int)
    return df[["label_num", "text"]]


base_df = load_dataset(DATA_DIR / "cleaned_spam.csv")
ru_df = load_dataset(DATA_DIR / "roman_urdu_scams.csv")

df = pd.concat([base_df, ru_df], ignore_index=True)
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

X = df["text"]
y = df["label_num"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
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
print(f"Total rows used: {len(df)} (base: {len(base_df)}, roman_urdu: {len(ru_df)})")
print("Spam F1:", round(f1_score(y_test, preds), 4))
print(classification_report(y_test, preds, target_names=["ham", "spam"]))

joblib.dump(vectorizer, ARTIFACT_DIR / "tfidf_vectorizer.joblib")
joblib.dump(model, ARTIFACT_DIR / "multinomial_nb.joblib")
print(f"Saved artifacts to: {ARTIFACT_DIR}")