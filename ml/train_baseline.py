from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

X_train, y_train = train_df["message"], train_df["target"]
X_test, y_test = test_df["message"], test_df["target"]

# 1. Text ko TF-IDF features mein badlo (unigrams + bigrams)
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000,
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 2. Logistic Regression model train karo (class_weight='balanced' imbalance handle karega)
model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
model.fit(X_train_vec, y_train)

# 3. Test set par evaluate karo
y_pred = model.predict(X_test_vec)

print("Confusion Matrix (rows = actual [0, 1], cols = predicted [0, 1]):")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["ham (0)", "spam (1)"]))

# 4. Vectorizer aur model ko ml/models/ mein save karo
models_dir = Path("models")
models_dir.mkdir(exist_ok=True)
joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.joblib")
joblib.dump(model, models_dir / "scam_classifier.joblib")
print("\nSaved vectorizer and model to ml/models/")

# 5. Kuch sample messages par live test karo
sample_messages = [
    "Hey, are we still meeting at 5 PM near campus?",
    "CONGRATULATIONS! You won PKR 500,000 prize. Send your PIN and OTP immediately to claim.",
]
sample_vec = vectorizer.transform(sample_messages)
sample_probs = model.predict_proba(sample_vec)[:, 1]

print("\nSample predictions (spam probability):")
for msg, prob in zip(sample_messages, sample_probs):
    verdict = "SPAM / SCAM" if prob >= 0.5 else "GENUINE"
    print(f"- [{verdict} | {prob:.2%}] {msg}")