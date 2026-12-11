from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

X_train, y_train = train_df["message"], train_df["target"]
X_test, y_test = test_df["message"], test_df["target"]

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000,
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

models = {
    "Logistic Regression (Balanced)": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.2),
    "Random Forest (Balanced)": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42
    ),
}

best_name = None
best_model = None
best_f1 = 0.0

for name, clf in models.items():
    clf.fit(X_train_vec, y_train)
    preds = clf.predict(X_test_vec)
    spam_f1 = f1_score(y_test, preds, pos_label=1)

    print(f"=== {name} (Spam F1: {spam_f1:.4f}) ===")
    print(classification_report(y_test, preds, target_names=["ham (0)", "spam (1)"]))

    if spam_f1 > best_f1:
        best_f1 = spam_f1
        best_name = name
        best_model = clf

print(f"\nBest Model: {best_name} with Spam F1 = {best_f1:.4f}")

# Best model ko save karo taake backend API isay use kare
models_dir = Path("models")
models_dir.mkdir(exist_ok=True)
joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.joblib")
joblib.dump(best_model, models_dir / "scam_classifier.joblib")
print("Updated ml/models/ with the best model!")