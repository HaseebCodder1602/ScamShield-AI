from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "ml" / "models"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODELS_DIR / "scam_classifier.joblib"

app = FastAPI(
    title="ScamShield-AI API",
    description="Scam and spam message detection API powered by TF-IDF + Multinomial Naive Bayes",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vectorizer = None
classifier = None


@app.on_event("startup")
def load_artifacts() -> None:
    global vectorizer, classifier
    if not VECTORIZER_PATH.exists() or not MODEL_PATH.exists():
        raise RuntimeError(f"Model files not found in {MODELS_DIR}. Run compare_models.py first.")
    vectorizer = joblib.load(VECTORIZER_PATH)
    classifier = joblib.load(MODEL_PATH)


class MessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000, description="Message text to analyze")


class PredictionResponse(BaseModel):
    is_scam: bool
    scam_probability: float
    risk_level: str
    label: str


@app.get("/")
def health_check() -> dict:
    return {"status": "ok", "service": "ScamShield-AI Backend"}


@app.post("/predict", response_model=PredictionResponse)
def predict_message(payload: MessageRequest) -> PredictionResponse:
    if vectorizer is None or classifier is None:
        raise HTTPException(status_code=503, detail="ML model is not loaded.")

    text = payload.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    features = vectorizer.transform([text])
    prob = float(classifier.predict_proba(features)[0][1])

    if prob >= 0.70:
        risk_level = "HIGH"
    elif prob >= 0.40:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    is_scam = prob >= 0.50
    return PredictionResponse(
        is_scam=is_scam,
        scam_probability=round(prob, 4),
        risk_level=risk_level,
        label="scam" if is_scam else "genuine",
    )