from pathlib import Path
import re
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
    description="Scam and spam message detection API with ML probability and scam indicators",
    version="1.1.0",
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

# High-risk credential / financial / prize / urgency patterns (English + Roman Urdu)
SIGNAL_PATTERNS: list[tuple[str, str, float]] = [
    (
        "Credential / OTP / PIN request",
        r"\b(otp|pin|cvv|password|passcode|cnic|account\s*no|iban)\b",
        0.22,
    ),
    (
        "Prize / lottery / reward claim",
        r"\b(won|winner|prize|lottery|reward|jackpot|inaam|inamm|jeeta|jeety|mubarak)\b",
        0.20,
    ),
    (
        "Urgency / account suspension threat",
        r"\b(urgent|immediately|suspended|blocked|expire|last\s*chance|foran|jaldi|band\s*ho\s*jayega|khatam)\b",
        0.16,
    ),
    (
        "Verification / link / action push",
        r"\b(verify|verification|confirm|claim|click|link|update\s*details|tasdeeq|rabta)\b",
        0.14,
    ),
    (
        "Financial / wallet / bank context",
        r"\b(bank|jazzcash|easypaisa|nayapay|sadapay|cash|transfer|fee|tax|balance)\b",
        0.10,
    ),
]


@app.on_event("startup")
def load_artifacts() -> None:
    global vectorizer, classifier
    if not VECTORIZER_PATH.exists() or not MODEL_PATH.exists():
        raise RuntimeError(f"Model files not found in {MODELS_DIR}. Run compare_models.py first.")
    vectorizer = joblib.load(VECTORIZER_PATH)
    classifier = joblib.load(MODEL_PATH)


def detect_signals(text: str) -> tuple[list[str], float]:
    lowered = text.lower()
    matched: list[str] = []
    boost = 0.0

    for label, pattern, weight in SIGNAL_PATTERNS:
        if re.search(pattern, lowered):
            matched.append(label)
            boost += weight

    # URL / shortened link check
    if re.search(r"(https?://|www\.|bit\.ly|tinyurl\.com|t\.co/)", lowered):
        matched.append("Contains external/shortened link")
        boost += 0.12

    return matched, min(boost, 0.55)


class MessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000, description="Message text to analyze")


class PredictionResponse(BaseModel):
    is_scam: bool
    ml_probability: float
    scam_probability: float
    risk_level: str
    label: str
    reasons: list[str]


@app.get("/")
def health_check() -> dict:
    return {"status": "ok", "service": "ScamShield-AI Backend", "version": "1.1.0"}


@app.post("/predict", response_model=PredictionResponse)
def predict_message(payload: MessageRequest) -> PredictionResponse:
    if vectorizer is None or classifier is None:
        raise HTTPException(status_code=503, detail="ML model is not loaded.")

    text = payload.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    features = vectorizer.transform([text])
    ml_prob = float(classifier.predict_proba(features)[0][1])
    reasons, boost = detect_signals(text)

    # Combine ML probability with signal boost when at least 2 distinct scam signals appear
    if len(reasons) >= 2:
        final_prob = min(0.99, max(ml_prob, ml_prob * 0.65 + boost))
    else:
        final_prob = min(0.99, max(ml_prob, ml_prob + boost * 0.25))

    if final_prob >= 0.70:
        risk_level = "HIGH"
    elif final_prob >= 0.40:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    is_scam = final_prob >= 0.50
    return PredictionResponse(
        is_scam=is_scam,
        ml_probability=round(ml_prob, 4),
        scam_probability=round(final_prob, 4),
        risk_level=risk_level,
        label="scam" if is_scam else "genuine",
        reasons=reasons,
    )