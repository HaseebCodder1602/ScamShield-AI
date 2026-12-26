from pathlib import Path
import re
from typing import List, Literal
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_V2_DIR = BASE_DIR / "ml" / "artifacts_v2"
MODELS_V1_DIR = BASE_DIR / "ml" / "models"

VECTORIZER_PATH = (
    ARTIFACTS_V2_DIR / "tfidf_vectorizer.joblib"
    if (ARTIFACTS_V2_DIR / "tfidf_vectorizer.joblib").exists()
    else MODELS_V1_DIR / "tfidf_vectorizer.joblib"
)
MODEL_PATH = (
    ARTIFACTS_V2_DIR / "multinomial_nb.joblib"
    if (ARTIFACTS_V2_DIR / "multinomial_nb.joblib").exists()
    else MODELS_V1_DIR / "scam_classifier.joblib"
)

app = FastAPI(
    title="ScamShield-AI API",
    description="Scam and spam message detection API with ML probability and scam indicators",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "https://haseebcodder1602.github.io",
    ],
    allow_credentials=False,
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
        raise RuntimeError(
            f"Model files not found. Checked: {VECTORIZER_PATH} and {MODEL_PATH}"
        )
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

    if re.search(r"(https?://|www\.|bit\.ly|tinyurl\.com|t\.co/)", lowered):
        matched.append("Contains external/shortened link")
        boost += 0.12

    return matched, min(boost, 0.55)


def combine_probabilities(ml_prob: float, reasons_count: int, boost: float) -> float:
    if reasons_count >= 2:
        return min(0.99, max(ml_prob, ml_prob * 0.65 + boost))
    return min(0.99, max(ml_prob, ml_prob + boost * 0.25))


def get_risk_level(prob: float) -> Literal["LOW", "MEDIUM", "HIGH"]:
    if prob >= 0.70:
        return "HIGH"
    if prob >= 0.40:
        return "MEDIUM"
    return "LOW"


class MessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000, description="Message text to analyze")


class PredictionResponse(BaseModel):
    is_scam: bool
    ml_probability: float
    scam_probability: float
    risk_level: str
    label: str
    reasons: list[str]


class BatchPredictRequest(BaseModel):
    messages: List[str] = Field(..., min_length=1, max_length=200)


class BatchItemResult(BaseModel):
    index: int
    message: str
    is_scam: bool
    ml_probability: float
    scam_probability: float
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    reasons: List[str]


class BatchPredictResponse(BaseModel):
    total: int
    spam_count: int
    ham_count: int
    results: List[BatchItemResult]


@app.get("/")
def health_check() -> dict:
    return {
        "status": "ok",
        "service": "ScamShield-AI Backend",
        "version": "1.2.0",
        "model_path": str(MODEL_PATH),
    }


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
    final_prob = combine_probabilities(ml_prob, len(reasons), boost)
    is_scam = final_prob >= 0.50

    return PredictionResponse(
        is_scam=is_scam,
        ml_probability=round(ml_prob, 4),
        scam_probability=round(final_prob, 4),
        risk_level=get_risk_level(final_prob),
        label="scam" if is_scam else "genuine",
        reasons=reasons,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    if vectorizer is None or classifier is None:
        raise HTTPException(status_code=503, detail="ML model is not loaded.")

    cleaned = [m.strip() for m in payload.messages]
    if any(not m for m in cleaned):
        raise HTTPException(status_code=400, detail="Messages list cannot contain empty strings.")

    features = vectorizer.transform(cleaned)
    ml_probs = classifier.predict_proba(features)[:, 1]

    results: List[BatchItemResult] = []
    spam_count = 0

    for idx, (text, raw_ml_prob) in enumerate(zip(cleaned, ml_probs)):
        ml_prob = float(raw_ml_prob)
        reasons, boost = detect_signals(text)
        final_prob = combine_probabilities(ml_prob, len(reasons), boost)
        is_scam = final_prob >= 0.50
        if is_scam:
            spam_count += 1

        results.append(
            BatchItemResult(
                index=idx,
                message=text,
                is_scam=is_scam,
                ml_probability=round(ml_prob, 4),
                scam_probability=round(final_prob, 4),
                risk_level=get_risk_level(final_prob),
                reasons=reasons,
            )
        )

    total = len(results)
    return BatchPredictResponse(
        total=total,
        spam_count=spam_count,
        ham_count=total - spam_count,
        results=results,
    )