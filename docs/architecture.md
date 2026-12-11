# ScamShield-AI — Architecture & Overview

## 1. Overview
ScamShield-AI detects scam and phishing messages across English and Roman Urdu inputs. It combines a trained machine learning text classifier with pattern-based risk signal detection and returns a risk level (`LOW`, `MEDIUM`, `HIGH`) along with explainable reasons.

## 2. Project Structure
- `ml/` — Data exploration, cleaning, stratified train/test split, model comparison (`compare_models.py`), and saved model artifacts (`models/`).
- `backend/` — FastAPI service (`main.py`) exposing `GET /` and `POST /predict`.
- `frontend/` — Browser UI (`index.html`) for testing messages and viewing risk scores and indicators.
- `docs/` — Architecture notes and project documentation.

## 3. ML Pipeline
1. **Cleaning (`prepare_data.py`):** Maps `ham` -> `0` and `spam` -> `1`, removes extra columns and duplicate messages.
2. **Splitting (`split_data.py`):** Stratified 80/20 train/test split to preserve class ratios.
3. **Vectorization & Modeling (`compare_models.py`):** Uses TF-IDF (`ngram_range=(1, 2)`, `max_features=5000`, English stop words) and compares classifiers, saving the best model (`Multinomial Naive Bayes`) to `ml/models/`.

## 4. Hybrid Scoring & API (`POST /predict`)
- Computes `ml_probability` from the saved TF-IDF + Multinomial Naive Bayes model.
- Scans for high-risk English and Roman Urdu indicators (credentials/OTP/PIN, prizes/lotteries, urgency/suspension threats, verification/links, financial/wallet terms).
- Combines signals when multiple indicators appear, returning:
  - `is_scam` (`bool`)
  - `ml_probability` (`float`)
  - `scam_probability` (`float`)
  - `risk_level` (`LOW` < 0.40, `MEDIUM` 0.40–0.69, `HIGH` >= 0.70)
  - `label` (`"scam"` or `"genuine"`)
  - `reasons` (`list[str]`)

## 5. Limitations & Future Improvements
- The base dataset is primarily English SMS messages; expanding training data with labeled Roman Urdu / local scam messages will improve pure ML recall on regional phrasing.
- Keyword rules can trigger on benign messages that mention words like `bank`, `link`, or `verify` in normal context; tuning weights and adding a `/predict/batch` endpoint are logical next steps.