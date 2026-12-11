# ScamShield-AI

Scam and spam message detection system using TF-IDF + Multinomial Naive Bayes, exposed via a FastAPI backend and tested with a lightweight frontend UI.

## Project Structure

- `ml/` — Dataset cleaning, train/test split, model comparison (`compare_models.py`), and saved artifacts (`models/`).
- `backend/` — FastAPI server (`main.py`) with `POST /predict` endpoint.
- `frontend/` — Web UI (`index.html`) to analyze messages and view risk levels.
- `docs/` — Project notes and architecture documentation.

## Run Locally

1. **Start Backend (port 8000):**
   ```powershell
   cd backend
   uvicorn main:app --reload --port 8000