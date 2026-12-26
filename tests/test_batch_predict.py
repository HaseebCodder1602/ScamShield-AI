from fastapi.testclient import TestClient
from backend.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        res = client.get("/")
        assert res.status_code == 200
        data = res.json()
        assert data.get("status") == "ok"


def test_single_predict_scam():
    with TestClient(app) as client:
        res = client.post(
            "/predict",
            json={"message": "Aap ka JazzCash account block ho gaya hai, foran OTP share karein"},
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert "scam_probability" in data
        assert data.get("risk_level") in {"LOW", "MEDIUM", "HIGH"}


def test_batch_predict_mixed_messages():
    with TestClient(app) as client:
        payload = {
            "messages": [
                "Aap ka JazzCash account block ho gaya hai, foran OTP share karein",
                "Congratulations! You won a lottery prize, click bit.ly/claim now",
                "Bhai aaj sham 5 baje lab mein milte hain",
            ]
        }
        res = client.post("/predict/batch", json=payload)
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["total"] == 3
        assert data["spam_count"] + data["ham_count"] == 3
        assert len(data["results"]) == 3
        for item in data["results"]:
            assert item["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
            assert isinstance(item["reasons"], list)


def test_batch_predict_empty_list_returns_422():
    with TestClient(app) as client:
        res = client.post("/predict/batch", json={"messages": []})
        assert res.status_code == 422


def test_batch_predict_blank_message_returns_400():
    with TestClient(app) as client:
        res = client.post("/predict/batch", json={"messages": ["   "]})
        assert res.status_code == 400