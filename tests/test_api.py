
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    assert "message" in response.json()


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


def test_prediction_endpoint():

    sample_patient = {
        "age": 55,
        "sex": "Male",
        "dataset": "Cleveland",
        "cp": "typical angina",
        "trestbps": 140,
        "chol": 250,
        "fbs": "True",
        "restecg": "normal",
        "thalch": 150,
        "exang": "False",
        "oldpeak": 1.5,
        "slope": "flat",
        "ca": 0,
        "thal": "normal"
    }

    response = client.post(
        "/predict",
        json=sample_patient
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]

    assert 0 <= result["probability"] <= 1
