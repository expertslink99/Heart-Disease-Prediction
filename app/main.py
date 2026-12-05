
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="Heart Disease Prediction API",
    description="Machine Learning API for Heart Disease Prediction",
    version="1.0"
)

# Load trained XGBoost model
model = joblib.load("models/xgboost.pkl")


class PatientData(BaseModel):
    age: float
    sex: str
    dataset: str
    cp: str
    trestbps: float
    chol: float
    fbs: str
    restecg: str
    thalch: float
    exang: str
    oldpeak: float
    slope: str
    ca: float
    thal: str


@app.get("/")
def home():
    return {
        "message": "Heart Disease Prediction API is running",
        "model": "XGBoost"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: PatientData):
    patient_df = pd.DataFrame([data.model_dump()])

    prediction = int(model.predict(patient_df)[0])
    probability = float(model.predict_proba(patient_df)[0][1])

    result = (
        "Heart Disease Detected"
        if prediction == 1
        else "No Heart Disease Detected"
    )

    return {
        "prediction": prediction,
        "result": result,
        "probability": round(probability, 4)
    }
