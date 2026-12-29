"""FastAPI backend for serving diabetes risk predictions and model metrics."""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "diabetes_pipeline.joblib"
ZERO_AS_NAN_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

REFERENCE_RANGES = {
    "Pregnancies": (0, 5, "count"),
    "Glucose": (70, 140, "mg/dL"),
    "BloodPressure": (60, 80, "mm Hg"),
    "SkinThickness": (10, 35, "mm"),
    "Insulin": (16, 166, "mu U/mL"),
    "BMI": (18.5, 24.9, "kg/m²"),
    "DiabetesPedigreeFunction": (0.0, 0.5, "score"),
    "Age": (18, 45, "years"),
}

model_state: dict = {
    "pipeline": None,
    "model_name": None,
    "features": None,
    "metrics": [],
    "feature_importances": {},
    "loaded": False,
}


def load_model_artifact() -> None:
    """Load the serialized scikit-learn pipeline artifact if present."""
    if not MODEL_PATH.exists():
        model_state["pipeline"] = None
        model_state["model_name"] = None
        model_state["features"] = None
        model_state["metrics"] = []
        model_state["feature_importances"] = {}
        model_state["loaded"] = False
        return

    artifact = joblib.load(MODEL_PATH)
    model_state["pipeline"] = artifact["pipeline"]
    model_state["model_name"] = artifact["model_name"]
    model_state["features"] = artifact["features"]
    model_state["metrics"] = artifact.get("metrics", [])
    model_state["feature_importances"] = artifact.get("feature_importances", {})
    model_state["loaded"] = True


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model_artifact()
    yield


app = FastAPI(
    title="Diabetes Risk Prediction API",
    description="Predicts diabetes risk from clinical features using a trained scikit-learn pipeline.",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PatientFeatures(BaseModel):
    Pregnancies: int = Field(..., ge=0, le=20, description="Number of pregnancies")
    Glucose: float = Field(..., ge=0, le=400, description="Plasma glucose concentration (mg/dL)")
    BloodPressure: float = Field(..., ge=0, le=250, description="Diastolic blood pressure (mm Hg)")
    SkinThickness: float = Field(..., ge=0, le=150, description="Triceps skin fold thickness (mm)")
    Insulin: float = Field(..., ge=0, le=1000, description="2-Hour serum insulin (mu U/ml)")
    BMI: float = Field(..., ge=0, le=100, description="Body mass index (kg/m^2)")
    DiabetesPedigreeFunction: float = Field(..., ge=0, le=5, description="Diabetes pedigree function")
    Age: int = Field(..., ge=1, le=120, description="Age in years")


class FactorDetail(BaseModel):
    feature: str
    value: float
    importance: float
    status: str


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability: float
    risk_tier: str
    model: str
    top_factors: list[FactorDetail]


def _classify_factor_status(feature: str, value: float) -> str:
    if feature in ZERO_AS_NAN_COLS and value == 0:
        return "Missing (Imputed)"
    low, high, _ = REFERENCE_RANGES[feature]
    if value > high:
        return "Above Typical"
    if value < low:
        return "Below Typical"
    return "Within Range"


def _compute_risk_tier(probability_pct: float) -> str:
    if probability_pct < 35.0:
        return "Low"
    if probability_pct < 65.0:
        return "Moderate"
    return "High"


@app.get("/")
def health_check() -> dict:
    """Return API health status and loaded model metadata."""
    return {
        "status": "ok" if model_state["loaded"] else "model_not_loaded",
        "model_name": model_state["model_name"],
        "loaded": model_state["loaded"],
    }


@app.get("/metrics")
def get_metrics() -> dict:
    """Return model comparison metrics and feature importances."""
    if not model_state["loaded"]:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not loaded. Run train_model.py first.",
        )
    return {
        "best_model": model_state["model_name"],
        "models": model_state["metrics"],
        "feature_importances": model_state["feature_importances"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientFeatures) -> PredictionResponse:
    """Predict diabetes risk and explain top contributing clinical factors."""
    if not model_state["loaded"] or model_state["pipeline"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not loaded. Run train_model.py first.",
        )

    features = model_state["features"]
    row = patient.model_dump()
    input_df = pd.DataFrame([row], columns=features)
    input_df[ZERO_AS_NAN_COLS] = input_df[ZERO_AS_NAN_COLS].replace(0, np.nan)

    pipeline = model_state["pipeline"]
    prediction = int(pipeline.predict(input_df)[0])
    probability = round(float(pipeline.predict_proba(input_df)[0][1]) * 100.0, 1)

    importances = model_state["feature_importances"]
    sorted_features = sorted(
        features,
        key=lambda feat: importances.get(feat, 0.0),
        reverse=True,
    )[:3]
    top_factors = [
        FactorDetail(
            feature=feat,
            value=float(row[feat]),
            importance=float(importances.get(feat, 0.0)),
            status=_classify_factor_status(feat, float(row[feat])),
        )
        for feat in sorted_features
    ]

    return PredictionResponse(
        prediction=prediction,
        label="Elevated Risk" if prediction == 1 else "Lower Risk",
        probability=probability,
        risk_tier=_compute_risk_tier(probability),
        model=model_state["model_name"],
        top_factors=top_factors,
    )
