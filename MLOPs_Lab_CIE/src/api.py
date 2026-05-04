"""Task 4 — FastAPI Serving"""
import json, pathlib
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

app   = FastAPI()
model = joblib.load("models/best_model.pkl")

class ShipInput(BaseModel):
    weight_kg:      float = Field(..., ge=0.5,  le=50)
    distance_km:    float = Field(..., ge=5,    le=500)
    is_express:     int   = Field(..., ge=0,    le=1)
    warehouse_load: int   = Field(..., ge=1,    le=5)

@app.get("/status")
def status():
    return {"alive": True, "service": "SpeedCargo shipping_days API"}

@app.post("/infer")
def infer(data: ShipInput):
    X    = np.array([[data.weight_kg, data.distance_km, data.is_express, data.warehouse_load]])
    pred = round(float(model.predict(X)[0]), 3)

    result = {
        "health_endpoint": "/status",
        "predict_endpoint": "/infer",
        "port": 8888,
        "health_response": {"alive": True, "service": "SpeedCargo shipping_days API"},
        "test_input": data.model_dump(),
        "prediction": pred
    }
    pathlib.Path("results").mkdir(exist_ok=True)
    (pathlib.Path("results") / "step4_s4.json").write_text(json.dumps(result, indent=2))
    return {"predicted_shipping_days": pred}