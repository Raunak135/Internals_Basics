"""Task 3 — CLI Predictor for Docker"""
import argparse, json, pathlib
import joblib
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--weight_kg",      type=float, required=True)
parser.add_argument("--distance_km",    type=float, required=True)
parser.add_argument("--is_express",     type=int,   required=True)
parser.add_argument("--warehouse_load", type=int,   required=True)
args = parser.parse_args()

model = joblib.load("/app/models/best_model.pkl")
X     = np.array([[args.weight_kg, args.distance_km, args.is_express, args.warehouse_load]])
pred  = round(float(model.predict(X)[0]), 3)

result = {
    "image_name": "speedcargo-predictor",
    "image_tag":  "v1",
    "base_image": "python:3.12-slim",
    "test_input": {
        "weight_kg":      args.weight_kg,
        "distance_km":    args.distance_km,
        "is_express":     args.is_express,
        "warehouse_load": args.warehouse_load,
    },
    "prediction": pred
}
print(json.dumps(result, indent=2))

out = pathlib.Path("results")
out.mkdir(exist_ok=True)
(out / "step3_s3.json").write_text(json.dumps(result, indent=2))