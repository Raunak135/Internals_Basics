"""Task 1 — Experiment Tracking & Model Comparison"""
import json, pathlib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import mlflow
import mlflow.sklearn
import joblib

DATA  = pathlib.Path("data/training_data.csv")
RDIR  = pathlib.Path("results"); RDIR.mkdir(exist_ok=True)
MDIR  = pathlib.Path("models");  MDIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
X  = df[["weight_kg","distance_km","is_express","warehouse_load"]]
y  = df["shipping_days"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

mlflow.set_experiment("speedcargo-shipping-days")

models = {
    "RandomForest":      RandomForestRegressor(n_estimators=100, random_state=42),
    "GradientBoosting":  GradientBoostingRegressor(n_estimators=100, random_state=42),
}

results = []
for name, model in models.items():
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("project_phase", "model_selection")
        mlflow.log_params(model.get_params())
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae  = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mlflow.log_metric("mae",  mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.sklearn.log_model(model, name=name)
        results.append({"name": name, "mae": round(mae,4), "rmse": round(rmse,4), "model": model})
        print(f"{name} => MAE:{mae:.4f}  RMSE:{rmse:.4f}")

best = min(results, key=lambda x: x["mae"])
joblib.dump(best["model"], MDIR / "best_model.pkl")
print(f"Best model: {best['name']}  MAE={best['mae']}")

out = {
    "experiment_name": "speedcargo-shipping-days",
    "models": [{"name": r["name"], "mae": r["mae"], "rmse": r["rmse"]} for r in results],
    "best_model": best["name"],
    "best_metric_name": "mae",
    "best_metric_value": best["mae"]
}
(RDIR / "step1_s1.json").write_text(json.dumps(out, indent=2))
print("Saved results/step1_s1.json")