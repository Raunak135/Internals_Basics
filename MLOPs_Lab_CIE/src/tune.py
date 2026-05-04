"""Task 2 — Hyperparameter Tuning (Grid Search, 3-fold CV)"""
import json, pathlib, itertools
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error
import mlflow
import joblib

DATA = pathlib.Path("data/training_data.csv")
RDIR = pathlib.Path("results"); RDIR.mkdir(exist_ok=True)
MDIR = pathlib.Path("models");  MDIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
X  = df[["weight_kg","distance_km","is_express","warehouse_load"]]
y  = df["shipping_days"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

param_grid = {
    "n_estimators":  [100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth":     [3, 5, 7],
}
combos = list(itertools.product(
    param_grid["n_estimators"],
    param_grid["learning_rate"],
    param_grid["max_depth"]
))

mlflow.set_experiment("speedcargo-shipping-days")

best_mae  = float("inf")
best_params = {}
best_model  = None

with mlflow.start_run(run_name="tuning-speedcargo") as parent:
    for n, lr, md in combos:
        with mlflow.start_run(run_name=f"n{n}_lr{lr}_md{md}", nested=True):
            model = GradientBoostingRegressor(
                n_estimators=n, learning_rate=lr, max_depth=md, random_state=42)
            cv_scores = cross_val_score(model, X_train, y_train,
                                        cv=3, scoring="neg_mean_absolute_error")
            cv_mae = float(-cv_scores.mean())
            mlflow.log_params({"n_estimators": n, "learning_rate": lr, "max_depth": md})
            mlflow.log_metric("cv_mae", cv_mae)
            print(f"n={n} lr={lr} md={md} => cv_mae={cv_mae:.4f}")
            if cv_mae < best_mae:
                best_mae    = cv_mae
                best_params = {"n_estimators": n, "learning_rate": lr, "max_depth": md}
                best_model  = model

# Retrain best on full train set
best_model.set_params(**best_params)
best_model.fit(X_train, y_train)
preds    = best_model.predict(X_test)
test_mae = mean_absolute_error(y_test, preds)
joblib.dump(best_model, MDIR / "best_model.pkl")
print(f"Best params: {best_params}  cv_mae={best_mae:.4f}")

out = {
    "search_type": "grid",
    "n_folds": 3,
    "total_trials": len(combos),
    "best_params": best_params,
    "best_mae": round(test_mae, 4),
    "best_cv_mae": round(best_mae, 4),
    "parent_run_name": "tuning-speedcargo"
}
(pathlib.Path("results") / "step2_s2.json").write_text(json.dumps(out, indent=2))
print("Saved results/step2_s2.json")