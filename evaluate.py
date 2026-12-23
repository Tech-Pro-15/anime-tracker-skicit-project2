"""Evaluate the saved best model on its held-out test set."""

import json
import os
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ml_pipeline import FEATURE_COLUMNS, TARGET_COLUMN
from train import MODEL_PATH, RESULTS_FOLDER, TEST_DATA_PATH


METRICS_PATH = os.path.join(RESULTS_FOLDER, "evaluation_metrics.json")


def evaluate_model() -> Dict[str, Any]:
    """Calculate regression metrics using only the saved held-out test rows."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Run 'python train.py' first."
        )
    if not os.path.exists(TEST_DATA_PATH):
        raise FileNotFoundError(
            "Held-out test data not found. Run 'python train.py' first."
        )

    model = joblib.load(MODEL_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    if test_df.empty:
        raise ValueError("The held-out test dataset is empty.")

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]
    predictions = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, predictions))
    mse = float(mean_squared_error(y_test, predictions))
    rmse = float(np.sqrt(mse))

    # R² is not defined when the test set contains fewer than two records.
    r2 = float(r2_score(y_test, predictions)) if len(y_test) >= 2 else None

    metrics = {
        "test_records": int(len(y_test)),
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
    }

    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\n===== HELD-OUT TEST RESULTS =====")
    print(f"Test records: {len(y_test)}")
    print(f"MAE : {mae:.4f}")
    print(f"MSE : {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print("R²  :", f"{r2:.4f}" if r2 is not None else "not available")
    print(f"Metrics saved to {METRICS_PATH}")

    return metrics


if __name__ == "__main__":
    evaluate_model()
