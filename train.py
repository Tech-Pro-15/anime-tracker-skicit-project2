"""Train and tune the anime rating prediction model."""

import json
import os
import sqlite3
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split

from config import settings
from load import TABLE_NAME
from ml_pipeline import FEATURE_COLUMNS, TARGET_COLUMN, create_ml_pipeline

MODEL_FOLDER = "models"
RESULTS_FOLDER = "results"
MODEL_PATH = os.path.join(MODEL_FOLDER, "anime_rating_model.joblib")
TEST_DATA_PATH = os.path.join(RESULTS_FOLDER, "held_out_test_data.csv")
BEST_PARAMS_PATH = os.path.join(RESULTS_FOLDER, "best_parameters.json")
MODEL_INFO_PATH = os.path.join(RESULTS_FOLDER, "model_info.json")

TEST_SIZE = settings.ml_test_size
RANDOM_STATE = settings.ml_random_state
CV_FOLDS = settings.ml_cv_folds


def load_training_data(db_path: str) -> pd.DataFrame:
    """Read the existing SQLite table and prepare rows for machine learning."""

    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"Database '{db_path}' was not found. Run 'python main.py' first."
        )

    with sqlite3.connect(db_path) as connection:
        try:
            df = pd.read_sql_query(f"SELECT * FROM {TABLE_NAME}", connection)
        except Exception as error:
            raise RuntimeError(
                f"Could not read table '{TABLE_NAME}'. Run the ETL pipeline first."
            ) from error

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "The database is missing columns required for ML: "
            + ", ".join(missing_columns)
        )

    # One anime may appear more than once in seasonal records. Keep one row per ID
    # so the same anime cannot appear in both the training and test partitions.
    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"], keep="last")

    # A supervised model needs a known answer (target) for every training row.
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    df = df.dropna(subset=[TARGET_COLUMN]).copy()

    # Ensure numeric columns contain numbers; invalid values become missing and
    # are handled by SimpleImputer inside the Pipeline.
    for column in ["year", "num_episodes", "genre_count", "studio_count"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Keep categorical values as strings. Empty strings are treated as missing.
    for column in ["season", "genres", "studios"]:
        df[column] = df[column].replace("", pd.NA)

    if len(df) < 10:
        raise ValueError(
            f"Only {len(df)} rated, unique anime records are available. "
            "At least 10 are required for this training setup. "
            "Try collecting more seasons or checking the database."
        )

    return df[FEATURE_COLUMNS + [TARGET_COLUMN]].reset_index(drop=True)


def train_model(db_path: str = settings.db_path) -> Dict[str, Any]:
    """Split data, run cross-validated GridSearchCV, and save the best Pipeline."""

    print("\n===== MACHINE LEARNING TRAINING =====")
    df = load_training_data(db_path)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    if len(X_train) < CV_FOLDS:
        raise ValueError(
            f"Not enough training rows ({len(X_train)}) for {CV_FOLDS}-fold "
            "cross-validation. Collect more data or reduce CV_FOLDS."
        )

    print(f"Total usable records: {len(df)}")
    print(f"Training records: {len(X_train)}")
    print(f"Held-out test records: {len(X_test)}")
    print(f"Cross-validation folds: {CV_FOLDS}")

    pipeline = create_ml_pipeline()

    # The 'model__' prefix means these settings belong to the model step
    # inside the complete Pipeline.
    parameter_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 10],
        "model__min_samples_split": [2, 5],
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="neg_mean_absolute_error",
        cv=CV_FOLDS,
        n_jobs=-1,
        refit=True,
        verbose=1,
        error_score="raise",
    )

    # Only training data is passed to GridSearchCV. The test set is not used
    # to select hyperparameters.
    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    os.makedirs(MODEL_FOLDER, exist_ok=True)
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    # Save preprocessing and the fitted model together as one reusable object.
    joblib.dump(best_model, MODEL_PATH)

    # Save the held-out rows so evaluate.py can use the exact same test split.
    test_data = X_test.copy()
    test_data[TARGET_COLUMN] = y_test
    test_data.to_csv(TEST_DATA_PATH, index=False)

    best_params = {
        "best_parameters": search.best_params_,
        "best_cross_validation_mae": float(-search.best_score_),
        "cv_folds": CV_FOLDS,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }

    model_info = {
        "model_path": MODEL_PATH,
        "target_column": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "training_rows": int(len(X_train)),
        "held_out_test_rows": int(len(X_test)),
        "unique_rated_records": int(len(df)),
        "model_type": "RandomForestRegressor",
    }

    with open(BEST_PARAMS_PATH, "w", encoding="utf-8") as file:
        json.dump(best_params, file, indent=2)

    with open(MODEL_INFO_PATH, "w", encoding="utf-8") as file:
        json.dump(model_info, file, indent=2)

    print("\nBest parameters:")
    print(json.dumps(best_params, indent=2))
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved held-out test data: {TEST_DATA_PATH}")
    print("Training complete.")

    return {
        "model_path": MODEL_PATH,
        "test_data_path": TEST_DATA_PATH,
        "best_parameters": search.best_params_,
        "best_cv_mae": float(-search.best_score_),
    }


if __name__ == "__main__":
    train_model()
