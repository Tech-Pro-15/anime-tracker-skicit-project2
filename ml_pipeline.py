"""Build the complete scikit-learn preprocessing + regression Pipeline."""

from typing import List

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# These columns must exist in the transformed anime_seasonal table.
NUMERIC_FEATURES: List[str] = [
    "year",
    "num_episodes",
    "genre_count",
    "studio_count",
]

CATEGORICAL_FEATURES: List[str] = [
    "season",
    "genres",
    "studios",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "mean"


def create_ml_pipeline() -> Pipeline:
    """Create preprocessing branches and connect them to a Random Forest model."""

    numeric_pipeline = Pipeline(
        steps=[
            # Fill missing numeric values with the median of the training fold.
            ("imputer", SimpleImputer(strategy="median")),
            # Put numeric columns on a comparable scale.
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            # Fill missing categories before encoding them.
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # Convert text categories into numeric indicator columns.
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    # The model is part of the same Pipeline as preprocessing.
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return model_pipeline
