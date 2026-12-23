"""Load the saved model and predict an anime rating."""

import os
from typing import Any, Dict

import joblib
import pandas as pd

from ml_pipeline import FEATURE_COLUMNS
from train import MODEL_PATH


def predict_rating(anime_features: Dict[str, Any]) -> float:
    """Return a predicted rating for one anime input dictionary."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Run 'python train.py' first."
        )

    missing = [column for column in FEATURE_COLUMNS if column not in anime_features]
    if missing:
        raise ValueError("Missing prediction fields: " + ", ".join(missing))

    # Build one row in the exact feature order used during training.
    input_df = pd.DataFrame(
        [{column: anime_features[column] for column in FEATURE_COLUMNS}],
        columns=FEATURE_COLUMNS,
    )

    model = joblib.load(MODEL_PATH)
    prediction = float(model.predict(input_df)[0])

    # Anime ratings are expected to be between 0 and 10.
    return max(0.0, min(10.0, prediction))


if __name__ == "__main__":
    example = {
        "year": 2026,
        "num_episodes": 24,
        "genre_count": 3,
        "studio_count": 1,
        "season": "winter",
        "genres": "Action, Fantasy, Adventure",
        "studios": "Example Studio",
    }

    print(f"Predicted anime rating: {predict_rating(example):.2f}/10")
