"""TRANSFORM: turn the records into a clean pandas DataFrame."""
from typing import Any, Dict, List

import pandas as pd

from base import PipelineStep
from config import HIGH_RATING
from helpers import get_episode_category, get_score_category, make_threshold_checker, timer

FINAL_COLUMNS = [
    "id", "title", "start_date", "season", "year", "season_year", "mean",
    "score_category", "is_highly_rated", "num_episodes", "episode_category",
    "genres", "genre_count", "studios", "studio_count",
]


class Transformer(PipelineStep):
    """Cleans the data and creates new columns (child of PipelineStep)."""

    def __init__(self) -> None:
        super().__init__("transform")

    @timer
    def run(self, records: List[Dict[str, Any]]) -> pd.DataFrame:
        if len(records) == 0:
            return pd.DataFrame(columns=FINAL_COLUMNS)

        df = pd.DataFrame(records)

        # genres and studios are lists of dictionaries -> count them, then make text
        df["genre_count"] = [len(row) for row in df["genres"]]
        df["genres"] = [", ".join([g["name"] for g in row]) for row in df["genres"]]
        df["studio_count"] = [len(row) for row in df["studios"]]
        df["studios"] = [", ".join([s["name"] for s in row]) for row in df["studios"]]

        # season name like "Fall 2026"
        df["season_year"] = [
            season.title() + " " + str(year)
            for season, year in zip(df["season"], df["year"])
        ]

        # categories (functions are passed into apply = higher order function)
        df["score_category"] = df["mean"].apply(get_score_category)
        df["episode_category"] = df["num_episodes"].apply(get_episode_category)
        is_high = make_threshold_checker(HIGH_RATING)
        df["is_highly_rated"] = df["mean"].apply(is_high)

        # remove duplicates and keep the final columns
        df = df.drop_duplicates(subset=["id", "year", "season"], keep="last")
        df = df[FINAL_COLUMNS].reset_index(drop=True)

        self._rows_handled = len(df)
        return df
