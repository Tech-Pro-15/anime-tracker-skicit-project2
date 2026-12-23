"""Settings and simple constants for the project."""
from datetime import date
from typing import Dict, List, Tuple

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Reads values from the .env file (pydantic_settings)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    mal_client_id: str = ""            # your MyAnimeList Client ID
    db_path: str = "anime_tracker.db"  # where the data is loaded (SQLite file)
    number_of_seasons: int = 4         # how many seasons to download
    ml_test_size: float = 0.20         # held-out test fraction
    ml_random_state: int = 42          # repeatable train/test split
    ml_cv_folds: int = 5               # cross-validation folds


settings = Settings()

# Constants
BASE_URL = "https://api.myanimelist.net/v2"
PAGE_LIMIT = 100
API_FIELDS = "id,title,mean,num_episodes,start_date,genres,studios"
CACHE_FOLDER = "cache"
OUTPUT_FOLDER = "eda_output"
HIGH_RATING = 8.0
MIN_TITLES_PER_STUDIO = 2

SEASON_NAMES: List[str] = ["winter", "spring", "summer", "fall"]
SEASON_NUMBER: Dict[str, int] = {"winter": 0, "spring": 1, "summer": 2, "fall": 3}


def get_last_seasons(how_many: int) -> List[Tuple[int, str]]:
    """Return the newest seasons (current one first) as (year, season)."""
    today = date.today()

    # month 1-3 -> winter, 4-6 -> spring, 7-9 -> summer, 10-12 -> fall
    if today.month <= 3:
        index = 0
    elif today.month <= 6:
        index = 1
    elif today.month <= 9:
        index = 2
    else:
        index = 3

    year = today.year
    seasons = []
    for _ in range(how_many):
        seasons.append((year, SEASON_NAMES[index]))
        index = index - 1
        if index < 0:      # go back to fall of the previous year
            index = 3
            year = year - 1
    return seasons
