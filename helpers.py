"""Small helper functions, including higher order functions."""
import time
from functools import lru_cache
from typing import Callable

import pandas as pd


def timer(func: Callable) -> Callable:
    """Decorator (higher order function): prints how long a function took."""

    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        print(f"  -> {func.__name__} finished in {time.time() - start:.2f} seconds")
        return result

    return wrapper


def make_threshold_checker(threshold: float) -> Callable[[float], int]:
    """Returns a function that gives 1 if the score is >= threshold, else 0."""

    def checker(score: float) -> int:
        if pd.isna(score):
            return 0
        if score >= threshold:
            return 1
        return 0

    return checker


@lru_cache(maxsize=None)   # caching: same score is only calculated once
def get_score_category(score: float) -> str:
    """Turn a score into a category."""
    if pd.isna(score):
        return "Unrated"
    if score < 5:
        return "Low"
    if score < 7:
        return "Average"
    if score < 8:
        return "Good"
    if score < 9:
        return "Excellent"
    return "Masterpiece"


@lru_cache(maxsize=None)
def get_episode_category(episodes: float) -> str:
    """Turn the number of episodes into a category."""
    if pd.isna(episodes) or episodes == 0:
        return "Unknown"
    if episodes == 1:
        return "Single"
    if episodes <= 13:
        return "Short"
    if episodes <= 26:
        return "Standard"
    return "Long"
