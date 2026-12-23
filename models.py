"""Pydantic models (validation) and a dataclass (statistics)."""
from dataclasses import dataclass
from typing import List, Optional

from pydantic import BaseModel, Field


class NamedItem(BaseModel):
    """A genre or a studio coming from the API."""

    id: int
    name: str


class Anime(BaseModel):
    """One anime record. Pydantic checks the types and the ranges."""

    id: int = Field(gt=0)
    title: str = Field(min_length=1)
    mean: Optional[float] = Field(default=None, ge=0, le=10)
    num_episodes: Optional[int] = Field(default=None, ge=0)
    start_date: Optional[str] = None
    genres: List[NamedItem] = []
    studios: List[NamedItem] = []


@dataclass
class ExtractStats:
    """Counts how many records were received / valid / invalid."""

    received: int = 0
    valid: int = 0
    invalid: int = 0
