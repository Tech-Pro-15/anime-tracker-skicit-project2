"""EXTRACT: download seasonal anime from the MAL API and validate it."""
import json
import os
import time
from typing import Any, Dict, List, Tuple

import requests
from pydantic import ValidationError

from base import PipelineStep
from config import API_FIELDS, BASE_URL, CACHE_FOLDER, PAGE_LIMIT
from helpers import timer
from models import Anime, ExtractStats


class Extractor(PipelineStep):
    """Gets the data from the API (child of PipelineStep)."""

    def __init__(self, client_id: str) -> None:
        super().__init__("extract")
        self.__client_id = client_id          # private: the secret key
        self.stats = ExtractStats()

    def __make_headers(self) -> Dict[str, str]:
        """Private method: the header that holds the Client ID."""
        return {"X-MAL-CLIENT-ID": self.__client_id}

    def _get_page(self, url: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Download one page (try up to 3 times)."""
        for attempt in range(3):
            response = requests.get(
                url, params=params, headers=self.__make_headers(), timeout=30
            )
            if response.status_code == 200:
                return response.json()
            if response.status_code in (401, 403):
                raise RuntimeError("MAL rejected the Client ID. Check your .env file.")
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(2 * (attempt + 1))   # wait and try again
            else:
                response.raise_for_status()
        raise RuntimeError("Could not download the page after 3 tries")

    def _download_season(self, year: int, season: str) -> List[Dict[str, Any]]:
        """Download all pages of one season (offset loop)."""
        url = f"{BASE_URL}/anime/season/{year}/{season}"
        all_items: List[Dict[str, Any]] = []
        offset = 0
        while True:
            params = {"limit": PAGE_LIMIT, "offset": offset, "fields": API_FIELDS}
            page = self._get_page(url, params)
            items = page.get("data", [])
            if len(items) == 0:
                break
            all_items.extend(items)
            if not page.get("paging", {}).get("next"):
                break
            offset = offset + PAGE_LIMIT
            time.sleep(1)   # be polite to the API
        return all_items

    def _get_season(self, year: int, season: str) -> List[Dict[str, Any]]:
        """Use the cache file if it exists, otherwise download and save it (json)."""
        os.makedirs(CACHE_FOLDER, exist_ok=True)
        cache_file = os.path.join(CACHE_FOLDER, f"{year}_{season}.json")

        if os.path.exists(cache_file):
            print(f"  {season} {year}: loaded from cache")
            with open(cache_file, "r", encoding="utf-8") as file:
                return json.load(file)

        if self.__client_id.strip() == "":
            raise RuntimeError("MAL_CLIENT_ID is missing. Copy .env.example to .env first.")

        print(f"  {season} {year}: downloading from API")
        items = self._download_season(year, season)
        with open(cache_file, "w", encoding="utf-8") as file:
            json.dump(items, file)
        return items

    def _validate(self, items: List[Dict[str, Any]]) -> List[Anime]:
        """Check every record with Pydantic and count the bad ones."""
        good_records = []
        for item in items:
            self.stats.received += 1
            try:
                good_records.append(Anime.model_validate(item.get("node", {})))
                self.stats.valid += 1
            except ValidationError:
                self.stats.invalid += 1
        return good_records

    @timer
    def run(self, seasons: List[Tuple[int, str]]) -> List[Dict[str, Any]]:
        """Return a list of dictionaries (one per anime)."""
        records: List[Dict[str, Any]] = []
        for year, season in seasons:
            items = self._get_season(year, season)
            for anime in self._validate(items):
                row = anime.model_dump()
                row["year"] = year
                row["season"] = season
                records.append(row)
        self._rows_handled = len(records)
        return records
