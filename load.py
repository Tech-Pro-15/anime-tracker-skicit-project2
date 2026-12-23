"""LOAD: save the DataFrame into a SQLite database file."""
import sqlite3

import pandas as pd

from base import PipelineStep
from helpers import timer

TABLE_NAME = "anime_seasonal"


class Loader(PipelineStep):
    """Saves the data (child of PipelineStep)."""

    def __init__(self, db_path: str) -> None:
        super().__init__("load")
        self.db_path = db_path

    @timer
    def run(self, df: pd.DataFrame) -> int:
        # "replace" means running the pipeline twice does not create duplicates
        connection = sqlite3.connect(self.db_path)
        try:
            df.to_sql(TABLE_NAME, connection, if_exists="replace", index=False)
        finally:
            connection.close()
        self._rows_handled = len(df)
        return len(df)
