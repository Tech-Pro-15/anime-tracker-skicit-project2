"""Base class for the three ETL steps (used for inheritance)."""
from typing import Any


class PipelineStep:
    """Parent class of Extractor, Transformer and Loader."""

    def __init__(self, name: str) -> None:
        self.name = name            # public attribute
        self._rows_handled = 0      # protected attribute (children can use it)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', rows={self._rows_handled})"

    def run(self, data: Any) -> Any:
        """Every child class must write its own run()."""
        raise NotImplementedError("Child class must implement run()")
