"""Data sources for the three raw inputs the search index is built from.

Two things changed relative to the original ``src/dataset.py``:

1. The MongoDB URI is no longer a literal in source - it comes from settings.
2. Nothing connects at import time. The original module opened a client when it
   was first imported, which meant the Streamlit app, the unit tests and the
   validation script all required a reachable database just to *start*.

Both sources satisfy :class:`ProjectDataSource`, so the pipeline can be driven
from the committed CSV seeds offline and from Mongo in production without any
change to calling code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from sbert_search.config import Settings

DESCRIPTION_COLUMNS = ("title", "learn", "description", "domain")
TOPIC_COLUMNS = ("title", "topic_name")
ABBREVIATION_COLUMNS = ("acronym", "context")


class MissingDataError(RuntimeError):
    """Raised when a required input is absent or malformed.

    The original code caught every exception, printed it and returned ``None``,
    so a missing collection surfaced later as an ``AttributeError`` on a
    ``NoneType``. Failing here keeps the traceback pointed at the real cause.
    """


def _require_columns(df: pd.DataFrame, columns: tuple[str, ...], origin: str) -> pd.DataFrame:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise MissingDataError(f"{origin} is missing required column(s): {', '.join(missing)}")
    if df.empty:
        raise MissingDataError(f"{origin} returned no rows")
    return df


class ProjectDataSource(Protocol):
    """The three inputs needed to assemble the training corpus."""

    def get_project_descriptions(self) -> pd.DataFrame: ...

    def get_project_topics(self) -> pd.DataFrame: ...

    def get_abbreviations(self) -> pd.DataFrame: ...


class CsvDataSource:
    """Reads the seed files committed under ``data/``.

    This is what makes the project runnable by a new joiner who has no database
    credentials, and what lets CI exercise the real pipeline end to end.
    """

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = Path(data_dir)

    def _read(self, filenames: tuple[str, ...], columns: tuple[str, ...]) -> pd.DataFrame:
        """Read the first of ``filenames`` that exists."""
        for filename in filenames:
            path = self._data_dir / filename
            if not path.exists():
                continue
            df = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)
            return _require_columns(df, columns, origin=str(path))
        expected = " or ".join(str(self._data_dir / f) for f in filenames)
        raise MissingDataError(f"expected seed file not found: {expected}")

    def get_project_descriptions(self) -> pd.DataFrame:
        return self._read(("project_description.csv",), DESCRIPTION_COLUMNS)

    def get_project_topics(self) -> pd.DataFrame:
        return self._read(("project_topics.csv",), TOPIC_COLUMNS)

    def get_abbreviations(self) -> pd.DataFrame:
        # CSV is preferred: it diffs in git, so a change to the abbreviation
        # table is reviewable and can trigger the pipeline like any other
        # change. The .xlsx original is still accepted.
        return self._read(("abbreviations.csv", "Abbreviations.xlsx"), ABBREVIATION_COLUMNS)


class MongoDataSource:
    """Production source. The client is opened lazily and reused."""

    def __init__(self, uri: str, database: str) -> None:
        self._uri = uri
        self._database = database
        # Annotated as Any because pymongo is an optional extra: importing
        # MongoClient for a real annotation would defeat the lazy import below.
        self._client: Any = None

    def _collection(self, name: str) -> Any:
        if self._client is None:
            try:
                from pymongo import MongoClient
            except ImportError as exc:  # pragma: no cover - depends on extras
                raise MissingDataError(
                    "pymongo is not installed. Install the 'mongo' extra: pip install -e '.[mongo]'"
                ) from exc
            # Fail fast rather than blocking the pipeline for the 30s default.
            self._client = MongoClient(self._uri, serverSelectionTimeoutMS=5_000)
        return self._client[self._database][name]

    def _read(self, collection: str, columns: tuple[str, ...]) -> pd.DataFrame:
        rows = list(self._collection(collection).find({}, {"_id": False}))
        df = pd.DataFrame(rows)
        return _require_columns(df, columns, origin=f"mongo collection '{collection}'")

    def get_project_descriptions(self) -> pd.DataFrame:
        return self._read("project_description", DESCRIPTION_COLUMNS)

    def get_project_topics(self) -> pd.DataFrame:
        return self._read("project_topics", TOPIC_COLUMNS)

    def get_abbreviations(self) -> pd.DataFrame:
        return self._read("Abbreviations", ABBREVIATION_COLUMNS)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


def build_data_source(settings: Settings) -> ProjectDataSource:
    """Select the source configured by ``SEARCH_DATA_SOURCE``."""
    if settings.data_source == "mongo":
        # Validated in Settings, so mongo_uri is guaranteed non-None here.
        assert settings.mongo_uri is not None
        return MongoDataSource(
            uri=settings.mongo_uri.get_secret_value(),
            database=settings.mongo_database,
        )
    return CsvDataSource(settings.data_dir)
