"""Typed, environment-driven configuration.

The original project selected paths with a hand-edited ``local_env = True``
constant and embedded the MongoDB credentials in source. Both are replaced here
by a single settings object read from the environment (or a local ``.env``),
so the same artifact runs unchanged on a laptop, in the Jenkins agent and in
the container.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root: .../src/sbert_search/config.py -> up three levels.
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent


class Settings(BaseSettings):
    """Runtime configuration, resolved once per process."""

    model_config = SettingsConfigDict(
        env_prefix="SEARCH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Paths -----------------------------------------------------------
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")

    # --- Data source -----------------------------------------------------
    # "csv" keeps the whole pipeline runnable offline from the seed files in
    # data/; "mongo" is what production uses.
    data_source: Literal["csv", "mongo"] = "csv"
    mongo_uri: SecretStr | None = None
    mongo_database: str = "MainDB"

    # --- Model -----------------------------------------------------------
    # "sbert" is production. "hashing" is a deterministic bag-of-words stand-in
    # with no model download, used to smoke-test the pipeline in CI. It is not
    # semantic - never point production at it.
    embedding_backend: Literal["sbert", "hashing"] = "sbert"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_batch_size: int = 64
    hashing_dimension: int = 256
    # Cosine similarity requires unit-length vectors before an inner-product
    # index. Configurable only so an experiment can measure the difference.
    normalize_embeddings: bool = True

    # "spacy" is the production text pipeline (lemmatisation + NLTK/spaCy
    # stopwords). "simple" is a dependency-free approximation used by the unit
    # tests and by any environment without the ML extra installed.
    text_backend: Literal["spacy", "simple"] = "spacy"
    spacy_model: str = "en_core_web_sm"

    # --- Search ----------------------------------------------------------
    num_search_results: int = 3
    # Results below this cosine similarity are dropped rather than shown as
    # weak matches. 0.0 preserves the original always-return-top-k behaviour.
    min_score: float = 0.0

    # --- Validation gate -------------------------------------------------
    # Share of probe queries that must behave correctly for a rebuilt index to
    # be considered deployable. Read by the Jenkins deploy gate.
    validation_threshold: float = 0.5
    validation_sample_size: int = 5

    @model_validator(mode="after")
    def _check_mongo_credentials(self) -> Settings:
        if self.data_source == "mongo" and self.mongo_uri is None:
            raise ValueError(
                "data_source='mongo' requires SEARCH_MONGO_URI to be set. "
                "Provide it through the environment or a Jenkins credential "
                "binding - never commit it to the repository."
            )
        return self

    # --- Derived paths ---------------------------------------------------
    @property
    def index_path(self) -> Path:
        return self.artifacts_dir / "search.index"

    @property
    def manifest_path(self) -> Path:
        return self.artifacts_dir / "manifest.json"

    @property
    def mappings_path(self) -> Path:
        """Titles aligned positionally with the vectors in the index."""
        return self.artifacts_dir / "project_mappings.csv"

    @property
    def previous_mappings_path(self) -> Path:
        """Snapshot of the deployed mappings, used to diff a rebuild."""
        return self.artifacts_dir / "project_mappings.previous.csv"

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton. Call ``get_settings.cache_clear()`` in
    tests that need to re-read the environment."""
    return Settings()
