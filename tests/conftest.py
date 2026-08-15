"""Shared fixtures.

Everything here runs without the ML extra, without a database and without a
network call: the pipeline is exercised with a fake data source, the hashing
embedder and the numpy index. That is what makes the test stage in Jenkins a
real gate rather than a formality.
"""

from __future__ import annotations

import pandas as pd
import pytest

from sbert_search.config import Settings
from sbert_search.embeddings.backends import HashingEmbedder
from sbert_search.text.preprocess import TextNormalizer

PROJECTS = [
    ("Credit Card Fraud Detection using Machine Learning", "anomaly detection", "finance"),
    ("Time Series Forecasting of Retail Sales", "arima forecasting", "retail"),
    ("Image Classification with Convolutional Neural Networks", "computer vision", "deep learning"),
    ("Customer Churn Prediction with Logistic Regression", "classification", "marketing"),
    ("Building a Recommendation Engine with Collaborative Filtering", "recommenders", "retail"),
    ("Natural Language Processing for Sentiment Analysis", "text mining", "nlp"),
]


class FakeDataSource:
    """In-memory :class:`ProjectDataSource` with a controllable corpus."""

    def __init__(self, projects=None, abbreviations=None):
        self._projects = list(projects if projects is not None else PROJECTS)
        self._abbreviations = (
            abbreviations
            if abbreviations is not None
            else [
                ("ML", "machine learning"),
                ("NLP", "natural language processing"),
            ]
        )

    def get_project_descriptions(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "title": title,
                    "learn": f"learn about {topic}",
                    "description": f"a hands on project covering {topic} in {domain}",
                    "domain": domain,
                }
                for title, topic, domain in self._projects
            ]
        )

    def get_project_topics(self) -> pd.DataFrame:
        rows = []
        for title, topic, _ in self._projects:
            rows.append({"title": title, "topic_name": f"introduction to {topic}"})
            rows.append({"title": title, "topic_name": f"advanced {topic}"})
        return pd.DataFrame(rows)

    def get_abbreviations(self) -> pd.DataFrame:
        return pd.DataFrame(self._abbreviations, columns=["acronym", "context"])

    def drop(self, title: str) -> None:
        self._projects = [p for p in self._projects if p[0] != title]

    def add(self, title: str, topic: str, domain: str) -> None:
        self._projects.append((title, topic, domain))


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings pointed at a temp directory, with the offline backends."""
    return Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        data_source="csv",
        text_backend="simple",
        num_search_results=3,
        validation_threshold=0.5,
        validation_sample_size=5,
    )


@pytest.fixture
def source() -> FakeDataSource:
    return FakeDataSource()


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dimension=128)


@pytest.fixture
def normalizer() -> TextNormalizer:
    return TextNormalizer(backend="simple")


@pytest.fixture
def built(settings, source, embedder, normalizer):
    """A fully built index on disk, plus the collaborators that made it."""
    from sbert_search.pipeline.build import build_index

    result = build_index(
        settings,
        source=source,
        embedder=embedder,
        normalizer=normalizer,
        index_backend="numpy",
    )
    return result
