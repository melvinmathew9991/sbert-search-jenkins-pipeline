"""Request and response models.

These are the service's public contract. They are declared separately from the
internal dataclasses in ``pipeline.search`` on purpose: renaming an internal
field should not silently change the JSON every client depends on.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class SearchHitOut(BaseModel):
    rank: int = Field(description="1-based position, most relevant first")
    title: str
    score: float = Field(description="cosine similarity in [-1, 1]")


class SearchResponse(BaseModel):
    query: str = Field(description="the query exactly as received")
    count: int
    results: list[SearchHitOut]


class IndexInfo(BaseModel):
    """What the loaded index is, so a client can detect a change under it."""

    projects: int
    embedding_model: str | None = None
    dimension: int | None = None
    text_backend: str | None = None
    index_backend: str | None = None
    built_at: str | None = None


class Health(BaseModel):
    status: str


class Readiness(BaseModel):
    ready: bool
    detail: str | None = None
