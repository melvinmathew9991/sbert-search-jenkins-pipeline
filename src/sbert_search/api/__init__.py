"""FastAPI service exposing the search index over HTTP."""

from sbert_search.api.app import create_app

__all__ = ["create_app"]
