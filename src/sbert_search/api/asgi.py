"""ASGI entry point: ``uvicorn sbert_search.api.asgi:app``.

Kept separate from :mod:`sbert_search.api.app` so that importing the factory in
a test does not construct an application bound to process-wide settings.
"""

from __future__ import annotations

from sbert_search.api.app import create_app

app = create_app()
