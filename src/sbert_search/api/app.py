"""The search service as an HTTP API.

Why this layer exists. The Streamlit app used to load the index into its own
process, which meant serving could only be exercised through a browser: there
was no way to assert that a query returns the right JSON without driving the
UI, and every UI replica held a duplicate copy of the index in memory. Putting
the index behind FastAPI makes serving testable on its own and gives the
container something to health-check that is not a Streamlit internal endpoint.

Liveness and readiness are deliberately separate. ``/health`` answers "is the
process up", which is true the moment the app starts. ``/ready`` answers "can
this instance serve a query", which is false while the index is missing,
mid-rebuild or inconsistent with its manifest. An orchestrator that conflates
the two will route traffic at an instance that cannot answer.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from sbert_search.api.schemas import (
    Health,
    IndexInfo,
    Readiness,
    SearchHitOut,
    SearchResponse,
)
from sbert_search.config import Settings, get_settings
from sbert_search.index.vector_index import IndexIntegrityError
from sbert_search.pipeline.search import SearchService, load_search_service

logger = logging.getLogger(__name__)

MAX_QUERY_LENGTH = 512
MAX_TOP_K = 50


class _State:
    """Holds the loaded service, or the reason it could not be loaded.

    A load failure must not kill the process: the index is rebuilt by a
    separate Jenkins job, so an instance that starts before the first build
    should come up, report itself unready, and recover when the artifacts
    appear - rather than crash-loop.
    """

    def __init__(self) -> None:
        self.service: SearchService | None = None
        self.error: str | None = None

    def load(self, settings: Settings) -> None:
        try:
            self.service = load_search_service(settings)
            self.error = None
            logger.info("Search index loaded: %d projects", self.service.size)
        except (IndexIntegrityError, FileNotFoundError, OSError) as exc:
            self.service = None
            self.error = f"{type(exc).__name__}: {exc}"
            logger.warning("Search index unavailable: %s", self.error)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the ASGI app. Injectable settings keep the tests offline."""
    resolved = settings or get_settings()
    state = _State()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state.load(resolved)
        yield

    app = FastAPI(
        title="SBERT Project Search",
        version="1.0.0",
        summary="Semantic search over a catalogue of data-science projects.",
        lifespan=lifespan,
    )
    app.state.search = state

    def _require_service() -> SearchService:
        if state.service is None:
            # 503, not 500: the request is fine, this instance just cannot
            # serve it yet. The distinction is what lets a load balancer retry.
            raise HTTPException(status_code=503, detail=state.error or "index not loaded")
        return state.service

    @app.get("/health", response_model=Health, tags=["ops"])
    def health() -> Health:
        """Liveness: the process is running. Says nothing about the index."""
        return Health(status="ok")

    @app.get("/ready", response_model=Readiness, tags=["ops"])
    def ready() -> Any:
        """Readiness: an index is loaded and consistent with its manifest."""
        if state.service is None:
            return JSONResponse(
                status_code=503,
                content=Readiness(ready=False, detail=state.error).model_dump(),
            )
        return Readiness(ready=True, detail=f"{state.service.size} projects indexed")

    @app.post("/reload", response_model=Readiness, tags=["ops"])
    def reload_index() -> Any:
        """Re-read the artifacts after a rebuild, without a restart.

        The build job writes a new index beside the running service; this is
        how that instance picks it up.
        """
        state.load(resolved)
        return ready()

    @app.get("/index-info", response_model=IndexInfo, tags=["ops"])
    def index_info() -> IndexInfo:
        service = _require_service()
        manifest = service.manifest
        if manifest is None:
            return IndexInfo(projects=service.size)
        return IndexInfo(
            projects=service.size,
            embedding_model=manifest.embedding_model,
            dimension=manifest.dimension,
            text_backend=manifest.text_backend,
            index_backend=manifest.backend,
            built_at=manifest.built_at,
        )

    @app.get("/search", response_model=SearchResponse, tags=["search"])
    def search(
        q: str = Query(min_length=1, max_length=MAX_QUERY_LENGTH, description="free-text query"),
        top_k: int = Query(
            default=0, ge=0, le=MAX_TOP_K, description="0 uses the configured default"
        ),
    ) -> SearchResponse:
        """Rank projects against ``q``.

        An empty result set is a 200 with ``count: 0``, not a 404: "nothing
        matched" is a successful search, and a client should not have to treat
        it as an error to render "no results".
        """
        service = _require_service()
        effective = top_k or resolved.num_search_results
        results = service.search(q, effective)
        return SearchResponse(
            query=q,
            count=len(results),
            results=[SearchHitOut(rank=r.rank, title=r.title, score=r.score) for r in results],
        )

    return app
