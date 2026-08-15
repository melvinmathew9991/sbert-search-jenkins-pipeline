"""Query-time search service. Replaces the original ``src/query_search.py``.

The original module was a set of free functions plus module-level state: it
opened a Mongo connection and built the abbreviation map *at import time*.
Here the loaded artifacts live in a :class:`SearchService` that is constructed
explicitly, so importing the module is free of side effects and the service can
be built from fakes in a test.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from sbert_search.config import Settings, get_settings
from sbert_search.data.assembly import build_abbreviation_map
from sbert_search.data.sources import build_data_source
from sbert_search.embeddings.backends import Embedder, build_embedder
from sbert_search.index.vector_index import IndexIntegrityError, Manifest, VectorIndex, load_index
from sbert_search.text.preprocess import TextNormalizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResult:
    """One hit. ``rank`` is 1-based and reflects the index's own ordering."""

    rank: int
    title: str
    score: float


class SearchService:
    """Owns the loaded index, mappings, embedder and normaliser."""

    def __init__(
        self,
        index: VectorIndex,
        titles: list[str],
        embedder: Embedder,
        normalizer: TextNormalizer,
        *,
        manifest: Manifest | None = None,
        min_score: float = 0.0,
    ) -> None:
        if index.size != len(titles):
            raise IndexIntegrityError(
                f"index holds {index.size} vectors but {len(titles)} titles were supplied"
            )
        self._index = index
        self._titles = titles
        self._embedder = embedder
        self._normalizer = normalizer
        self.manifest = manifest
        self.min_score = min_score

    @property
    def size(self) -> int:
        return len(self._titles)

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        """Return up to ``top_k`` hits, ordered most relevant first.

        Ranking is preserved end to end. The original implementation collected
        the FAISS ids and passed them through ``np.unique()``, which sorts
        ascending by id - so results came back in corpus order, not relevance
        order, and the scores were discarded.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        processed = self._normalizer.normalize(query)
        if not processed.strip():
            # Everything was stopwords or punctuation; there is nothing to match.
            return []

        vector = self._embedder.encode([processed])
        hits = self._index.search(vector, top_k)

        results: list[SearchResult] = []
        seen: set[str] = set()
        for hit in hits:
            if hit.score < self.min_score:
                continue
            if not 0 <= hit.position < len(self._titles):
                logger.warning("index returned out-of-range position %d", hit.position)
                continue
            title = self._titles[hit.position]
            if title in seen:  # stable dedupe, keeps the best-ranked occurrence
                continue
            seen.add(title)
            results.append(SearchResult(rank=len(results) + 1, title=title, score=hit.score))
        return results

    def search_frame(self, query: str, top_k: int = 3) -> pd.DataFrame:
        """Search results as a DataFrame, for the UI and for validation."""
        results = self.search(query, top_k)
        if not results:
            return pd.DataFrame(columns=["rank", "title", "score"])
        return pd.DataFrame([{"rank": r.rank, "title": r.title, "score": r.score} for r in results])


def load_search_service(settings: Settings | None = None) -> SearchService:
    """Construct the service from the artifacts on disk.

    Raises :class:`IndexIntegrityError` if the index and the mappings do not
    come from the same build.
    """
    settings = settings or get_settings()

    mappings_path: Path = settings.mappings_path
    if not mappings_path.exists():
        raise IndexIntegrityError(
            f"no mappings at {mappings_path}. Build the index first: sbert-search build"
        )
    titles = pd.read_csv(mappings_path)["title"].astype(str).tolist()

    index, manifest = load_index(settings.index_path, settings.manifest_path, titles)

    embedder = build_embedder(settings)
    if manifest.embedding_model != embedder.name:
        raise IndexIntegrityError(
            f"index was built with {manifest.embedding_model!r} but the current "
            f"configuration uses {embedder.name!r}. Querying across models returns "
            "meaningless results - rebuild the index or restore the old model."
        )
    if manifest.text_backend != settings.text_backend:
        raise IndexIntegrityError(
            f"index was built with the {manifest.text_backend!r} text backend but "
            f"SEARCH_TEXT_BACKEND is {settings.text_backend!r}. Documents and queries "
            "must be normalised identically."
        )

    source = build_data_source(settings)
    normalizer = TextNormalizer(backend=settings.text_backend, spacy_model=settings.spacy_model)
    abbreviation_map = build_abbreviation_map(source.get_abbreviations(), normalizer)

    return SearchService(
        index=index,
        titles=titles,
        embedder=embedder,
        normalizer=normalizer.with_abbreviations(abbreviation_map),
        manifest=manifest,
        min_score=settings.min_score,
    )
