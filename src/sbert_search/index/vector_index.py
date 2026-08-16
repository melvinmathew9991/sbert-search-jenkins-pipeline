"""Vector index with a manifest that binds it to the data it was built from.

The original layout stored ``output/search.index`` and
``data/project_mappings.csv`` as two independent files. Nothing detected the
case where one was rebuilt and the other was not, and a stale pairing silently
returns the wrong titles for every query - the worst kind of failure, because
the service stays up and looks healthy.

Here a :class:`Manifest` records the row count, the embedding model, the vector
dimension and a hash of the titles. :func:`load_index` refuses to pair an index
with mappings it was not built from.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np

MANIFEST_VERSION = 1


class IndexIntegrityError(RuntimeError):
    """The index, the mappings and the manifest do not describe the same build."""


def hash_titles(titles: list[str]) -> str:
    """Order-sensitive digest of the titles backing the index."""
    digest = hashlib.sha256()
    for title in titles:
        digest.update(title.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


@dataclass(frozen=True)
class Manifest:
    version: int
    built_at: str
    embedding_model: str
    dimension: int
    num_vectors: int
    normalized: bool
    text_backend: str
    titles_sha256: str
    backend: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> Manifest:
        """Parse a manifest, or explain why it cannot be parsed.

        A truncated or hand-edited manifest is an integrity problem like any
        other, so it surfaces as :class:`IndexIntegrityError` with a rebuild
        instruction rather than as a raw ``JSONDecodeError`` or ``TypeError``
        from the dataclass constructor.
        """
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise IndexIntegrityError(
                f"the manifest is not valid JSON ({exc}). Rebuild the index: sbert-search build"
            ) from exc
        if not isinstance(data, dict):
            raise IndexIntegrityError(
                f"the manifest must be a JSON object, got {type(data).__name__}. "
                "Rebuild the index: sbert-search build"
            )
        known = set(cls.__dataclass_fields__)
        missing = sorted(known - data.keys())
        if missing:
            raise IndexIntegrityError(
                f"the manifest is missing required field(s): {', '.join(missing)}. "
                "Rebuild the index: sbert-search build"
            )
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class SearchHit:
    position: int
    score: float


class VectorIndex(Protocol):
    """Exact inner-product search over unit-length vectors."""

    backend: str

    @property
    def dimension(self) -> int: ...

    @property
    def size(self) -> int: ...

    def add(self, vectors: np.ndarray) -> None: ...

    def search(self, query: np.ndarray, top_k: int) -> list[SearchHit]: ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def resolve_path(cls, base: Path) -> Path:
        """The file this backend actually writes for the configured base path."""
        ...


class NumpyIndex:
    """Brute-force index backed by a single matrix multiplication.

    Exact, dependency-free and fast enough for a corpus of this size (a few
    thousand rows). It is the fallback when faiss is unavailable and the
    reference implementation the faiss backend is tested against.
    """

    backend = "numpy"

    def __init__(self, dimension: int) -> None:
        self._dimension = dimension
        self._vectors = np.empty((0, dimension), dtype=np.float32)

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def size(self) -> int:
        return int(self._vectors.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        vectors = _as_matrix(vectors, self._dimension)
        self._vectors = np.vstack([self._vectors, vectors])

    def search(self, query: np.ndarray, top_k: int) -> list[SearchHit]:
        if self.size == 0:
            return []
        query = _as_matrix(query, self._dimension)[0]
        scores = self._vectors @ query
        k = min(top_k, self.size)
        # argpartition finds the top-k cheaply; then sort just those k.
        candidates = np.argpartition(-scores, k - 1)[:k]
        ordered = candidates[np.argsort(-scores[candidates], kind="stable")]
        return [SearchHit(position=int(i), score=float(scores[i])) for i in ordered]

    @classmethod
    def resolve_path(cls, base: Path) -> Path:
        """``np.save`` appends ``.npy`` unless the name already ends in it, so
        the numpy backend's real artifact is ``search.npy``, not
        ``search.index``. Callers must resolve rather than assume."""
        return base.with_suffix(".npy")

    def save(self, path: Path) -> None:
        np.save(self.resolve_path(path), self._vectors)

    @classmethod
    def load(cls, path: Path, dimension: int) -> NumpyIndex:
        vectors = np.load(cls.resolve_path(path))
        index = cls(dimension)
        index.add(vectors)
        return index


class FaissIndex:
    """Production index: ``IndexFlatIP`` over L2-normalised vectors = cosine."""

    backend = "faiss"

    def __init__(self, dimension: int, _index=None) -> None:
        faiss = _import_faiss()
        self._dimension = dimension
        self._index = _index if _index is not None else faiss.IndexFlatIP(dimension)

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def size(self) -> int:
        return int(self._index.ntotal)

    def add(self, vectors: np.ndarray) -> None:
        self._index.add(_as_matrix(vectors, self._dimension))

    def search(self, query: np.ndarray, top_k: int) -> list[SearchHit]:
        if self.size == 0:
            return []
        scores, positions = self._index.search(
            _as_matrix(query, self._dimension), min(top_k, self.size)
        )
        # FAISS returns results already sorted by descending score, and -1 for
        # empty slots. The original code passed these ids through np.unique(),
        # which sorts by id and therefore destroyed the ranking.
        return [
            SearchHit(position=int(pos), score=float(score))
            for pos, score in zip(positions[0], scores[0], strict=False)
            if pos != -1
        ]

    @classmethod
    def resolve_path(cls, base: Path) -> Path:
        """FAISS writes exactly the path it is given."""
        return base

    def save(self, path: Path) -> None:
        _import_faiss().write_index(self._index, str(self.resolve_path(path)))

    @classmethod
    def load(cls, path: Path, dimension: int) -> FaissIndex:
        index = _import_faiss().read_index(str(cls.resolve_path(path)))
        return cls(dimension, _index=index)


def _import_faiss():
    try:
        import faiss
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "faiss-cpu is not installed. Install the ML extra (pip install -e '.[ml]') "
            "or set SEARCH_INDEX_BACKEND=numpy for an exact, slower fallback."
        ) from exc
    return faiss


def _as_matrix(vectors: np.ndarray, dimension: int) -> np.ndarray:
    matrix = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.shape[1] != dimension:
        raise IndexIntegrityError(
            f"vector dimension mismatch: index expects {dimension}, got {matrix.shape[1]}"
        )
    return matrix


def create_index(dimension: int, backend: str = "auto") -> VectorIndex:
    """Build an empty index. ``auto`` prefers faiss and falls back to numpy."""
    if backend == "numpy":
        return NumpyIndex(dimension)
    if backend == "faiss":
        return FaissIndex(dimension)
    if backend == "auto":
        try:
            return FaissIndex(dimension)
        except RuntimeError:
            return NumpyIndex(dimension)
    raise ValueError(f"unknown index backend: {backend!r}")


def build_manifest(
    *,
    embedding_model: str,
    dimension: int,
    titles: list[str],
    normalized: bool,
    text_backend: str,
    backend: str,
) -> Manifest:
    return Manifest(
        version=MANIFEST_VERSION,
        built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        embedding_model=embedding_model,
        dimension=dimension,
        num_vectors=len(titles),
        normalized=normalized,
        text_backend=text_backend,
        titles_sha256=hash_titles(titles),
        backend=backend,
    )


def load_index(
    index_path: Path, manifest_path: Path, titles: list[str]
) -> tuple[VectorIndex, Manifest]:
    """Load an index and verify it matches ``titles``.

    Raises :class:`IndexIntegrityError` rather than serving mismatched results.
    """
    if not manifest_path.exists():
        raise IndexIntegrityError(
            f"no manifest at {manifest_path}. Rebuild with: sbert-search build"
        )
    manifest = Manifest.from_json(manifest_path.read_text(encoding="utf-8"))

    if manifest.version != MANIFEST_VERSION:
        raise IndexIntegrityError(
            f"manifest version {manifest.version} is not supported by this code "
            f"(expected {MANIFEST_VERSION}). Rebuild the index."
        )
    if manifest.num_vectors != len(titles):
        raise IndexIntegrityError(
            f"index was built over {manifest.num_vectors} projects but the mappings "
            f"file has {len(titles)}. The two are out of sync - rebuild the index."
        )
    if manifest.titles_sha256 != hash_titles(titles):
        raise IndexIntegrityError(
            "the mappings file does not match the titles the index was built from. "
            "Serving these together would return the wrong project for every query."
        )

    loader = FaissIndex if manifest.backend == "faiss" else NumpyIndex
    resolved = loader.resolve_path(index_path)
    if not resolved.exists():
        raise IndexIntegrityError(
            f"the manifest describes a {manifest.backend!r} index but {resolved} does not "
            "exist. Rebuild the index: sbert-search build"
        )
    index = loader.load(index_path, manifest.dimension)
    if index.size != manifest.num_vectors:
        raise IndexIntegrityError(
            f"index file holds {index.size} vectors, manifest claims {manifest.num_vectors}"
        )
    return index, manifest
