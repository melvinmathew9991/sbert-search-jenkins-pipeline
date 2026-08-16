"""Build the search index. Replaces the original ``engine.py``.

Behavioural differences that matter:

* Artifacts are written atomically to a temp directory and moved into place
  only once all of them exist, so a crash halfway through can never leave a
  fresh index paired with stale mappings.
* The previous mappings are snapshotted first, which is what the deploy gate
  diffs against. The original relied on the Jenkins job copying files into a
  ``temp_ml/`` directory before checkout - logic that lived in shell, not in
  code, and was untestable.
* Failures raise. The original wrapped everything in ``except: sys.exit(-1)``,
  which made every distinct failure look identical in the build log.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from sbert_search.config import Settings, get_settings
from sbert_search.data.assembly import assemble_corpus, build_abbreviation_map
from sbert_search.data.sources import ProjectDataSource, build_data_source
from sbert_search.embeddings.backends import Embedder, build_embedder
from sbert_search.index.vector_index import build_manifest, create_index
from sbert_search.text.preprocess import TextNormalizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BuildResult:
    num_projects: int
    dimension: int
    embedding_model: str
    index_backend: str
    index_path: Path
    mappings_path: Path


def build_index(
    settings: Settings | None = None,
    *,
    source: ProjectDataSource | None = None,
    embedder: Embedder | None = None,
    normalizer: TextNormalizer | None = None,
    index_backend: str = "auto",
) -> BuildResult:
    """Assemble the corpus, embed it and write the index plus its manifest.

    Every collaborator is injectable so the whole pipeline can be tested with a
    fake source and a hashing embedder, with no model download and no database.
    """
    settings = settings or get_settings()
    settings.ensure_directories()

    source = source or build_data_source(settings)
    embedder = embedder or build_embedder(settings)
    normalizer = normalizer or TextNormalizer(
        backend=settings.text_backend, spacy_model=settings.spacy_model
    )

    logger.info("Loading source data (%s)", settings.data_source)
    descriptions = source.get_project_descriptions()
    topics = source.get_project_topics()
    abbreviations = source.get_abbreviations()

    corpus = assemble_corpus(descriptions, topics)
    logger.info("Assembled corpus: %d projects", len(corpus))

    abbreviation_map = build_abbreviation_map(abbreviations, normalizer)
    logger.info("Loaded %d abbreviations", len(abbreviation_map))

    document_normalizer = normalizer.with_abbreviations(abbreviation_map)
    processed = document_normalizer.normalize_many(corpus["text"].tolist())

    logger.info("Encoding %d documents with %s", len(processed), embedder.name)
    vectors = embedder.encode(processed)
    if vectors.shape[0] != len(corpus):
        raise RuntimeError(
            f"embedder returned {vectors.shape[0]} vectors for {len(corpus)} documents"
        )

    index = create_index(vectors.shape[1], backend=index_backend)
    index.add(vectors)

    titles = corpus["title"].tolist()
    manifest = build_manifest(
        embedding_model=embedder.name,
        dimension=vectors.shape[1],
        titles=titles,
        normalized=settings.normalize_embeddings,
        text_backend=normalizer.backend,
        backend=index.backend,
    )

    _snapshot_previous_mappings(settings)
    _write_artifacts(settings, index, manifest, corpus)

    logger.info(
        "Index built: %d vectors, dim=%d, backend=%s", index.size, index.dimension, index.backend
    )
    return BuildResult(
        num_projects=len(corpus),
        dimension=vectors.shape[1],
        embedding_model=embedder.name,
        index_backend=index.backend,
        # The resolved path, not settings.index_path: the numpy backend writes
        # `search.npy`, so reporting `search.index` named a file that was never
        # created and sent anyone verifying the build to a missing path.
        index_path=type(index).resolve_path(settings.index_path),
        mappings_path=settings.mappings_path,
    )


def _snapshot_previous_mappings(settings: Settings) -> None:
    """Preserve the currently deployed mappings so the rebuild can be diffed."""
    if settings.mappings_path.exists():
        shutil.copy2(settings.mappings_path, settings.previous_mappings_path)
        logger.info("Snapshotted previous mappings to %s", settings.previous_mappings_path)
    else:
        logger.info("No existing mappings to snapshot - treating this as a first build")


def _write_artifacts(settings: Settings, index, manifest, corpus: pd.DataFrame) -> None:
    """Stage every artifact, then move them into place.

    The move loop is ordered deliberately: the manifest goes **last**. Every
    reader reaches the index through the manifest, so until the manifest names
    the new build the old one stays authoritative, and a crash part-way through
    leaves a set that ``load_index`` rejects rather than one it silently
    mis-serves. This is failure-atomic, not atomic - POSIX gives no way to move
    three files as one operation.
    """
    with tempfile.TemporaryDirectory(dir=settings.artifacts_dir) as staging_dir:
        staging = Path(staging_dir)
        staged_index = staging / settings.index_path.name
        index.save(staged_index)
        (staging / settings.manifest_path.name).write_text(manifest.to_json(), encoding="utf-8")
        corpus.loc[:, ["title"]].to_csv(staging / settings.mappings_path.name, index=False)

        manifest_name = settings.manifest_path.name
        staged_files = sorted(staging.iterdir(), key=lambda p: p.name == manifest_name)
        for staged in staged_files:
            shutil.move(str(staged), str(settings.artifacts_dir / staged.name))

    _remove_stale_index(settings, index)


def _remove_stale_index(settings: Settings, index) -> None:
    """Delete the other backend's index file if a previous build left one.

    Switching backends changes the artifact name (``search.index`` for faiss,
    ``search.npy`` for numpy). Leaving the old file behind means the directory
    holds two indexes while the manifest names one, which is exactly the
    ambiguity the manifest exists to remove.
    """
    from sbert_search.index.vector_index import FaissIndex, NumpyIndex

    keep = type(index).resolve_path(settings.index_path)
    for candidate in {
        FaissIndex.resolve_path(settings.index_path),
        NumpyIndex.resolve_path(settings.index_path),
    }:
        if candidate != keep and candidate.exists():
            candidate.unlink()
            logger.info("Removed stale index from a previous backend: %s", candidate)
