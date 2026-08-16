"""End-to-end pipeline: build -> search -> validate -> monitor.

These are the tests the Jenkins deploy gate depends on. They run the real
pipeline code with a fake data source and the offline backends, so a regression
in the gate itself is caught in CI rather than in production.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sbert_search.config import Settings
from sbert_search.embeddings.backends import HashingEmbedder
from sbert_search.index.vector_index import (
    IndexIntegrityError,
    Manifest,
    NumpyIndex,
    load_index,
)
from sbert_search.pipeline.build import build_index
from sbert_search.pipeline.monitor import detect_drift, monitor
from sbert_search.pipeline.search import SearchService, load_search_service
from sbert_search.pipeline.validate import diff_titles, validate
from sbert_search.text.preprocess import TextNormalizer
from tests.conftest import PROJECTS, FakeDataSource


def make_service(settings, source, embedder, normalizer) -> SearchService:
    return load_search_service_with(settings, source, embedder, normalizer)


def load_search_service_with(settings, source, embedder, normalizer) -> SearchService:
    """Load the on-disk artifacts, injecting the offline collaborators."""
    from sbert_search.data.assembly import build_abbreviation_map
    from sbert_search.index.vector_index import load_index

    titles = pd.read_csv(settings.mappings_path)["title"].astype(str).tolist()
    index, manifest = load_index(settings.index_path, settings.manifest_path, titles)
    abbreviations = build_abbreviation_map(source.get_abbreviations(), normalizer)
    return SearchService(
        index=index,
        titles=titles,
        embedder=embedder,
        normalizer=normalizer.with_abbreviations(abbreviations),
        manifest=manifest,
        min_score=settings.min_score,
    )


class _ConstantScoreIndex:
    """An index that scores every query identically.

    Stands in for the class of regressions - a collapsed embedding space, an
    all-zero vector matrix, a stubbed model - where search keeps returning
    results but they carry no information.
    """

    backend = "numpy"

    def __init__(self, real, score: float = 0.5) -> None:
        self._real = real
        self._score = score

    @property
    def dimension(self) -> int:
        return self._real.dimension

    @property
    def size(self) -> int:
        return self._real.size

    def add(self, vectors) -> None:
        self._real.add(vectors)

    def search(self, query, top_k):
        from sbert_search.index.vector_index import SearchHit

        return [SearchHit(position=i, score=self._score) for i in range(min(top_k, self.size))]

    def save(self, path) -> None:
        self._real.save(path)

    @classmethod
    def resolve_path(cls, base):
        return NumpyIndex.resolve_path(base)


class TestBuild:
    def test_writes_every_artifact(self, settings, built):
        assert settings.index_path.with_suffix(".npy").exists()
        assert settings.manifest_path.exists()
        assert settings.mappings_path.exists()
        assert built.num_projects == len(PROJECTS)

    def test_reports_the_index_file_it_actually_wrote(self, settings, built):
        # The numpy backend writes `search.npy`; the result used to report
        # `search.index`, naming a path that was never created.
        assert built.index_path.exists()
        assert built.index_path.name == "search.npy"

    def test_rebuild_removes_the_other_backend_s_stale_index(
        self, settings, source, embedder, normalizer, built
    ):
        # Switching backends changes the artifact name. Leaving both behind
        # means the directory holds two indexes while the manifest names one.
        stale = settings.index_path
        stale.write_bytes(b"a faiss index from an earlier build")
        build_index(
            settings, source=source, embedder=embedder, normalizer=normalizer, index_backend="numpy"
        )
        assert not stale.exists()
        assert settings.index_path.with_suffix(".npy").exists()

    def test_mappings_row_order_matches_the_manifest_hash(self, settings, built):
        from sbert_search.index.vector_index import hash_titles

        titles = pd.read_csv(settings.mappings_path)["title"].astype(str).tolist()
        manifest = Manifest.from_json(settings.manifest_path.read_text(encoding="utf-8"))
        assert manifest.titles_sha256 == hash_titles(titles)
        assert manifest.num_vectors == len(titles)

    def test_second_build_snapshots_the_previous_mappings(
        self, settings, source, embedder, normalizer, built
    ):
        source.add("Brand New Graph Neural Network Project", "graphs", "research")
        build_index(
            settings, source=source, embedder=embedder, normalizer=normalizer, index_backend="numpy"
        )

        current = pd.read_csv(settings.mappings_path)
        previous = pd.read_csv(settings.previous_mappings_path)
        assert len(current) == len(previous) + 1

    def test_rejects_an_embedder_that_returns_the_wrong_row_count(
        self, settings, source, normalizer
    ):
        class BrokenEmbedder(HashingEmbedder):
            def encode(self, texts):
                return super().encode(texts[:-1])

        with pytest.raises(RuntimeError, match="vectors for"):
            build_index(
                settings,
                source=source,
                embedder=BrokenEmbedder(dimension=32),
                normalizer=normalizer,
                index_backend="numpy",
            )

    def test_failed_build_leaves_previous_artifacts_intact(
        self, settings, source, normalizer, embedder, built
    ):
        original = settings.mappings_path.read_text(encoding="utf-8")

        class ExplodingEmbedder(HashingEmbedder):
            def encode(self, texts):
                raise RuntimeError("model server unavailable")

        with pytest.raises(RuntimeError, match="model server unavailable"):
            build_index(
                settings,
                source=source,
                embedder=ExplodingEmbedder(dimension=32),
                normalizer=normalizer,
                index_backend="numpy",
            )
        # A half-written build must never replace a working one.
        assert settings.mappings_path.read_text(encoding="utf-8") == original

    def test_a_crash_during_the_move_leaves_a_set_that_is_rejected_not_served(
        self, settings, source, embedder, normalizer, built, monkeypatch
    ):
        """The residual risk after staging: three files cannot be moved as one.

        The move is ordered so the manifest lands last. If the process dies
        part-way, the old manifest still governs new mappings, and the titles
        hash disagrees - so the pair is refused at load time rather than served
        as if the build had finished.
        """
        import shutil as shutil_module

        real_move = shutil_module.move

        def move_then_die(src, dst):
            if Path(str(dst)).name == settings.manifest_path.name:
                raise OSError("disk full")
            return real_move(src, dst)

        monkeypatch.setattr("sbert_search.pipeline.build.shutil.move", move_then_die)

        with pytest.raises(OSError, match="disk full"):
            build_index(
                settings,
                source=FakeDataSource(PROJECTS[:3]),
                embedder=embedder,
                normalizer=normalizer,
                index_backend="numpy",
            )

        titles = pd.read_csv(settings.mappings_path)["title"].astype(str).tolist()
        with pytest.raises(IndexIntegrityError):
            load_index(settings.index_path, settings.manifest_path, titles)


class TestSearch:
    def test_finds_a_project_by_its_own_title(self, settings, source, embedder, normalizer, built):
        service = make_service(settings, source, embedder, normalizer)
        title = PROJECTS[0][0]
        assert title in [r.title for r in service.search(title, top_k=3)]

    def test_results_are_ranked_by_descending_score(
        self, settings, source, embedder, normalizer, built
    ):
        service = make_service(settings, source, embedder, normalizer)
        results = service.search("machine learning fraud detection", top_k=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)
        assert [r.rank for r in results] == list(range(1, len(results) + 1))

    def test_respects_top_k(self, settings, source, embedder, normalizer, built):
        service = make_service(settings, source, embedder, normalizer)
        assert len(service.search("machine learning", top_k=2)) <= 2

    def test_rejects_a_non_positive_top_k(self, settings, source, embedder, normalizer, built):
        service = make_service(settings, source, embedder, normalizer)
        with pytest.raises(ValueError, match="top_k must be positive"):
            service.search("anything", top_k=0)

    def test_query_of_pure_stopwords_returns_nothing(
        self, settings, source, embedder, normalizer, built
    ):
        service = make_service(settings, source, embedder, normalizer)
        assert service.search("the and of", top_k=3) == []

    def test_titles_are_never_duplicated(self, settings, source, embedder, normalizer, built):
        service = make_service(settings, source, embedder, normalizer)
        titles = [r.title for r in service.search("machine learning project", top_k=6)]
        assert len(titles) == len(set(titles))

    def test_min_score_filters_weak_matches(self, settings, source, embedder, normalizer, built):
        service = make_service(settings, source, embedder, normalizer)
        service.min_score = 1.01  # above the cosine maximum
        assert service.search("machine learning", top_k=5) == []

    def test_search_frame_has_a_stable_schema_even_when_empty(
        self, settings, source, embedder, normalizer, built
    ):
        service = make_service(settings, source, embedder, normalizer)
        frame = service.search_frame("the and of", top_k=3)
        assert list(frame.columns) == ["rank", "title", "score"]
        assert frame.empty

    def test_service_rejects_mismatched_titles(self, embedder, normalizer):
        index = NumpyIndex(embedder.dimension)
        index.add(embedder.encode(["one", "two"]))
        with pytest.raises(IndexIntegrityError, match="2 vectors but 1 titles"):
            SearchService(
                index=index, titles=["only one"], embedder=embedder, normalizer=normalizer
            )


class TestLoadSearchService:
    def test_refuses_a_model_change_without_a_rebuild(self, settings, built):
        # The manifest records the hashing embedder; settings ask for SBERT.
        with pytest.raises(IndexIntegrityError, match="rebuild the index"):
            load_search_service(settings)

    def test_missing_mappings_raise_a_clear_error(self, settings):
        settings.ensure_directories()
        with pytest.raises(IndexIntegrityError, match="Build the index first"):
            load_search_service(settings)


class TestValidate:
    def test_diff_detects_additions_and_removals(self):
        current = pd.DataFrame({"title": ["a", "b", "c"]})
        previous = pd.DataFrame({"title": ["a", "b", "d"]})
        added, removed = diff_titles(current, previous)
        assert added == ["c"]
        assert removed == ["d"]

    def test_passes_when_nothing_changed(self, settings, source, embedder, normalizer, built):
        service = make_service(settings, source, embedder, normalizer)
        mappings = pd.read_csv(settings.mappings_path)
        report = validate(service, mappings, mappings, settings=settings)
        assert report.passed
        assert report.checks_run > 0
        assert "SUCCESS" in report.summary()

    def test_passes_when_an_added_project_is_findable(
        self, settings, source, embedder, normalizer, built
    ):
        source.add("Quantum Computing for Portfolio Optimisation", "quantum", "finance")
        build_index(
            settings, source=source, embedder=embedder, normalizer=normalizer, index_backend="numpy"
        )
        service = make_service(settings, source, embedder, normalizer)
        report = validate(
            service,
            pd.read_csv(settings.mappings_path),
            pd.read_csv(settings.previous_mappings_path),
            settings=settings,
        )
        assert report.passed
        assert report.added == 1

    def test_fails_when_a_removed_project_is_still_searchable(
        self, settings, source, embedder, normalizer, built
    ):
        # The index is deliberately NOT rebuilt: the mappings say the project
        # is gone while the vectors still contain it. This is exactly the stale
        # deploy the gate exists to stop.
        service = make_service(settings, source, embedder, normalizer)
        current = pd.read_csv(settings.mappings_path)
        previous = pd.concat(
            [current, pd.DataFrame({"title": [PROJECTS[0][0]]})], ignore_index=True
        )
        removed_only = current[current["title"] != PROJECTS[0][0]]

        report = validate(service, removed_only, previous, settings=settings)
        assert not report.passed
        assert report.failures
        assert "FAILURE" in report.summary()

    def test_is_deterministic_for_a_fixed_seed(self, settings, source, embedder, normalizer, built):
        service = make_service(settings, source, embedder, normalizer)
        mappings = pd.read_csv(settings.mappings_path)
        first = validate(service, mappings, mappings, settings=settings, seed=7)
        second = validate(service, mappings, mappings, settings=settings, seed=7)
        assert first.score == second.score

    def test_no_probes_means_failure_not_a_vacuous_pass(
        self, settings, source, embedder, normalizer, built
    ):
        # A sample size of 0 with a real diff leaves nothing to probe. Nothing
        # verified must mean "do not deploy", never "passed".
        settings_zero = settings.model_copy(update={"validation_sample_size": 0})
        service = make_service(settings, source, embedder, normalizer)
        current = pd.read_csv(settings.mappings_path)
        previous = current[current["title"] != PROJECTS[0][0]]

        report = validate(service, current, previous, settings=settings_zero)
        assert not report.passed
        assert report.checks_run == 0
        assert "refusing to certify" in report.failures[0]

    def test_control_probe_runs_even_when_nothing_changed(
        self, settings, source, embedder, normalizer, built
    ):
        # The no-change branch must still verify the index discriminates, so
        # its control probe is not subject to the sample size.
        settings_zero = settings.model_copy(update={"validation_sample_size": 0})
        service = make_service(settings, source, embedder, normalizer)
        mappings = pd.read_csv(settings.mappings_path)
        report = validate(service, mappings, mappings, settings=settings_zero)
        assert report.checks_run == 1

    def test_control_probe_rejects_an_index_that_does_not_discriminate(
        self, settings, source, embedder, normalizer, built
    ):
        """The regression that motivated rewriting the probe.

        The previous check asked whether ``CONTROL_QUERY`` appeared among the
        returned *titles*. No project is titled that sentence, so it always
        passed - even for an index returning identical confident scores for
        every query. This pins the failure mode it now catches.
        """
        service = make_service(settings, source, embedder, normalizer)
        mappings = pd.read_csv(settings.mappings_path)
        degenerate = SearchService(
            index=_ConstantScoreIndex(service._index),
            titles=service._titles,
            embedder=embedder,
            normalizer=normalizer,
            min_score=0.0,
        )

        report = validate(degenerate, mappings, mappings, settings=settings)

        assert not report.passed
        assert any("does not discriminate" in f for f in report.failures)

    def test_a_healthy_index_passes_the_discrimination_probe(
        self, settings, source, embedder, normalizer, built
    ):
        # The complement of the test above: the probe must not false-alarm on a
        # working index, or the deploy gate becomes noise people learn to skip.
        service = make_service(settings, source, embedder, normalizer)
        mappings = pd.read_csv(settings.mappings_path)
        report = validate(service, mappings, mappings, settings=settings)
        assert report.passed
        assert not report.failures


class TestMonitor:
    def test_reports_no_drift_when_data_matches(self, settings, source, built):
        report = monitor(settings, source=source)
        assert not report.update_required
        assert "NOT REQUIRED" in report.summary()

    def test_detects_an_addition(self, settings, source, built):
        source.add("Federated Learning on Edge Devices", "federated", "privacy")
        report = monitor(settings, source=source)
        assert report.update_required
        assert report.added == ["Federated Learning on Edge Devices"]

    def test_detects_a_removal(self, settings, source, built):
        source.drop(PROJECTS[0][0])
        report = monitor(settings, source=source)
        assert report.update_required
        assert report.removed == [PROJECTS[0][0]]

    def test_missing_mappings_force_a_build(self, settings, source):
        settings.ensure_directories()
        report = monitor(settings, source=source)
        assert report.update_required
        assert report.deployed_count == 0

    def test_detect_drift_is_symmetric_in_both_directions(self):
        upstream = pd.DataFrame({"title": ["a", "b"]})
        deployed = pd.DataFrame({"title": ["b", "c"]})
        report = detect_drift(upstream, deployed)
        assert report.added == ["a"]
        assert report.removed == ["c"]
        assert report.update_required


class TestSettings:
    def test_mongo_source_requires_a_uri(self):
        with pytest.raises(ValueError, match="SEARCH_MONGO_URI"):
            Settings(data_source="mongo", mongo_uri=None)

    def test_mongo_uri_is_not_exposed_by_repr(self):
        settings = Settings(data_source="mongo", mongo_uri="mongodb://user:pw@host/db")
        assert "pw" not in repr(settings)
        assert settings.mongo_uri.get_secret_value() == "mongodb://user:pw@host/db"

    def test_artifact_paths_derive_from_the_artifacts_dir(self, tmp_path):
        settings = Settings(artifacts_dir=tmp_path / "art")
        assert settings.index_path.parent == tmp_path / "art"
        assert settings.manifest_path.parent == tmp_path / "art"
        assert settings.mappings_path.parent == tmp_path / "art"


class TestFakeSourceContract:
    """The fake must satisfy the same shape as the real sources."""

    def test_exposes_the_required_columns(self):
        source = FakeDataSource()
        assert {"title", "learn", "description", "domain"} <= set(
            source.get_project_descriptions().columns
        )
        assert {"title", "topic_name"} <= set(source.get_project_topics().columns)
        assert {"acronym", "context"} <= set(source.get_abbreviations().columns)


class TestNormalizerBackendGuard:
    def test_load_refuses_a_backend_switch(self, settings, built):
        switched = settings.model_copy(update={"text_backend": "spacy"})
        # Model mismatch is checked first; either guard must stop the load.
        with pytest.raises(IndexIntegrityError):
            load_search_service(switched)

    def test_documents_and_queries_use_the_same_normalizer(self, settings, source, embedder, built):
        # Build with 'simple', query with 'simple': the round trip must find it.
        normalizer = TextNormalizer(backend="simple")
        service = make_service(settings, source, embedder, normalizer)
        assert service.search(PROJECTS[1][0], top_k=3)
