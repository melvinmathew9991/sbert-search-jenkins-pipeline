"""Vector index semantics and artifact integrity.

The ranking tests are the regression guard for the original defect: FAISS ids
were passed through ``np.unique()``, which sorts ascending and silently
reordered results by corpus position instead of relevance.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from sbert_search.embeddings.backends import l2_normalize
from sbert_search.index.vector_index import (
    IndexIntegrityError,
    Manifest,
    NumpyIndex,
    build_manifest,
    create_index,
    hash_titles,
    load_index,
)


def _manifest(titles, dimension=4, backend="numpy"):
    return build_manifest(
        embedding_model="test-model",
        dimension=dimension,
        titles=titles,
        normalized=True,
        text_backend="simple",
        backend=backend,
    )


class TestNumpyIndex:
    def test_returns_results_in_descending_score_order(self):
        index = NumpyIndex(2)
        # Deliberately inserted so the best match is the LAST row; a sort by
        # position would return them the other way round.
        index.add(np.array([[0.0, 1.0], [0.7071, 0.7071], [1.0, 0.0]], dtype=np.float32))
        hits = index.search(np.array([1.0, 0.0], dtype=np.float32), top_k=3)

        assert [h.position for h in hits] == [2, 1, 0]
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_is_capped_at_index_size(self):
        index = NumpyIndex(2)
        index.add(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
        assert len(index.search(np.array([1.0, 0.0], dtype=np.float32), top_k=99)) == 2

    def test_empty_index_returns_no_hits(self):
        assert NumpyIndex(4).search(np.ones(4, dtype=np.float32), top_k=3) == []

    def test_dimension_mismatch_is_rejected(self):
        index = NumpyIndex(4)
        with pytest.raises(IndexIntegrityError, match="dimension mismatch"):
            index.add(np.ones((2, 8), dtype=np.float32))

    def test_cosine_scores_are_bounded_for_unit_vectors(self):
        rng = np.random.default_rng(0)
        vectors = l2_normalize(rng.normal(size=(20, 8)))
        index = NumpyIndex(8)
        index.add(vectors)
        hits = index.search(vectors[3], top_k=20)
        assert all(-1.0001 <= h.score <= 1.0001 for h in hits)
        # A unit vector is its own nearest neighbour with a score of 1.
        assert hits[0].position == 3
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)

    def test_roundtrips_through_disk(self, tmp_path):
        index = NumpyIndex(3)
        vectors = l2_normalize(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))
        index.add(vectors)
        path = tmp_path / "search.index"
        index.save(path)

        restored = NumpyIndex.load(path, 3)
        assert restored.size == 2
        assert restored.search(vectors[1], top_k=1)[0].position == 1


class TestNormalization:
    def test_rows_become_unit_length(self):
        normalized = l2_normalize(np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32))
        assert np.allclose(np.linalg.norm(normalized, axis=1), 1.0)

    def test_zero_vector_does_not_produce_nan(self):
        normalized = l2_normalize(np.zeros((1, 4), dtype=np.float32))
        assert not np.isnan(normalized).any()

    def test_normalization_makes_inner_product_length_invariant(self):
        # This is the whole reason normalisation matters: without it, a long
        # document outscores a shorter, more relevant one on the same topic.
        query = np.array([1.0, 1.0], dtype=np.float32)
        short = np.array([1.0, 1.0], dtype=np.float32)  # identical direction
        long_off_topic = np.array([9.0, 0.0], dtype=np.float32)  # bigger, worse

        raw = NumpyIndex(2)
        raw.add(np.vstack([short, long_off_topic]))
        assert raw.search(query, top_k=1)[0].position == 1  # wrong answer wins

        cosine = NumpyIndex(2)
        cosine.add(l2_normalize(np.vstack([short, long_off_topic])))
        assert cosine.search(l2_normalize(query)[0], top_k=1)[0].position == 0


class TestManifestIntegrity:
    def test_hash_is_order_sensitive(self):
        assert hash_titles(["a", "b"]) != hash_titles(["b", "a"])

    def test_manifest_survives_a_json_roundtrip(self):
        from sbert_search.index.vector_index import Manifest

        original = _manifest(["a", "b"])
        assert Manifest.from_json(original.to_json()) == original

    def test_load_rejects_a_changed_title_set(self, tmp_path):
        index = NumpyIndex(4)
        index.add(np.ones((2, 4), dtype=np.float32))
        index.save(tmp_path / "search.index")
        (tmp_path / "manifest.json").write_text(_manifest(["a", "b"]).to_json(), encoding="utf-8")

        # Same row count, different titles - the failure mode that returns the
        # wrong project for every query while looking perfectly healthy.
        with pytest.raises(IndexIntegrityError, match="does not match the titles"):
            load_index(tmp_path / "search.index", tmp_path / "manifest.json", ["a", "c"])

    def test_load_rejects_a_row_count_mismatch(self, tmp_path):
        index = NumpyIndex(4)
        index.add(np.ones((2, 4), dtype=np.float32))
        index.save(tmp_path / "search.index")
        (tmp_path / "manifest.json").write_text(_manifest(["a", "b"]).to_json(), encoding="utf-8")

        with pytest.raises(IndexIntegrityError, match="out of sync"):
            load_index(tmp_path / "search.index", tmp_path / "manifest.json", ["a", "b", "c"])

    def test_load_requires_a_manifest(self, tmp_path):
        with pytest.raises(IndexIntegrityError, match="no manifest"):
            load_index(tmp_path / "search.index", tmp_path / "manifest.json", ["a"])

    def test_accepts_a_matching_build(self, tmp_path):
        index = NumpyIndex(4)
        index.add(np.ones((2, 4), dtype=np.float32))
        index.save(tmp_path / "search.index")
        (tmp_path / "manifest.json").write_text(_manifest(["a", "b"]).to_json(), encoding="utf-8")

        loaded, manifest = load_index(
            tmp_path / "search.index", tmp_path / "manifest.json", ["a", "b"]
        )
        assert loaded.size == 2
        assert manifest.num_vectors == 2


class TestCorruptManifest:
    """A damaged manifest is an integrity problem and must read like one.

    These used to escape as ``JSONDecodeError`` and ``TypeError`` from the
    dataclass constructor - accurate, but they tell an operator nothing about
    what to do next.
    """

    def test_malformed_json_is_an_integrity_error(self):
        with pytest.raises(IndexIntegrityError, match="not valid JSON"):
            Manifest.from_json("{not json")

    def test_a_missing_field_names_the_field(self):
        with pytest.raises(IndexIntegrityError, match="missing required field"):
            Manifest.from_json(json.dumps({"version": 1}))

    def test_a_json_scalar_is_rejected(self):
        with pytest.raises(IndexIntegrityError, match="must be a JSON object"):
            Manifest.from_json("42")

    def test_unknown_fields_are_ignored_for_forward_compatibility(self):
        payload = json.loads(_manifest(["a"]).to_json())
        payload["a_field_from_a_future_version"] = True
        assert Manifest.from_json(json.dumps(payload)).num_vectors == 1


class TestResolvePath:
    def test_numpy_resolves_to_the_npy_file_it_writes(self, tmp_path):
        assert NumpyIndex.resolve_path(tmp_path / "search.index").name == "search.npy"

    def test_a_missing_index_file_is_reported_before_loading(self, tmp_path):
        (tmp_path / "manifest.json").write_text(_manifest(["a"]).to_json(), encoding="utf-8")
        with pytest.raises(IndexIntegrityError, match="does not exist"):
            load_index(tmp_path / "search.index", tmp_path / "manifest.json", ["a"])


class TestCreateIndex:
    def test_numpy_backend_is_explicit(self):
        assert create_index(4, backend="numpy").backend == "numpy"

    def test_auto_falls_back_when_faiss_is_absent(self):
        # Whichever is installed, 'auto' must yield a working index.
        assert create_index(4, backend="auto").backend in {"faiss", "numpy"}

    def test_unknown_backend_is_rejected(self):
        with pytest.raises(ValueError, match="unknown index backend"):
            create_index(4, backend="elasticsearch")
