"""The HTTP contract.

These run the real ASGI application against a real index built from the fake
data source - no mocked service - so the JSON asserted here is the JSON a
client receives.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sbert_search.api.app import create_app
from sbert_search.config import Settings
from sbert_search.pipeline.build import build_index

SEED_DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def api_settings(tmp_path) -> Settings:
    """Settings the API can serve from unaided.

    Unlike the unit-test fixtures, nothing is injected here: the service builds
    its own embedder and data source from these settings, so the settings must
    describe the same embedder the index was built with. Getting that wrong is
    precisely what ``load_search_service`` refuses to serve, so this fixture is
    also a check that the two agree.
    """
    return Settings(
        data_dir=SEED_DATA,
        artifacts_dir=tmp_path / "artifacts",
        data_source="csv",
        text_backend="simple",
        embedding_backend="hashing",
        hashing_dimension=128,
        num_search_results=3,
    )


@pytest.fixture
def built_settings(api_settings) -> Settings:
    build_index(api_settings, index_backend="numpy")
    return api_settings


@pytest.fixture
def client(built_settings):
    with TestClient(create_app(built_settings)) as c:
        yield c


def _a_real_title(client) -> str:
    """A title actually present in the seed corpus, for round-trip probes."""
    payload = client.get("/search", params={"q": "data science project"}).json()
    return payload["results"][0]["title"]


class TestOps:
    def test_health_is_up_as_soon_as_the_process_is(self, built_settings):
        # Liveness must not depend on the index: an instance that starts before
        # the first build should report alive and unready, not crash-loop.
        with TestClient(create_app(built_settings)) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/health").json() == {"status": "ok"}

    def test_ready_is_true_when_an_index_is_loaded(self, client):
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["ready"] is True

    def test_ready_is_503_without_an_index(self, api_settings):
        # Nothing built: the service comes up but must refuse traffic.
        with TestClient(create_app(api_settings)) as client:
            response = client.get("/ready")
            assert response.status_code == 503
            assert response.json()["ready"] is False

    def test_health_is_still_ok_without_an_index(self, api_settings):
        with TestClient(create_app(api_settings)) as client:
            assert client.get("/health").status_code == 200

    def test_index_info_reports_the_manifest(self, client):
        payload = client.get("/index-info").json()
        assert payload["projects"] > 0
        assert payload["index_backend"] == "numpy"
        assert payload["text_backend"] == "simple"
        assert payload["built_at"]

    def test_reload_picks_up_an_index_built_after_startup(self, api_settings):
        # The build runs as a separate job, so an instance that started first
        # has to be able to adopt the new index without a restart.
        with TestClient(create_app(api_settings)) as client:
            assert client.get("/ready").status_code == 503
            build_index(api_settings, index_backend="numpy")
            assert client.post("/reload").status_code == 200
            assert client.get("/ready").json()["ready"] is True


class TestSearch:
    def test_a_title_query_ranks_its_own_project_first(self, client):
        title = _a_real_title(client)
        payload = client.get("/search", params={"q": title}).json()
        assert payload["count"] > 0
        assert payload["results"][0]["title"] == title
        assert payload["query"] == title

    def test_ranks_are_contiguous_and_one_based(self, client):
        results = client.get("/search", params={"q": "machine learning"}).json()["results"]
        assert [r["rank"] for r in results] == list(range(1, len(results) + 1))

    def test_top_k_bounds_the_result_count(self, client):
        payload = client.get("/search", params={"q": "data", "top_k": 2}).json()
        assert payload["count"] <= 2

    def test_top_k_zero_falls_back_to_the_configured_default(self, client, built_settings):
        payload = client.get("/search", params={"q": "data", "top_k": 0}).json()
        assert payload["count"] <= built_settings.num_search_results

    def test_an_empty_query_is_rejected_by_validation(self, client):
        assert client.get("/search", params={"q": ""}).status_code == 422

    def test_an_oversized_top_k_is_rejected(self, client):
        assert client.get("/search", params={"q": "data", "top_k": 10_000}).status_code == 422

    def test_a_stopword_only_query_is_an_empty_result_not_an_error(self, client):
        # "nothing matched" is a successful search; a client should not have to
        # treat it as an error to render "no results".
        response = client.get("/search", params={"q": "the and of"})
        assert response.status_code == 200
        assert response.json()["count"] == 0

    def test_search_is_503_when_no_index_is_loaded(self, settings):
        with TestClient(create_app(settings)) as client:
            assert client.get("/search", params={"q": "anything"}).status_code == 503
