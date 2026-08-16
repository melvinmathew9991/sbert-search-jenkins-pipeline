"""Settings resolution.

The default paths are the part most likely to be wrong somewhere other than a
developer's checkout, so they are pinned here rather than trusted.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sbert_search.config import Settings, _project_root


class TestProjectRoot:
    def test_a_source_checkout_resolves_to_the_repository_root(self):
        root = _project_root()
        assert (root / "pyproject.toml").is_file()

    def test_falls_back_to_the_working_directory_outside_a_checkout(self, tmp_path, monkeypatch):
        """Installed normally, the package sits in site-packages and two levels
        up is ``lib/python3.x`` - not this project, and usually not writable.
        The Docker image only worked because it set both directories by hand.
        """
        fake_site_packages = tmp_path / "site-packages" / "sbert_search"
        fake_site_packages.mkdir(parents=True)
        monkeypatch.setattr("sbert_search.config.PACKAGE_DIR", fake_site_packages)
        monkeypatch.chdir(tmp_path)

        assert _project_root() == Path.cwd()


class TestMongoValidation:
    def test_mongo_without_a_uri_is_rejected_at_construction(self):
        with pytest.raises(ValueError, match="SEARCH_MONGO_URI"):
            Settings(data_source="mongo", mongo_uri=None)

    def test_the_uri_is_not_exposed_by_repr(self):
        settings = Settings(data_source="mongo", mongo_uri="mongodb://user:pw@host/db")
        assert "pw" not in repr(settings)
        assert settings.mongo_uri is not None
        assert settings.mongo_uri.get_secret_value() == "mongodb://user:pw@host/db"


class TestDerivedPaths:
    def test_every_artifact_path_sits_under_the_artifacts_directory(self, tmp_path):
        settings = Settings(artifacts_dir=tmp_path / "arts")
        for path in (
            settings.index_path,
            settings.manifest_path,
            settings.mappings_path,
            settings.previous_mappings_path,
        ):
            assert path.parent == tmp_path / "arts"

    def test_ensure_directories_is_idempotent(self, tmp_path):
        settings = Settings(data_dir=tmp_path / "d", artifacts_dir=tmp_path / "a")
        settings.ensure_directories()
        settings.ensure_directories()
        assert settings.data_dir.is_dir()
        assert settings.artifacts_dir.is_dir()
