"""Argument parsing and exit codes.

The exit code is the pipeline's contract with Jenkins, so the mapping from
outcome to code is tested directly rather than inferred from a log line.
"""

from __future__ import annotations

import pytest

from sbert_search.cli import (
    EXIT_CHANGE_DETECTED,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_VALIDATION_FAILED,
    build_parser,
    main,
)


class TestTopK:
    def test_accepts_a_positive_value(self):
        args = build_parser().parse_args(["search", "fraud", "--top-k", "5"])
        assert args.top_k == 5

    def test_defaults_to_none_so_settings_can_supply_it(self):
        args = build_parser().parse_args(["search", "fraud"])
        assert args.top_k is None

    @pytest.mark.parametrize("bad", ["0", "-1"])
    def test_rejects_values_below_one(self, bad):
        """``--top-k 0`` used to be swallowed by an ``or`` and silently became
        the default, so a caller asking for zero results got three."""
        with pytest.raises(SystemExit):
            build_parser().parse_args(["search", "fraud", "--top-k", bad])


class TestExitCodes:
    def test_distinct_codes_for_distinct_outcomes(self):
        # Jenkins branches on these; collapsing any two would make a failed
        # validation indistinguishable from a detected data change.
        assert len({EXIT_OK, EXIT_ERROR, EXIT_CHANGE_DETECTED, EXIT_VALIDATION_FAILED}) == 4

    def test_a_missing_index_is_an_error_not_a_crash(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SEARCH_ARTIFACTS_DIR", str(tmp_path / "empty"))
        monkeypatch.setenv("SEARCH_DATA_SOURCE", "csv")
        from sbert_search.config import get_settings

        get_settings.cache_clear()
        try:
            assert main(["search", "anything"]) == EXIT_ERROR
        finally:
            get_settings.cache_clear()

    def test_unknown_command_exits_via_argparse(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["not-a-command"])
