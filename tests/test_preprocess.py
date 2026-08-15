"""Text normalisation."""

from __future__ import annotations

import pytest

from sbert_search.text.preprocess import (
    TextNormalizer,
    basic_clean,
    expand_abbreviations,
)


class TestBasicClean:
    def test_splits_camel_case(self):
        assert basic_clean("DataScience") == "data science"

    def test_lowercases_and_strips_punctuation(self):
        assert basic_clean("Hello, World!") == "hello world"

    def test_removes_digits(self):
        assert basic_clean("python 3 project 2024") == "python project"

    def test_collapses_whitespace(self):
        assert basic_clean("  too   many\t spaces\n") == "too many spaces"

    def test_removes_urls_and_bullets(self):
        assert "https" not in basic_clean("see https://example.com for details")
        assert "•" not in basic_clean("• a bullet point")

    @pytest.mark.parametrize("value", ["", "   ", "!!!", "123"])
    def test_degenerate_input_yields_empty_string(self, value):
        assert basic_clean(value) == ""

    def test_non_string_input_does_not_raise(self):
        # The original pipeline crashed on NaN cells coming out of pandas.
        assert basic_clean(None) == ""


class TestExpandAbbreviations:
    def test_appends_expansion_for_whole_token(self):
        result = expand_abbreviations("ml project", {"ml": "machine learning"})
        assert result == "ml project machine learning"

    def test_ignores_substring_matches(self):
        # "ml" inside "html" must not trigger an expansion.
        assert expand_abbreviations("html page", {"ml": "machine learning"}) == "html page"

    def test_empty_map_is_a_no_op(self):
        assert expand_abbreviations("some text", {}) == "some text"


class TestTextNormalizer:
    def test_rejects_unknown_backend(self):
        with pytest.raises(ValueError, match="unknown text backend"):
            TextNormalizer(backend="magic")

    def test_simple_backend_removes_stopwords(self):
        normalizer = TextNormalizer(backend="simple")
        assert normalizer.normalize("the quick brown fox") == "quick brown fox"

    def test_normalization_is_idempotent(self):
        # Documents are normalised once at build time and queries at search
        # time; a second pass must not drift.
        normalizer = TextNormalizer(backend="simple")
        once = normalizer.normalize("Building a RecommendationEngine, in 2024!")
        assert normalizer.normalize(once) == once

    def test_with_abbreviations_returns_a_bound_copy(self):
        base = TextNormalizer(backend="simple")
        bound = base.with_abbreviations({"ml": "machine learning"})
        assert base.abbreviation_map == {}
        assert bound.abbreviation_map == {"ml": "machine learning"}
        assert bound.backend == base.backend

    def test_normalize_many_preserves_order_and_length(self):
        normalizer = TextNormalizer(backend="simple")
        texts = ["First Document", "Second Document", "Third Document"]
        results = normalizer.normalize_many(texts)
        assert len(results) == 3
        assert results[0].startswith("first")
        assert results[2].startswith("third")
