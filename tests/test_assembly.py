"""Corpus assembly from the raw sources."""

from __future__ import annotations

import pandas as pd
import pytest

from sbert_search.data.assembly import (
    CORPUS_COLUMNS,
    assemble_corpus,
    build_abbreviation_map,
    build_topic_map,
)
from sbert_search.data.sources import MissingDataError
from sbert_search.text.preprocess import TextNormalizer


class TestBuildTopicMap:
    def test_joins_multiple_topics_per_title(self):
        topics = pd.DataFrame(
            [
                {"title": "A", "topic_name": "one"},
                {"title": "A", "topic_name": "two"},
                {"title": "B", "topic_name": "three"},
            ]
        )
        assert build_topic_map(topics) == {"A": "one two", "B": "three"}

    def test_drops_null_rows(self):
        topics = pd.DataFrame(
            [{"title": "A", "topic_name": None}, {"title": "B", "topic_name": "x"}]
        )
        assert build_topic_map(topics) == {"B": "x"}

    def test_does_not_mutate_the_input(self):
        # The original implementation called dropna(inplace=True) and dropped
        # columns on the caller's frame.
        topics = pd.DataFrame([{"title": "A", "topic_name": "one"}])
        before = topics.copy()
        build_topic_map(topics)
        pd.testing.assert_frame_equal(topics, before)

    def test_empty_input_yields_empty_map(self):
        assert build_topic_map(pd.DataFrame(columns=["title", "topic_name"])) == {}


class TestAssembleCorpus:
    def test_produces_the_expected_schema(self, source):
        corpus = assemble_corpus(source.get_project_descriptions(), source.get_project_topics())
        assert list(corpus.columns) == list(CORPUS_COLUMNS)
        assert len(corpus) == 6

    def test_text_combines_every_field(self, source):
        corpus = assemble_corpus(source.get_project_descriptions(), source.get_project_topics())
        row = corpus.iloc[0]
        assert row["title"].lower() in row["text"].lower()
        assert row["domain"].lower() in row["text"].lower()
        assert "introduction to" in row["text"].lower()  # topic joined in

    def test_projects_without_topics_still_appear(self):
        descriptions = pd.DataFrame(
            [{"title": "Lonely", "learn": "l", "description": "d", "domain": "dom"}]
        )
        corpus = assemble_corpus(descriptions, pd.DataFrame(columns=["title", "topic_name"]))
        assert len(corpus) == 1
        assert "nan" not in corpus.iloc[0]["text"].lower()

    def test_duplicate_titles_are_collapsed(self):
        descriptions = pd.DataFrame(
            [
                {"title": "Same", "learn": "a", "description": "a", "domain": "d"},
                {"title": "Same", "learn": "b", "description": "b", "domain": "d"},
            ]
        )
        corpus = assemble_corpus(descriptions, pd.DataFrame(columns=["title", "topic_name"]))
        assert len(corpus) == 1

    def test_blank_titles_are_dropped(self):
        descriptions = pd.DataFrame(
            [
                {"title": "  ", "learn": "a", "description": "a", "domain": "d"},
                {"title": "Real", "learn": "b", "description": "b", "domain": "d"},
            ]
        )
        corpus = assemble_corpus(descriptions, pd.DataFrame(columns=["title", "topic_name"]))
        assert corpus["title"].tolist() == ["Real"]

    def test_index_is_reset_so_positions_align_with_the_index(self):
        descriptions = pd.DataFrame(
            [
                {"title": "  ", "learn": "a", "description": "a", "domain": "d"},
                {"title": "Real", "learn": "b", "description": "b", "domain": "d"},
            ]
        )
        corpus = assemble_corpus(descriptions, pd.DataFrame(columns=["title", "topic_name"]))
        # A stale index here would misalign every vector with its title.
        assert corpus.index.tolist() == list(range(len(corpus)))

    def test_all_blank_titles_raises(self):
        descriptions = pd.DataFrame(
            [{"title": "", "learn": "a", "description": "a", "domain": "d"}]
        )
        with pytest.raises(MissingDataError, match="non-empty title"):
            assemble_corpus(descriptions, pd.DataFrame(columns=["title", "topic_name"]))


class TestBuildAbbreviationMap:
    def test_normalises_both_sides(self, source):
        mapping = build_abbreviation_map(
            source.get_abbreviations(), TextNormalizer(backend="simple")
        )
        assert mapping["ml"] == "machine learning"

    def test_skips_rows_that_normalise_to_nothing(self):
        abbreviations = pd.DataFrame([{"acronym": "123", "context": "digits only"}])
        assert build_abbreviation_map(abbreviations, TextNormalizer(backend="simple")) == {}

    def test_drops_null_rows(self):
        abbreviations = pd.DataFrame(
            [{"acronym": "ml", "context": None}, {"acronym": "ai", "context": "artificial"}]
        )
        mapping = build_abbreviation_map(abbreviations, TextNormalizer(backend="simple"))
        assert "ml" not in mapping
        assert mapping["ai"] == "artificial"
