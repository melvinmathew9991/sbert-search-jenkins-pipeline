"""Assembly of the raw sources into the corpus that gets embedded.

Ported from the original ``src/utils.py`` with the mutation and silent-failure
behaviour removed: the input frames are no longer modified in place (the
original ``dropna(inplace=True)`` and column drops mutated the caller's data),
and a malformed input raises instead of returning ``None``.
"""

from __future__ import annotations

import pandas as pd

from sbert_search.data.sources import MissingDataError

# Column order of the assembled corpus. `text` is what gets embedded.
CORPUS_COLUMNS = ("title", "domain", "topics", "text")


def build_topic_map(project_topics: pd.DataFrame) -> dict[str, str]:
    """Collapse the one-row-per-video-title frame into ``{title: "t1 t2 ..."}``."""
    topics = project_topics.dropna(subset=["title", "topic_name"])
    if topics.empty:
        return {}
    grouped = topics.groupby("title")["topic_name"].apply(
        lambda values: " ".join(str(v) for v in values)
    )
    return grouped.to_dict()


def build_abbreviation_map(
    abbreviations: pd.DataFrame,
    normalizer,
) -> dict[str, str]:
    """Build ``{acronym: expansion}`` with both sides normalised.

    ``normalizer`` is the same text normaliser used on the corpus, so the keys
    match the tokens that preprocessing will actually produce.
    """
    frame = abbreviations.dropna(subset=["acronym", "context"])
    mapping: dict[str, str] = {}
    for acronym, context in zip(frame["acronym"], frame["context"], strict=False):
        key = normalizer.normalize(str(acronym)).strip()
        value = normalizer.normalize(str(context)).strip()
        if key and value:
            mapping[key] = value
    return mapping


def assemble_corpus(
    project_descriptions: pd.DataFrame,
    project_topics: pd.DataFrame,
) -> pd.DataFrame:
    """Join descriptions with their video topics into one text field per project.

    Returns a new frame with :data:`CORPUS_COLUMNS`; inputs are left untouched.
    """
    descriptions = project_descriptions.copy()
    topic_map = build_topic_map(project_topics)

    descriptions["topics"] = descriptions["title"].map(topic_map)
    for column in ("title", "learn", "description", "domain", "topics"):
        descriptions[column] = descriptions[column].fillna("").astype(str)

    # Projects with no title cannot be returned as a search result, and an
    # empty document would still consume an index slot.
    descriptions = descriptions[descriptions["title"].str.strip() != ""]
    if descriptions.empty:
        raise MissingDataError("no project descriptions with a non-empty title")

    descriptions["text"] = (
        descriptions["title"]
        + " "
        + descriptions["learn"]
        + " "
        + descriptions["description"]
        + " "
        + descriptions["topics"]
        + " "
        + descriptions["domain"]
    ).str.strip()

    # A duplicated title would make the search results ambiguous and breaks the
    # added/removed diff the deploy gate relies on.
    corpus = descriptions.drop_duplicates(subset="title", keep="first")
    return corpus.loc[:, list(CORPUS_COLUMNS)].reset_index(drop=True)
