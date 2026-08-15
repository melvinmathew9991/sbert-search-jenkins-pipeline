"""Text normalisation shared by index building and query time.

Correctness note: the corpus and the query *must* go through the same
transformation, otherwise the query vector lands in a different region of the
embedding space than the documents. The original code had two near-duplicate
code paths (``final_preprocessing`` and ``query_processing``); here there is one
:meth:`TextNormalizer.normalize`, used by both.

Two backends implement the same interface:

* ``spacy``  - production: lemmatisation plus combined spaCy/NLTK stopwords.
* ``simple`` - a dependency-free approximation for tests and for environments
  without the ML extra. It is deliberately *not* the default; a backend
  mismatch between build and query would silently degrade relevance.
"""

from __future__ import annotations

import re
import string
from functools import lru_cache

# Applied before tokenisation, in order.
_CAMEL_CASE = re.compile(r"(?<=[a-z])(?=[A-Z])")
_PUNCTUATION = str.maketrans(string.punctuation, " " * len(string.punctuation))
# The curly quotes here are intentional: they are the characters that actually
# appear in the scraped copy, and ASCII quotes are already handled as punctuation.
_NON_TEXTUAL = re.compile(r"(https?\S+|nbsp|[•●✓➔’“”|<>~`%])")  # noqa: RUF001
_DIGITS = re.compile(r"\d+")
_WHITESPACE = re.compile(r"\s+")

# Used only by the "simple" backend. Kept small and explicit rather than
# pretending to reproduce the full spaCy/NLTK union.
_SIMPLE_STOPWORDS = frozenset(
    # A readable block beats a 50-element literal here; the split is done once
    # at import.
    """
    a an and are as at be by for from has have how i in is it its of on or that
    the to was were what when where which who will with you your this these
    those into using use used via be been being do does did not no
    """.split()  # noqa: SIM905
)


def basic_clean(text: str) -> str:
    """Casing, punctuation, digits and whitespace. Backend-independent."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = _CAMEL_CASE.sub(" ", text)
    text = text.lower()
    text = text.translate(_PUNCTUATION)
    text = _NON_TEXTUAL.sub(" ", text)
    text = _DIGITS.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def expand_abbreviations(text: str, abbreviation_map: dict[str, str]) -> str:
    """Append the expansion of any acronym present as a whole token.

    Appending rather than replacing preserves the original surface form, which
    still carries signal for the embedding model.
    """
    if not abbreviation_map:
        return text
    tokens = set(text.split())
    extras = [expansion for acronym, expansion in abbreviation_map.items() if acronym in tokens]
    return " ".join([text, *extras]) if extras else text


class TextNormalizer:
    """Normalises a document or a query to the form that gets embedded."""

    def __init__(
        self,
        backend: str = "spacy",
        abbreviation_map: dict[str, str] | None = None,
        spacy_model: str = "en_core_web_sm",
    ) -> None:
        if backend not in {"spacy", "simple"}:
            raise ValueError(f"unknown text backend: {backend!r}")
        self.backend = backend
        self.spacy_model = spacy_model
        self.abbreviation_map = abbreviation_map or {}

    def with_abbreviations(self, abbreviation_map: dict[str, str]) -> TextNormalizer:
        """Return a copy bound to an abbreviation map.

        Used during index building, where the map is only known after the
        abbreviations table has itself been normalised.
        """
        return TextNormalizer(
            backend=self.backend,
            abbreviation_map=abbreviation_map,
            spacy_model=self.spacy_model,
        )

    def normalize(self, text: str) -> str:
        cleaned = basic_clean(text)
        cleaned = expand_abbreviations(cleaned, self.abbreviation_map)
        if not cleaned:
            return ""
        if self.backend == "spacy":
            return _spacy_lemmatize(cleaned, self.spacy_model)
        return " ".join(t for t in cleaned.split() if t not in _SIMPLE_STOPWORDS)

    def normalize_many(self, texts: list[str]) -> list[str]:
        return [self.normalize(t) for t in texts]


@lru_cache(maxsize=2)
def _load_spacy(model_name: str):
    """Load the spaCy pipeline once per process.

    Only the tagger/lemmatiser is needed, so the parser and NER are disabled -
    they dominate runtime on a 700-document corpus otherwise.
    """
    try:
        import spacy
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "The 'spacy' text backend requires the ML extra: pip install -e '.[ml]'\n"
            "For a dependency-free run set SEARCH_TEXT_BACKEND=simple, but note "
            "that an index built with one backend must be queried with the same one."
        ) from exc
    try:
        return spacy.load(model_name, disable=["parser", "ner"])
    except OSError as exc:  # pragma: no cover - depends on model download
        raise RuntimeError(
            f"spaCy model {model_name!r} is not installed. Run: "
            f"python -m spacy download {model_name}"
        ) from exc


@lru_cache(maxsize=1)
def _spacy_stopwords() -> frozenset[str]:
    from spacy.lang.en.stop_words import STOP_WORDS

    words = set(STOP_WORDS)
    try:
        import nltk
        from nltk.corpus import stopwords

        try:
            words |= set(stopwords.words("english"))
        except LookupError:
            # Download once, at first use, instead of on every import as the
            # original module did.
            nltk.download("stopwords", quiet=True)
            words |= set(stopwords.words("english"))
    except ImportError:  # pragma: no cover - NLTK is part of the ML extra
        pass
    return frozenset(words)


def _spacy_lemmatize(text: str, model_name: str) -> str:
    nlp = _load_spacy(model_name)
    stopwords_ = _spacy_stopwords()
    lemmas = [
        token.lemma_.lower()
        for token in nlp(text)
        if not token.is_space and token.text.lower() not in stopwords_
    ]
    return " ".join(lemma for lemma in lemmas if lemma and lemma not in stopwords_)
