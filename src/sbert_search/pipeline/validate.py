"""The deploy gate: does the freshly built index still behave correctly?

This is the check the Jenkins pipeline hangs the production deploy on, so it
returns a structured :class:`ValidationReport` rather than printing a sentinel
string that a shell ``tail -n 1`` has to scrape. The CLI still prints the
familiar ``CHANGE VALIDATION: SUCCESS/FAILURE`` line for humans reading the
build log, but Jenkins gates on the process exit code.

The probes, unchanged in spirit from the original ``validate_changes.py``:

* every newly added project must be findable by its own title;
* every removed project must no longer be findable;
* if nothing changed, a sampled project must still be findable *and* a sentence
  that is in no project must not be - which catches an index degenerate enough
  to echo back whatever it was asked.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field

import pandas as pd

from sbert_search.config import Settings, get_settings
from sbert_search.pipeline.search import SearchService

logger = logging.getLogger(__name__)

# A query that must not match any real project. If the index returns it as a
# hit, the index is not discriminating and must not be deployed.
CONTROL_QUERY = "the search index is not hard-coded to always return the entered query"


@dataclass
class ValidationReport:
    passed: bool
    score: float
    threshold: float
    checks_run: int
    added: int
    removed: int
    failures: list[str] = field(default_factory=list)

    def summary(self) -> str:
        verdict = "SUCCESS" if self.passed else "FAILURE"
        return (
            f"CHANGE VALIDATION: {verdict} "
            f"(score={self.score:.2f} threshold={self.threshold:.2f} "
            f"checks={self.checks_run} added={self.added} removed={self.removed})"
        )


def diff_titles(current: pd.DataFrame, previous: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Titles added and removed between two mappings frames."""
    for frame, name in ((current, "current"), (previous, "previous")):
        if "title" not in frame.columns:
            raise ValueError(f"{name} mappings frame has no 'title' column")
    current_titles = set(current["title"].astype(str))
    previous_titles = set(previous["title"].astype(str))
    # Sorted for deterministic sampling given a fixed seed.
    return sorted(current_titles - previous_titles), sorted(previous_titles - current_titles)


def validate(
    service: SearchService,
    current: pd.DataFrame,
    previous: pd.DataFrame,
    *,
    settings: Settings | None = None,
    seed: int | None = 0,
) -> ValidationReport:
    """Probe the index and decide whether it is safe to deploy."""
    settings = settings or get_settings()
    threshold = settings.validation_threshold
    sample_size = settings.validation_sample_size
    top_k = settings.num_search_results
    rng = random.Random(seed)

    added, removed = diff_titles(current, previous)
    outcomes: list[int] = []
    failures: list[str] = []

    def hits_for(query: str) -> list[str]:
        return [r.title.lower().strip() for r in service.search(query, top_k)]

    if not added and not removed:
        # Data is unchanged, so this run is validating a *code* change.
        logger.info("No data change detected - probing the index for code regressions")
        sampled = rng.sample(list(current["title"].astype(str)), min(sample_size, len(current)))
        probe_added, probe_removed = sampled, [CONTROL_QUERY]
    else:
        probe_added = rng.sample(added, min(sample_size, len(added)))
        probe_removed = rng.sample(removed, min(sample_size, len(removed)))

    for title in probe_added:
        found = title.lower().strip() in hits_for(title)
        outcomes.append(int(found))
        if not found:
            failures.append(f"expected to find added/existing project: {title!r}")

    for title in probe_removed:
        found = title.lower().strip() in hits_for(title)
        outcomes.append(int(not found))
        if found:
            failures.append(f"removed project is still searchable: {title!r}")

    if not outcomes:
        # Nothing to probe means nothing was verified. Refuse rather than
        # letting an unverified index reach production on a vacuous pass.
        return ValidationReport(
            passed=False,
            score=0.0,
            threshold=threshold,
            checks_run=0,
            added=len(added),
            removed=len(removed),
            failures=["no probes could be run - refusing to certify the index"],
        )

    score = sum(outcomes) / len(outcomes)
    return ValidationReport(
        passed=score > threshold,
        score=score,
        threshold=threshold,
        checks_run=len(outcomes),
        added=len(added),
        removed=len(removed),
        failures=failures,
    )


def validate_from_disk(settings: Settings | None = None, seed: int | None = 0) -> ValidationReport:
    """Load the built artifacts and validate them against the previous build."""
    from sbert_search.pipeline.search import load_search_service

    settings = settings or get_settings()
    current = pd.read_csv(settings.mappings_path)
    if settings.previous_mappings_path.exists():
        previous = pd.read_csv(settings.previous_mappings_path)
    else:
        logger.info("No previous mappings found - validating against the current build")
        previous = current
    return validate(load_search_service(settings), current, previous, settings=settings, seed=seed)
