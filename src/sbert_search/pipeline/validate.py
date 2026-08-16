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

# A sentence written to match no project in the catalogue. It exists to test
# that the index *discriminates* - see :func:`_control_probe_passes`.
CONTROL_QUERY = "the search index is not hard-coded to always return the entered query"

# Titles read purely to calibrate the control probe when no findability probe
# was sampled. Small: this is a baseline, not a measurement of the corpus.
_BASELINE_SAMPLE = 3


def _control_probe_passes(
    best_score,
    positive_scores: list[float],
    settings: Settings,
    failures: list[str],
) -> bool:
    """Does the index score a meaningless query below a genuine one?

    This probe replaces one that could never fail. The original asked whether
    ``CONTROL_QUERY`` appeared among the returned *titles* - but no project is
    titled that sentence, so the answer was always "no" and the check passed
    even while the index returned three confident hits for pure noise. A probe
    that cannot fail is not a probe; it inflated the gate's score by one free
    point on every run.

    The replacement is **relative**, not an absolute score floor, because the
    scale of cosine similarity depends on the embedding backend. Measured on
    the same 12-project corpus: the control query scores 0.218 under
    ``hashing-256`` but 0.352 under ``hashing-64``, while genuine title queries
    score as low as 0.283 and 0.297 respectively. Any fixed threshold is
    therefore either too loose for one backend or a false failure for the
    other, and "below every genuine probe" false-fails on ``hashing-64``.

    Comparing against the *mean* of the genuine probes separates cleanly under
    both, and still catches the failure mode that matters: an index that scores
    everything alike puts the control at the mean, and the check fails.
    """
    threshold = (sum(positive_scores) / len(positive_scores)) * settings.validation_control_ratio
    control = best_score(CONTROL_QUERY)
    if control < threshold:
        return True
    failures.append(
        f"index does not discriminate: control query scored {control:.3f}, "
        f"not below the {threshold:.3f} mean of genuine title queries. "
        "Results for meaningless input are as strong as for real ones."
    )
    return False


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

    def best_score(query: str) -> float:
        results = service.search(query, top_k)
        return results[0].score if results else 0.0

    all_titles = list(current["title"].astype(str))
    unchanged = not added and not removed
    if unchanged:
        # Data is unchanged, so this run is validating a *code* change.
        logger.info("No data change detected - probing the index for code regressions")
        probe_added = rng.sample(all_titles, min(sample_size, len(all_titles)))
        probe_removed: list[str] = []
    else:
        probe_added = rng.sample(added, min(sample_size, len(added)))
        probe_removed = rng.sample(removed, min(sample_size, len(removed)))

    positive_scores: list[float] = []
    for title in probe_added:
        found = title.lower().strip() in hits_for(title)
        outcomes.append(int(found))
        positive_scores.append(best_score(title))
        if not found:
            failures.append(f"expected to find added/existing project: {title!r}")

    for title in probe_removed:
        found = title.lower().strip() in hits_for(title)
        outcomes.append(int(not found))
        if found:
            failures.append(f"removed project is still searchable: {title!r}")

    if unchanged:
        # The discrimination probe is not subject to the sample size: an index
        # that has stopped discriminating is a regression whether or not any
        # findability probes were requested. When sampling produced no genuine
        # scores, calibrate on a few titles purely to obtain a baseline - those
        # reads are measurement, not checks, so they add no outcomes.
        baseline = positive_scores or [
            best_score(t) for t in rng.sample(all_titles, min(_BASELINE_SAMPLE, len(all_titles)))
        ]
        if baseline:
            outcomes.append(int(_control_probe_passes(best_score, baseline, settings, failures)))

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
