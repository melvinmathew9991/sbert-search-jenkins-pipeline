"""Data drift monitor: has the upstream data moved away from what is deployed?

Replaces ``monitor_data.py``. The original printed ``DATA UPDATE REQUIRED`` and
the Jenkins job scraped that string out of ``log.txt``; this returns a typed
report and the CLI signals the answer through the exit code instead.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from sbert_search.config import Settings, get_settings
from sbert_search.data.assembly import assemble_corpus
from sbert_search.data.sources import ProjectDataSource, build_data_source

logger = logging.getLogger(__name__)

# How many example titles to name in the log before truncating.
_MAX_EXAMPLES = 10


@dataclass
class DriftReport:
    update_required: bool
    upstream_count: int
    deployed_count: int
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)

    def summary(self) -> str:
        verdict = "DATA UPDATE REQUIRED" if self.update_required else "DATA UPDATE NOT REQUIRED"
        return (
            f"{verdict} (upstream={self.upstream_count} deployed={self.deployed_count} "
            f"added={len(self.added)} removed={len(self.removed)})"
        )

    def details(self) -> str:
        lines = []
        for label, titles in (("added", self.added), ("removed", self.removed)):
            for title in titles[:_MAX_EXAMPLES]:
                lines.append(f"  [{label}] {title}")
            if len(titles) > _MAX_EXAMPLES:
                lines.append(f"  [{label}] ... and {len(titles) - _MAX_EXAMPLES} more")
        return "\n".join(lines)


def detect_drift(upstream: pd.DataFrame, deployed: pd.DataFrame) -> DriftReport:
    """Compare the upstream corpus titles against what is currently deployed."""
    upstream_titles = set(upstream["title"].astype(str))
    deployed_titles = set(deployed["title"].astype(str))
    added = sorted(upstream_titles - deployed_titles)
    removed = sorted(deployed_titles - upstream_titles)
    return DriftReport(
        update_required=bool(added or removed),
        upstream_count=len(upstream_titles),
        deployed_count=len(deployed_titles),
        added=added,
        removed=removed,
    )


def monitor(
    settings: Settings | None = None,
    *,
    source: ProjectDataSource | None = None,
) -> DriftReport:
    """Assemble the upstream corpus and diff it against the deployed mappings."""
    settings = settings or get_settings()
    source = source or build_data_source(settings)

    upstream = assemble_corpus(source.get_project_descriptions(), source.get_project_topics())

    if not settings.mappings_path.exists():
        logger.warning(
            "No deployed mappings at %s - a full build is required", settings.mappings_path
        )
        return DriftReport(
            update_required=True,
            upstream_count=len(upstream),
            deployed_count=0,
            added=sorted(upstream["title"].astype(str)),
        )

    deployed = pd.read_csv(settings.mappings_path)
    return detect_drift(upstream, deployed)
