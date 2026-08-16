# Changelog

Notable changes to this project. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.1.0] — 2026-08-16

The project's first audit, and the architectural change that came out of it.
Full reasoning and evidence in [docs/AUDIT.md](docs/AUDIT.md).

### Added

- **FastAPI service** (`sbert_search.api`) exposing `/health`, `/ready`,
  `/reload`, `/index-info` and `/search`, with `sbert-search serve` to run it.
  Liveness and readiness are separate: an instance whose index is missing or
  inconsistent reports **unready** rather than accepting traffic it cannot
  answer, and adopts a later build via `/reload` instead of crash-looping.
- `docs/AUDIT.md` — every defect, the evidence that established it, the fix, and
  the test that holds it.
- `docs/ROADMAP.md` — what is next and, for the evaluation set, why the corpus
  size has to be dealt with first.
- `SEARCH_VALIDATION_CONTROL_RATIO`, `SEARCH_API_URL`, `SEARCH_API_HOST`,
  `SEARCH_API_PORT`.
- 38 tests (84 → 122), including the first coverage of the CLI and settings.

### Changed

- **Streamlit is now an HTTP client of the API** and holds no index. Previously
  it loaded the index into its own process, which made the search path
  untestable without a browser and gave every UI replica a duplicate copy of the
  index in memory.
- **The deploy gate's discrimination probe actually discriminates.** It compares
  the control query's score against the mean of the genuine title probes,
  relatively rather than against a fixed floor — cosine scale depends on the
  embedding backend, so any absolute threshold is either too loose for one
  backend or a false failure for another.
- One image, three roles (build / api / ui), so what CI tested is what serves.
  The container health check calls the API's `/ready` instead of a Streamlit
  internal endpoint.
- `mypy` is a hard gate in the `Makefile` as well as in CI.
- `.gitignore` scopes artifact patterns to `artifacts/` instead of matching by
  filename anywhere in the tree.

### Fixed

- The deploy gate contained a probe that **could not fail** — it asked whether
  the control sentence appeared among the returned *titles*, which no project is
  titled. It passed while the index returned three confident hits for pure
  noise, contributing a free point to the score on every run.
- `BuildResult.index_path` named `search.index` for numpy builds, which write
  `search.npy` — a path that had never existed, printed on every build.
- Switching index backends left the other backend's index on disk, so the
  directory held two indexes while the manifest named one.
- Default `data/` and `artifacts/` paths resolved to `lib/python3.x` for any
  non-editable install. The Docker image had been compensating with explicit
  environment variables, which is why it went unnoticed.
- A corrupt manifest raised `JSONDecodeError` or a `TypeError` about missing
  positional arguments instead of an actionable `IndexIntegrityError`.
- `--top-k 0` was swallowed by an `or` and silently became 3.

### Removed

- `data/Abbreviations.xlsx` — verified byte-equivalent to `abbreviations.csv`
  (same 55 acronyms, zero differing expansions) and never read, since the CSV
  takes precedence. The `.xlsx` loader remains for deployments that supply one.
- `data/project_mappings.csv` — build output that had leaked into a source
  directory.

---

## [1.0.1] — 2026-08-16

Fixes for the two failures the first public CI run exposed. Both had been
passing dishonestly rather than passing.

### Fixed

- **mypy had never run.** It aborted on a missing `py.typed` marker and
  `ci.yml` hid the failure behind `continue-on-error: true`. Adding the marker
  turned the gate on and it immediately found three real type defects, all
  fixed; the escape hatch is gone.
- **mypy failed on Python 3.12.** `python_version` was pinned to 3.10 while the
  matrix runs both, so the 3.12 leg parsed that interpreter's numpy stubs (PEP
  695 `type` statements) under 3.10 rules. Unpinned.
- **The secret scan scanned 0 bytes.** `gitleaks-action` diffs
  `<before>^..<after>`, unresolvable on a push containing the root commit. Now a
  pinned gitleaks container over full history.

### Changed

- Licensed under MIT, in both `pyproject.toml` and a `LICENSE` file. It was
  declared `Proprietary` with no licence file.
- Third-party course branding removed: logo deleted, the app titled generically,
  and the Jenkins jobs pointed at this repository. The README keeps the
  provenance note, which is true and worth saying.

---

## [1.0.0] — 2026-08-15

Complete rebuild of a ProjectPro course project. Every substantive change from
the original, with the reasoning, is in [docs/MIGRATION.md](docs/MIGRATION.md).

### Added

- Installable `src/sbert_search` package with a CLI whose **exit codes are the
  CI contract** — the original decided whether to deploy by running
  `tail -n 1 log.txt` and string-matching, so any extra log line changed the
  deploy decision.
- `manifest.json` binding index ↔ mappings ↔ model, with `IndexIntegrityError`
  raised rather than serving a mismatched pair.
- Typed `pydantic-settings` configuration; the Mongo URI is a `SecretStr` read
  from the environment, never a literal in source.
- Offline backends (`hashing` embedder, `numpy` index, `simple` text) so the
  whole pipeline runs in CI with no model download and no database.
- 84 tests, Docker image, GitHub Actions, rewritten Jenkinsfiles, and
  `docs/` (architecture, pipeline, model card, migration).

### Fixed (from the original)

- The deploy gate did not stop a deploy.
- FAISS ids were passed through `np.unique()`, which sorts ascending and
  returned results in corpus order rather than by relevance, discarding scores.
- The SentenceTransformer was reloaded on every query.
- Live MongoDB credentials and a GitHub token were committed to the repository.

[1.1.0]: https://github.com/melvinmathew9991/sbert-search-jenkins-pipeline/releases/tag/v1.1.0
[1.0.1]: https://github.com/melvinmathew9991/sbert-search-jenkins-pipeline/releases/tag/v1.0.1
[1.0.0]: https://github.com/melvinmathew9991/sbert-search-jenkins-pipeline/releases/tag/v1.0.0
