# Audit — 2026-08-16

A full read of the codebase, followed by an attempt to reproduce every
suspicion before changing anything. Seven suspicions; **six were real defects,
one was wrong and is recorded as wrong**, because a list of only-confirmed
findings hides how much of an audit is guessing.

Nothing below was fixed on the strength of reading it. Each defect has the
evidence that established it, the fix, and the test that now holds the fix in
place.

---

## Method

1. Read every module top to bottom, listing anything that looked untrue rather
   than anything that looked untidy.
2. Write a probe script that tries to *demonstrate* each suspicion. Print
   evidence, not opinions.
3. Fix only what the probes confirmed.
4. Re-probe, then pin with a test named after the failure.

The probe step is what separated the six from the seventh. It is also what
turned "the control probe looks weak" into "the control probe cannot fail",
which is a different and much more serious claim.

---

## D1 — The deploy gate contained a probe that could not fail

*Severity: critical. The gate is what Jenkins hangs the production deploy on.*

**Was.** `validate()` claimed to check that the index discriminates:

> a sentence that is in no project must not be [findable] — which catches an
> index degenerate enough to echo back whatever it was asked.

It implemented that by asking whether `CONTROL_QUERY` appeared among the
returned **titles**:

```python
found = title.lower().strip() in hits_for(title)   # title == CONTROL_QUERY
outcomes.append(int(not found))
```

No project is titled that sentence, so `found` was always `False` and the check
always passed.

**Evidence.** The control query returns three confident hits, and the probe
passes anyway:

```
control query returns 3 hits:
   [0.218] Identifying Product Bundles from Sales Data Using R Language
   [0.133] Machine learning for Retail Price Recommendation with R
   [0.097] German Credit Dataset Analysis to Classify Loan Applications
validate.py asks: is CONTROL_QUERY itself among the returned TITLES?
   -> False        # therefore "not found" -> pass
```

With `min_score = 0.0` the search always returns `top_k` results, so *no*
"must not be found" check phrased this way can ever fail. The probe was
contributing one free point to the score on every run: the observed `checks=6
score=1.00` was really five real checks and one that could not fail.

**Now.** The probe compares the control query's best score against the mean best
score of the genuine title probes.

**Why relative and not a score floor.** Absolute cosine values depend on the
embedding backend. On the same 12-project corpus:

| backend | control best | genuine title probes (min) | separable by "below min"? |
|---|---|---|---|
| `hashing-256` | 0.218 | 0.283 | yes |
| `hashing-64` | 0.352 | 0.297 | **no** |

A fixed threshold is therefore either too loose for one backend or a false
failure for the other, and the stricter "below every genuine probe" rule
false-fails on `hashing-64`. Comparing against the mean separates cleanly under
both, and still catches the failure the probe exists for: an index that scores
everything alike puts the control *at* the mean, and the check fails.

The ratio is configurable (`SEARCH_VALIDATION_CONTROL_RATIO`, default `1.0`) so
the margin can be tightened without a code change.

**Verified.** A deliberately degenerate index — one returning an identical score
for every query — now fails:

```
CHANGE VALIDATION: FAILURE (score=0.17 threshold=0.50 checks=6 added=0 removed=0)
failure: index does not discriminate: control query scored 0.500, not below the
         0.500 mean of genuine title queries.
```

**Tests.** `test_control_probe_rejects_an_index_that_does_not_discriminate`
(it fails) and `test_a_healthy_index_passes_the_discrimination_probe` (it does
not false-alarm). The second matters as much as the first: a gate that cries
wolf is a gate people learn to skip.

**Caveat, stated plainly.** This probe tests *discrimination*, not *relevance*.
It cannot tell a good ranking from a mediocre one — only a working index from a
collapsed one. Closing that gap needs a labelled evaluation set, which the
[model card](MODEL_CARD.md) records as the project's most important open gap and
[ROADMAP.md](ROADMAP.md) sequences.

---

## D2 — The build reported an index file it had not written

*Severity: moderate. Anyone verifying a build was sent to a missing path.*

**Was.** `np.save` appends `.npy` unless the name already ends in it, so the
numpy backend writes `search.npy`. `BuildResult.index_path` reported
`settings.index_path` — `search.index` — regardless.

**Evidence.**

```
reported index_path : probe_artifacts\search.index
exists?             : False
files actually on disk: ['manifest.json', 'project_mappings.csv', 'search.npy']
```

The CLI printed that path on every successful build, so the log line most likely
to be pasted into a ticket named a file that had never existed.

**Now.** Each backend answers for its own artifact name through
`resolve_path()`, and `load_index` checks the resolved file exists before
opening it, so a missing index reports as an integrity error rather than as a
`FileNotFoundError` from numpy.

**Test.** `test_reports_the_index_file_it_actually_wrote`.

---

## D3 — Switching index backends left two indexes on disk

*Severity: moderate.*

**Was.** FAISS writes `search.index`, numpy writes `search.npy`, and nothing
removed the other. A directory could hold two indexes while the manifest named
one — exactly the ambiguity the manifest exists to remove.

**Now.** A rebuild deletes the other backend's artifact, logging what it removed.

**Test.** `test_rebuild_removes_the_other_backend_s_stale_index`.

---

## D4 — Default paths were wrong for any non-editable install

*Severity: moderate, and previously masked.*

**Was.** `PROJECT_ROOT = PACKAGE_DIR.parent.parent`. In a checkout the package
sits at `<root>/src/sbert_search`, so two levels up is the repository root and
the default `data/` and `artifacts/` are correct. Installed normally the package
sits in `site-packages`, and two levels up is `lib/python3.10` — a directory
with nothing to do with this project and usually not writable.

**Evidence.**

```
If installed to site-packages, PROJECT_ROOT would resolve to:
   /opt/venv/lib/python3.10
-> default data_dir would be /opt/venv/lib/python3.10/data (does not exist)
```

This is precisely why the Dockerfile had always set `SEARCH_DATA_DIR` and
`SEARCH_ARTIFACTS_DIR` by hand. The environment was compensating for a broken
default, which is why nobody noticed: the only environment that ran a
non-editable install also happened to override both values.

**Now.** A checkout is identified by the `pyproject.toml` that must sit beside
`src/`. Without it the root falls back to the working directory, which is
writable and is what a CLI is expected to act on. The Docker variables stay, now
as documentation of where the volumes mount rather than as a load-bearing
workaround.

**Test.** `test_falls_back_to_the_working_directory_outside_a_checkout`.

---

## D5 — A corrupt manifest raised an unhelpful error

*Severity: low, but it lands on whoever is already having a bad day.*

**Was.** `Manifest.from_json` passed straight to `json.loads` and the dataclass
constructor, so a truncated file gave `JSONDecodeError` and a manifest missing a
field gave:

```
TypeError: Manifest.__init__() missing 8 required positional arguments: ...
```

Both accurate; neither tells an operator what to do.

**Now.** Malformed JSON, a non-object payload and missing fields all raise
`IndexIntegrityError`, naming the missing fields and the command to run.
Unknown fields are still ignored, so a manifest written by a future version
loads rather than failing.

**Tests.** Four, in `TestCorruptManifest`.

---

## D6 — `--top-k 0` silently became 3

*Severity: low.*

**Was.** `service.search(args.query, args.top_k or settings.num_search_results)`.
`0` is falsy, so asking for zero results returned three. `SearchService` already
raised `ValueError("top_k must be positive")` — the guard was simply
unreachable from the command line.

**Now.** `is None` distinguishes "not supplied" from "supplied as zero", and
argparse rejects anything below 1 at parse time.

**Tests.** `TestTopK`, parametrised over `0` and `-1`.

---

## N1 — Not a defect: pandas chained assignment in `assemble_corpus`

Filtering then assigning (`descriptions = descriptions[mask]` followed by
`descriptions["text"] = ...`) is the classic `SettingWithCopyWarning` shape, and
it was on the list.

**Evidence.** Under `warnings.simplefilter("always")`, building the corpus
raised **zero** warnings — the preceding `.copy()` makes the frame an owner, not
a view. The code is correct as written.

Recorded because an audit that lists only its hits is not reporting its
precision.

---

## Structural clean-up

Found by sweeping for files nothing reads, rather than by reading code.

| Removed | Why |
|---|---|
| `data/Abbreviations.xlsx` | Byte-equivalent duplicate of `abbreviations.csv` — verified identical: same 55 acronyms, zero differing expansions. The CSV takes precedence, so nothing ever read it. The `.xlsx` *loader* stays for deployments that supply one. |
| `data/project_mappings.csv` | Build output that had leaked into a source directory. The real one lives in `artifacts/`, which is where the code reads it from. |
| `.coverage`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `*.egg-info/` | Generated. Ignored by git, but they were sitting in the working tree. |

Two configuration defects surfaced in the same sweep:

- **`.gitignore` ignored by name, not by role.** `project_mappings*.csv` and
  `manifest.json` were unanchored, so they also swallowed
  `data/project_mappings.csv` and would have hidden any future `manifest.json`
  anywhere in the tree. Now scoped to `artifacts/`.
- **`Makefile` had `-mypy`** — a leading dash, meaning "ignore the exit code" —
  and `ci` was missing from `.PHONY`. Both were quiet ways for a gate to stop
  gating. `mypy` is now a hard failure locally and in CI.

---

## Related: two CI defects fixed just before this audit

Both were exposed by the first public run, and both are worth recording because
each had been passing dishonestly rather than passing.

- **mypy had never run.** It aborted with *"Package 'sbert_search' cannot be type
  checked due to missing py.typed marker"*, and `ci.yml` hid the failure behind
  `continue-on-error: true`. Adding the marker turned the gate on, and it
  immediately found three real type defects. The escape hatch is gone.
- **`python_version` was pinned to 3.10** while the matrix also runs 3.12, so on
  the 3.12 leg mypy read that interpreter's numpy stubs — which use PEP 695
  `type` statements — under 3.10 syntax rules and died on a parse error before
  reaching any project code. Unpinned, so each leg analyses under its own
  interpreter.
- **The secret scan scanned nothing.** `gitleaks-action` diffs
  `<before>^..<after>`; the first push contained the root commit, so `<before>^`
  was an unknown revision and the job exited non-zero having read **0 bytes**.
  It is now a pinned container scanning full history — the stronger check
  anyway, since a credential committed once and deleted later is still exposed.

---

## What this audit did not cover

Stated so the absence is not mistaken for a clean bill of health.

- **Relevance.** No labelled query set exists, so nothing here measures whether
  results are *good*. See [MODEL_CARD.md](MODEL_CARD.md).
- **The FAISS backend at runtime.** The ML extra is not installed in CI, so
  `FaissIndex` is exercised only through its shared contract with `NumpyIndex`,
  not against a real FAISS build.
- **The Mongo source at runtime.** Covered by unit tests against a fake; no
  integration test runs against a live database.
- **The Jenkinsfiles.** Reviewed by reading. They are Groovy running on a server
  this repository cannot stand up in CI, so their logic is unexecuted here.
- **Load and concurrency.** The API has never been run under concurrent traffic.
