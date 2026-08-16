# Migration notes: what changed from the course project, and why

The original is a ProjectPro course project, kept unmodified outside this
repository as three snapshots of one codebase: `main`, `stage` and `prod`, of
which `stage` and `prod` were byte-identical apart from
`jenkinsfiles/data_monitor`. It is not redistributed here, so the quotations
below are the record. This document accounts for every substantive change, so a
reviewer can check the reasoning rather than take the rewrite on trust.

Findings are ordered by severity.

---

## 1. The deploy gate did not stop a deploy — *correctness, critical*

**Was.** `jenkinsfiles/code_monitor` decided whether to ship by scraping its own
log:

```groovy
def validationLine = sh(returnStdout: true, script: "tail -n 1 log.txt").trim()
if (validationLine.contains("CHANGE VALIDATION: SUCCESS")) {
    ...
} else {
    currentBuild.result = 'ABORTED'      // labels the build; does NOT stop it
}
```

`currentBuild.result = 'ABORTED'` marks a build without halting it, so
`stage("Deploy Changes to Production")` ran regardless. The pipeline's entire
purpose — never ship a change that breaks search — did not hold.

A second, quieter problem: the decision depended on the *last line of a log
file*. Any extra output — a warning, a progress bar, a stray `print` — changed
the deploy decision.

**Now.** `sbert-search validate` exits `0` (deploy) or `3` (do not deploy).
Jenkins reads the exit code, calls `error()` on failure — which does abort the
build — and the deploy stage additionally carries
`when { expression { env.VALIDATION_PASSED == 'true' } }`, so it cannot run even
if a future edit swallows an earlier failure.

> This fix was applied to the original snapshots on 2026-08-15 and is carried
> forward here.

## 2. Live database credentials in source — *security, critical*

**Was.** `src/dataset.py:6` opened a client against a literal connection string
containing a real username and password:

```python
conn = MongoClient("mongodb+srv://<user>:<password>@<cluster>.mongodb.net/...")
#                                  ^^^^^^ ^^^^^^^^^^ real values, committed
```

A GitHub personal access token was also pasted into `tutorial.md`. Both are
redacted here on purpose — quoting them in this document would republish them.
The live values are in the original snapshots and in git history.

**Now.** The URI is `SEARCH_MONGO_URI`, typed as pydantic `SecretStr` so it does
not appear in logs or reprs (there is a test for that). Jenkins injects it from
the `mongo-uri` credential inside a `withCredentials` block, so it is masked in
console output. `gitleaks` runs in pre-commit and in CI.

**Action required from the repository owner:** these credentials are in the git
history of the original repository and must be treated as compromised —
**rotate the MongoDB password and revoke the GitHub PAT**. Removing them from
the current tree does not undo the exposure.

## 3. Search results were not ranked — *ML correctness, high*

**Was.** `src/query_search.py:55-57`:

```python
top_k = index.search(query_vector, top_k)
top_k_ids = top_k[1].tolist()[0]
top_k_ids = list(np.unique(top_k_ids))   # sorts ascending by id
```

FAISS returns hits already ordered by descending similarity. `np.unique` sorts
them **by corpus position**, so the displayed order had nothing to do with
relevance. The similarity scores were discarded entirely, so there was no way to
tell a strong match from a weak one.

**Now.** `SearchService.search` preserves the index's ordering, dedupes stably,
returns the score with each hit, and assigns an explicit 1-based `rank`. A
regression test inserts vectors so that the best match is last in corpus order —
a position sort would fail it.

## 4. Inner-product index over un-normalised vectors — *ML correctness, high*

**Was.** `engine.py:64` built `faiss.IndexFlatIP` (inner product) and fed it raw
SBERT output. Inner product over un-normalised vectors is **not** cosine
similarity: it scales with vector magnitude, so long documents outrank short
relevant ones.

**Now.** Embeddings are L2-normalised at build and query time
(`normalize_embeddings=True`), which makes `IndexFlatIP` compute exact cosine
similarity. `Manifest.normalized` records it. `test_normalization_makes_inner_product_length_invariant`
demonstrates the difference: the same data returns the wrong top hit without
normalisation and the right one with it.

## 5. Index and mappings could silently disagree — *ML correctness, high*

**Was.** `output/search.index` and `data/project_mappings.csv` were two
independent committed files, joined only by row position. If one was rebuilt and
the other was not, every query returned the wrong project — while the service
stayed up and looked healthy.

**Now.** `manifest.json` records the row count, embedding model, dimension, text
backend and a SHA-256 of the titles in order. `load_index` refuses a mismatch
with `IndexIntegrityError`. Verified end to end: with an 11-row mappings file
against a 12-vector index, `sbert-search validate` exits 1 with
*"The two are out of sync - rebuild the index."*

## 6. The test stage tested nothing — *process, high*

**Was.** The pipeline ran:

```bash
python -m unittest discover -s test -p "test*.py"
```

The directory is `tests`, not `test`. `unittest discover` on a nonexistent path
found zero tests and exited 0 — a green stage that verified nothing. Even had
the path been right, `tests/testing.py` did not match `test*.py`, and its four
tests were `assert True`.

**Now.** 84 pytest tests covering normalisation, assembly, index semantics,
ranking, integrity, search, the validation gate and drift detection. They run in
about 3 seconds with no network and no model download, so the gate is fast
enough to actually keep.

## 7. Import-time side effects — *architecture, medium*

**Was.** `src/query_search.py:30` called `dataset.get_abbreviations()` at module
import, which opened a MongoDB connection. Importing the module — in the app, in
a test, in the validation script — required a reachable database.

**Now.** Nothing connects at import. `MongoDataSource` opens its client lazily
and reuses it; `SearchService` is constructed explicitly with its collaborators.

## 8. The model was reloaded on every call — *performance, medium*

**Was.** `create_embeddings` called `SentenceTransformer('all-MiniLM-L6-v2')`
inside the function, so every query re-loaded the model from disk — or
re-downloaded it on a cold cache.

**Now.** `@lru_cache` on the loader; one load per process. spaCy is loaded once
too, with the parser and NER disabled since only the lemmatiser is used, and
NLTK stopwords download once on first use rather than on every import.

## 9. Errors were printed and swallowed — *robustness, medium*

**Was.** Roughly twenty functions followed this shape:

```python
try:
    ...
except Exception as e:
    print(e)          # implicitly returns None
else:
    return result
```

A missing column produced `None`, which surfaced later as an `AttributeError` on
a `NoneType` — far from the real cause. `engine.py` wrapped everything in a bare
`except: sys.exit(-1)`, so every distinct failure looked identical in the build
log.

**Now.** Validation happens at the boundary and raises `MissingDataError` or
`IndexIntegrityError` with the offending file or column named. The only broad
handler is the CLI's top-level one, which converts an exception into a logged
message and an exit code.

## 10. Container did not match what was tested — *packaging, medium*

**Was.** The Dockerfile used `python:3.8.2-slim-buster` while the Jenkins conda
environment used Python 3.10 — the tested interpreter was not the shipped one.
The image copied `app.py`, `engine.py`, `style.css` and the logo, but **not**
`src/`, so `from src import ...` failed at runtime; the app only worked via the
compose bind mount. `docker-compose.yml` also mounted `./test`, a directory that
does not exist.

**Now.** Python 3.10 throughout, the package is installed properly, the spaCy
model is baked in, a non-root user runs the app, and a `HEALTHCHECK` makes a
container that starts but cannot serve detectable. Compose builds the index into
a named volume before starting the app.

## 11. Data drift was detected but never scheduled — *process, medium*

**Was.** `jenkinsfiles/data_monitor` had no trigger, so drift was noticed only
when someone ran the job by hand. It also communicated through
`log.txt` string matching, and stage/prod had drifted apart
(`credentialsId: "github-credential"` vs `"github-credentials"`, job
`update-searchbar` vs `job-update-searchbar`) — one of them was broken and
nobody knew which.

**Now.** A `cron('H 2 * * *')` trigger, an exit-code contract (`2` = drift), and
a single set of names. On drift it opens a **pull request** rather than
deploying, so a data change goes through the same validation gates as a code
change.

## 12. Build artifacts were committed — *hygiene, low*

**Was.** `output/search.index` was tracked in git. Every rebuild was a binary
diff, two people could commit conflicting indexes, and the tracked file could
disagree with the model that produced it.

**Now.** `artifacts/` is gitignored and published by the pipeline
(`archiveArtifacts … fingerprint: true`).

## 13. Abbreviations lived in a binary spreadsheet — *hygiene, low*

**Was.** `Abbreviations.xlsx` — not diffable, so a change to the
abbreviation table was invisible in review, despite being a change that affects
search results.

**Now.** Converted to `data/abbreviations.csv` (55 rows, unchanged content).

The spreadsheet was carried alongside the CSV for a while, then removed once the
two were shown to be identical — same 55 acronyms, zero differing expansions —
which made it 15 KB of binary that nothing read, since the CSV takes precedence.
The loader still accepts an `.xlsx` if no CSV is present, so a deployment
supplying the original spreadsheet keeps working; the repository just no longer
ships a redundant copy of its own seed data.

---

## Corrected observation

An early reading of this data suggested `project_description.csv` held ~745
projects against a 12-vector index, implying a stale artifact. That was wrong:
`wc -l` was counting newlines *inside* quoted description fields. The file holds
**12 projects** with descriptions averaging ~2,900 characters, all 234 topic rows
map onto those same 12 titles, and the committed index was correct.

## Deliberately not changed

- **The relevance model.** Still `all-MiniLM-L6-v2` with the same corpus
  construction. Normalisation and ranking are bug fixes, not model changes; a
  model swap belongs in its own experiment with an evaluation set behind it.
- **The branch topology.** `main` / `stage` / `prod` with PR-triggered promotion
  is unchanged.
- **`tutorial.md` and `notes.md` in the original snapshots.** Left as the course
  record, including their description of the unguarded pipeline.

## Known gaps

- **No relevance evaluation set.** The validation gate proves the index is not
  broken (a project can be found by its own title, a nonsense query is not
  matched). It does *not* measure whether results are **good**. A labelled
  query→relevant-project set scored with recall@k and MRR is the highest-value
  next step, and it is what would let the model itself be changed with
  confidence. Tracked in `docs/MODEL_CARD.md`.
- **`load_search_service` re-reads the abbreviation table** from the data source
  on every construction. Fine for a cached Streamlit resource; worth caching if
  the service is ever used per-request.
- **No index versioning or rollback.** Artifacts are published per build, but
  there is no one-command "serve the previous index" path.
