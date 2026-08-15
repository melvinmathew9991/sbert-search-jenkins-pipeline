# CI/CD pipeline

Two Jenkins jobs, one promise: **a change that breaks search does not reach
production.**

## Job 1 — `code_monitor` (`jenkins/Jenkinsfile.code_monitor`)

Triggered by a pull request against `stage`.

```
Checkout  ──▶ Environment ──▶ Quality ──▶ Unit Tests ──▶ Snapshot prod artifacts
                                                                  │
                                                                  ▼
                                                        Build Search Index
                                                                  │
                                                                  ▼
                                                        Validate Index
                                                         exit 0 │ exit 3
                                                                │      └──▶ error() — build fails, nothing ships
                                                                ▼
                                              VALIDATION_PASSED = 'true'
                                                                │
                                     Publish to Stage ──▶ Deploy to Production
                                     (both guarded by `when { VALIDATION_PASSED }`)
```

### The gate, precisely

```groovy
def status = sh(returnStatus: true, script: '"$VENV/bin/sbert-search" validate')
if (status == 0) {
    env.VALIDATION_PASSED = 'true'
} else if (status == 3) {
    error('[error] Change validation failed ... Refusing to deploy.')
} else {
    error("[error] Validation could not run (exit ${status}). Refusing to deploy.")
}
```

Three properties are deliberate:

1. **`error()`, not `currentBuild.result`.** `error()` aborts the build.
   Assigning `currentBuild.result = 'ABORTED'` only *labels* it — the original
   pipeline did that and then ran the deploy stage anyway.
2. **An exit code, not a log line.** The original ran `tail -n 1 log.txt` and
   string-matched it, so any extra output could change the deploy decision.
3. **A third state.** "Validation could not run" is treated as failure. A gate
   that cannot run has not passed.

Deploy stages *also* carry `when { expression { env.VALIDATION_PASSED == 'true' } }`.
Two independent guards means a future edit that swallows the first failure still
does not ship.

### What validation actually checks

`sbert-search validate` (`pipeline/validate.py`) diffs the new mappings against
the deployed ones and probes the rebuilt index:

| Situation | Probe | Must hold |
|---|---|---|
| Projects added | sample up to 5, search each by its own title | found |
| Projects removed | sample up to 5, search each by its own title | **not** found |
| Nothing changed | sample existing projects + one control query | found / not found |

The control query is a sentence matching no real project. If the index returns
it as a hit, the index is not discriminating and must not ship.

The score is the fraction of probes that behaved correctly; deployment requires
`score > SEARCH_VALIDATION_THRESHOLD` (default `0.5`). **Zero probes is a
failure, not a pass** — nothing verified means nothing certified.

Sampling is seeded, so a given diff validates identically on a retry.

## Job 2 — `data_monitor` (`jenkins/Jenkinsfile.data_monitor`)

Runs nightly (`cron('H 2 * * *')`) against the production database.

```
Checkout ──▶ Environment ──▶ Fetch deployed mappings ──▶ Check drift
                                                          exit 0 │ exit 2
                                                       no change │ drift
                                                                 ▼
                                                        Open a retraining PR
```

It **never deploys**. On drift it opens a pull request against `stage`, which
triggers `code_monitor` — so a data change passes through the same build,
validation and deploy gates as a code change. That is the point: retraining
triggered by data is still a change to what production serves.

An empty commit is sufficient, because the rebuild reads its data from the
source of truth rather than from anything carried in the commit.

## Credentials

| Credential ID | Type | Used by | For |
|---|---|---|---|
| `github-credentials` | Username/password (PAT) | both | clone, push, PR |
| `mongo-uri` | Secret text | `data_monitor` | `SEARCH_MONGO_URI` |
| `artifact-store-url` | Secret text | both | fetching deployed mappings |

All are injected via `withCredentials`, so Jenkins masks them in console output.
No secret appears in a build parameter, a URL or the repository.

> The original passed a GitHub PAT as a build parameter and embedded it in the
> clone URL, and hardcoded the MongoDB URI in `src/dataset.py`. Those
> credentials are in git history and must be rotated — see `MIGRATION.md`.

## Environment in CI

`code_monitor` sets `SEARCH_DATA_SOURCE=csv` deliberately: the build runs
against the committed seeds, so it is reproducible, needs no database secret,
and cannot be broken by an upstream data change landing mid-build. `data_monitor`
is the only job that talks to Mongo, and only to compare titles.

## Portable CI (`.github/workflows/ci.yml`)

Jenkins owns deployment; GitHub Actions gives every push the same lint, type and
test gates without needing an agent. It installs no ML dependencies — the
pipeline is exercised with the hashing embedder and the numpy index — plus a
`gitleaks` secret scan. Runs in well under a minute.

## Local equivalent

```bash
make ci     # lint + tests + a full offline build/check/validate cycle
```

## Failure modes and what happens

| Failure | Detected by | Result |
|---|---|---|
| Lint or type error | `Quality` stage | build fails, no deploy |
| Broken code | `Unit Tests` (84 tests) | build fails, no deploy |
| Corpus source unreachable/malformed | `MissingDataError` in build | build fails, no deploy |
| Index/mappings out of sync | `check-index` integrity guard | build fails, no deploy |
| Rebuilt index does not find added projects | `validate` → exit 3 | `error()`, no deploy |
| Removed projects still searchable | `validate` → exit 3 | `error()`, no deploy |
| Index returns everything indiscriminately | control probe → exit 3 | `error()`, no deploy |
| Validation itself crashes | non-0/3 exit | `error()`, no deploy |
| Upstream data changed | `monitor` → exit 2 | retraining PR opened |
| Bad index somehow deployed | app integrity check | app refuses to serve, shows the mismatch |
