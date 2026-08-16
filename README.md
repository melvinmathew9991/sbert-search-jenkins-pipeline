# SBERT Search Bar

Semantic search over a catalogue of data-science projects: SBERT sentence
embeddings indexed with FAISS, served by a FastAPI service behind a Streamlit
front end, rebuilt and deployed by Jenkins whenever the code or the upstream
data changes.

The pipeline's central promise is that **a change that breaks search cannot
reach production**. Everything in this repository is arranged around making that
promise true and testable.

That promise is worth stating precisely, because an audit found the gate
enforcing it was weaker than the sentence implied — one of its probes could not
fail. It can now. What the gate proves today is that the index is present,
consistent with its manifest, still finds what it should, and still
discriminates between a real query and noise. What it does **not** prove is that
results are *good*: there is no labelled relevance set yet, and
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) treats that as the project's most
important open gap. See [`docs/AUDIT.md`](docs/AUDIT.md) for the findings and
[`docs/ROADMAP.md`](docs/ROADMAP.md) for what closing it requires.

---

## Quick start

No database credentials and no model download are needed to run the whole
pipeline — the committed seed data in `data/` and the offline backends are
enough:

```bash
pip install -e '.[dev]'

export SEARCH_DATA_SOURCE=csv
export SEARCH_TEXT_BACKEND=simple
export SEARCH_EMBEDDING_BACKEND=hashing

sbert-search build --index-backend numpy
sbert-search search "credit card fraud detection"
```

```
1. [0.230] Credit Card Anomaly Detection using Autoencoders
2. [0.168] Data Science Project-TalkingData AdTracking Fraud Detection
3. [0.149] Time Series Analysis Project in R on Stock Market forecasting
```

To serve it over HTTP:

```bash
sbert-search serve                      # FastAPI on http://localhost:8000
curl 'localhost:8000/search?q=credit+card+fraud+detection'
```

```json
{"query":"credit card fraud detection","count":3,"results":[
  {"rank":1,"title":"Credit Card Anomaly Detection using Autoencoders","score":0.230}]}
```

Interactive docs are at `/docs`. For real semantic relevance, install the ML
stack and drop the three backend overrides:

```bash
make install-ml          # sentence-transformers, faiss, spacy, nltk + en_core_web_sm
cp .env.example .env     # then edit
sbert-search build
make api                 # FastAPI on http://localhost:8000
make ui                  # Streamlit on http://localhost:8501, in another shell
```

Or with Docker, which builds the index, serves it, and puts the UI in front:

```bash
docker compose up --build
```

## Commands

Every command signals its result through an **exit code**, so CI gates on the
process rather than on scraped log text.

| Command | Purpose | Exit codes |
|---|---|---|
| `sbert-search build` | Rebuild the index from the configured source | `0` ok, `1` failed |
| `sbert-search search "<query>"` | Query the built index | `0` ok, `1` failed |
| `sbert-search check-index` | Verify index/mappings/manifest agree | `0` ok, `1` inconsistent |
| `sbert-search validate` | **Deploy gate**: is the rebuilt index safe to ship? | `0` deploy, `3` do not deploy, `1` error |
| `sbert-search monitor` | Has upstream data drifted from production? | `0` no drift, `2` drift, `1` error |
| `sbert-search serve` | Run the FastAPI service | blocks until interrupted |

`make help` lists the developer shortcuts.

## HTTP API

| Route | Purpose |
|---|---|
| `GET /health` | Liveness. True as soon as the process is up. |
| `GET /ready` | Readiness. `503` while the index is missing or inconsistent. |
| `POST /reload` | Adopt an index built after this instance started. |
| `GET /index-info` | Which model, dimension, backend and build time are loaded. |
| `GET /search?q=&top_k=` | Ranked results. Empty is `200` with `count: 0`. |

Liveness and readiness answer different questions on purpose. The index is built
by a *separate* job, so an instance that starts first comes up alive-but-unready
and adopts the artifacts when they appear, rather than crash-looping. An
orchestrator that conflates the two will route traffic at an instance that
cannot answer.

## How it works

```
                  ┌──────────────┐
   MongoDB  ──────▶              │
   (or CSV seeds) │   assemble   │  descriptions + video topics -> one text field
                  │   corpus     │
                  └──────┬───────┘
                         ▼
                  ┌──────────────┐
                  │  normalise   │  clean, expand acronyms, lemmatise, drop stopwords
                  └──────┬───────┘
                         ▼
                  ┌──────────────┐
                  │    embed     │  SBERT all-MiniLM-L6-v2, L2-normalised
                  └──────┬───────┘
                         ▼
                  ┌──────────────┐
                  │  FAISS index │  IndexFlatIP over unit vectors == cosine
                  │  + manifest  │  manifest binds index <-> mappings <-> model
                  └──────┬───────┘
                         ▼
              validate ──┴── FastAPI ◀── Streamlit
```

The same `TextNormalizer` processes documents at build time and queries at
search time. If they diverged, query vectors would land in a different region of
the embedding space than the documents, and relevance would quietly collapse —
so the service refuses to load an index whose manifest records a different text
backend or embedding model than the current configuration.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the module layout,
[`docs/PIPELINE.md`](docs/PIPELINE.md) for the Jenkins jobs and their gates, and
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for what the model does and does not
do well.

## Configuration

All configuration is environment-driven with the `SEARCH_` prefix; see
[`.env.example`](.env.example) for the full list. The ones that matter most:

| Variable | Default | Notes |
|---|---|---|
| `SEARCH_DATA_SOURCE` | `csv` | `csv` (offline seeds) or `mongo` (production) |
| `SEARCH_MONGO_URI` | — | Required for `mongo`. Never commit it; Jenkins injects it from the `mongo-uri` credential |
| `SEARCH_EMBEDDING_BACKEND` | `sbert` | `hashing` is a non-semantic stand-in for CI only |
| `SEARCH_TEXT_BACKEND` | `spacy` | `simple` is a dependency-free approximation for CI only |
| `SEARCH_MIN_SCORE` | `0.0` | Drop hits below this cosine similarity |
| `SEARCH_VALIDATION_THRESHOLD` | `0.5` | Share of probes that must pass for a deploy |

> An index built with one embedding model or text backend **must** be queried
> with the same pair. This is enforced, not documented-and-hoped-for.

## Artifacts are build output, not source

`artifacts/` holds `search.index`, `project_mappings.csv` and `manifest.json`.
It is gitignored. The index is produced by the pipeline and published as a build
artifact; committing it means binary diffs on every rebuild, merge conflicts
nobody can resolve, and a file in git that can silently disagree with the model
that supposedly built it.

The `manifest.json` is what makes a mismatch detectable:

```json
{
  "embedding_model": "all-MiniLM-L6-v2",
  "dimension": 384,
  "num_vectors": 12,
  "normalized": true,
  "text_backend": "spacy",
  "titles_sha256": "…",
  "built_at": "2026-08-15T15:55:56+00:00"
}
```

Loading an index whose `titles_sha256` does not match the mappings raises
`IndexIntegrityError` instead of serving the wrong project for every query.

## Development

```bash
make install     # dev tooling + API, no ML stack
make lint        # ruff + mypy (all hard gates)
make test        # pytest (122 tests, ~4s, no network)
make ci          # exactly what CI runs
pre-commit install
```

The test suite runs the *real* pipeline against a fake data source, the hashing
embedder and the exact numpy index — no model download, no database, no network.
That is deliberate: a test stage slow enough to skip is a test stage that gets
skipped.

## Repository layout

```
src/sbert_search/
  config.py            typed settings, environment-driven
  cli.py               entry points; exit codes are the CI contract
  data/                sources (CSV | Mongo) and corpus assembly
  text/                normalisation shared by build and query
  embeddings/          SBERT (cached) and hashing backends
  index/               FAISS | numpy backends, manifest, integrity checks
  pipeline/            build, search, validate, monitor
  api/                 FastAPI service; schemas are the wire contract
  app/                 Streamlit front end (an HTTP client of the API)
jenkins/               Jenkinsfile.code_monitor, Jenkinsfile.data_monitor
docs/                  architecture, pipeline, model card, migration, audit, roadmap
tests/                 122 tests, offline
data/                  committed seed data (12 projects)
```

## Documentation

| Document | What it answers |
|---|---|
| [ARCHITECTURE](docs/ARCHITECTURE.md) | How the modules fit and why serving is a separate process |
| [PIPELINE](docs/PIPELINE.md) | The Jenkins jobs and the gates between them |
| [MODEL_CARD](docs/MODEL_CARD.md) | What the model does well, and what it cannot do |
| [AUDIT](docs/AUDIT.md) | Every defect found, the evidence, the fix, the test |
| [MIGRATION](docs/MIGRATION.md) | What changed from the course project, and why |
| [ROADMAP](docs/ROADMAP.md) | What is next, and what has to happen first |
| [CHANGELOG](CHANGELOG.md) | Version history |

## Provenance

This began as a ProjectPro course project and was rebuilt from the ground up —
package layout, configuration, index integrity, tests, Jenkins jobs and docs.
What changed and why, defect by defect, is recorded in
[`docs/MIGRATION.md`](docs/MIGRATION.md). The original course snapshots are kept
privately as the historical record and are not part of this repository.

The seed data under `data/` is a small sample of project titles and
descriptions, retained so the pipeline is runnable end to end without a
database.

## License

[MIT](LICENSE).
