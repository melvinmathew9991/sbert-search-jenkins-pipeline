# Architecture

## Design rules

Three rules explain most of the structure:

1. **No import-time side effects.** Importing any module must not open a
   connection, read a file or load a model. This is what lets the test suite run
   offline in seconds and what stopped the app from requiring a database just to
   start.
2. **Every collaborator is injectable.** `build_index` and `SearchService` take
   their data source, embedder and normaliser as arguments. Production wires up
   Mongo + SBERT + FAISS; tests wire up a fake source + hashing embedder + numpy
   index; the *same code path* runs in both.
3. **Fail at the boundary, loudly.** Inputs are validated where they enter, and
   a violation raises with the offending file or column named. The only broad
   exception handler is the CLI's, which turns a failure into an exit code.

## Module map

```
src/sbert_search/
├── config.py           Settings (pydantic-settings). Single source of truth for
│                       paths, model choice, backends, thresholds. SecretStr for
│                       the Mongo URI.
├── logging_setup.py    One stdout handler, levelled. Replaces print().
├── cli.py              Entry points. Exit codes are the CI contract.
│
├── data/
│   ├── sources.py      ProjectDataSource protocol; CsvDataSource (offline seeds)
│   │                   and MongoDataSource (lazy client). Column validation.
│   └── assembly.py     Raw frames -> the corpus that gets embedded. Pure, no I/O,
│                       never mutates its inputs.
│
├── text/
│   └── preprocess.py   TextNormalizer: one normalisation used by BOTH the corpus
│                       and the query. spacy | simple backends.
│
├── embeddings/
│   └── backends.py     Embedder protocol; SBertEmbedder (lru_cached model) and
│                       HashingEmbedder (deterministic, no download). l2_normalize.
│
├── index/
│   └── vector_index.py VectorIndex protocol; FaissIndex and NumpyIndex.
│                       Manifest + load_index integrity checks.
│
├── pipeline/
│   ├── build.py        assemble -> normalise -> embed -> index -> write atomically
│   ├── search.py       SearchService; load_search_service reads artifacts + guards
│   ├── validate.py     The deploy gate. Returns a ValidationReport.
│   └── monitor.py      Data drift. Returns a DriftReport.
│
├── api/
│   ├── app.py          FastAPI factory. Owns the loaded SearchService, keeps
│   │                   liveness and readiness distinct, serves /search.
│   ├── schemas.py      The wire contract, declared separately from the internal
│   │                   dataclasses so a refactor cannot silently change JSON.
│   └── asgi.py         `uvicorn sbert_search.api.asgi:app`
│
└── app/
    └── streamlit_app.py  UI. An HTTP client of the API; holds no index.
```

Dependencies point one way: `app` → `api` (over HTTP) and `api`/`cli` →
`pipeline` → `index`/`embeddings`/`text`/`data` → `config`. Nothing lower
imports anything higher.

## Why serving is a separate process

The UI used to load the index into the Streamlit process. Two things were wrong
with that. The search path could only be exercised through a browser, so there
was no way to assert that a query returns the right JSON. And every UI replica
carried its own copy of the index, so scaling the interface meant scaling
memory that had nothing to do with the interface.

```
        ┌──────────────┐   HTTP    ┌──────────────┐
        │  Streamlit   │ ────────▶ │   FastAPI    │
        │  (no state)  │ ◀──────── │  /search     │
        └──────────────┘   JSON    └──────┬───────┘
                                          │ loads once at startup
                                   ┌──────▼───────┐
                                   │  artifacts/  │  written by `build`
                                   └──────────────┘
```

`/health` and `/ready` are deliberately different questions. Liveness is true as
soon as the process starts; readiness is false while the index is missing,
mid-rebuild or inconsistent with its manifest. An orchestrator that treats them
as one will route traffic at an instance that cannot answer.

A failed load does not kill the process. The index is produced by a separate
Jenkins job, so an instance that starts before the first build comes up
**unready** and adopts the artifacts later via `POST /reload`, instead of
crash-looping until the build happens to finish.

## The two protocols that carry the design

```python
class ProjectDataSource(Protocol):
    def get_project_descriptions(self) -> pd.DataFrame: ...
    def get_project_topics(self) -> pd.DataFrame: ...
    def get_abbreviations(self) -> pd.DataFrame: ...

class VectorIndex(Protocol):
    @property
    def dimension(self) -> int: ...
    @property
    def size(self) -> int: ...
    def add(self, vectors: np.ndarray) -> None: ...
    def search(self, query: np.ndarray, top_k: int) -> list[SearchHit]: ...
    def save(self, path: Path) -> None: ...
    @classmethod
    def resolve_path(cls, base: Path) -> Path: ...
```

`resolve_path` is there because the backends do not agree on a filename: FAISS
writes exactly the path it is given, while `np.save` appends `.npy`. Callers
that assumed the configured name were reporting `search.index` for builds that
had produced `search.npy`. The backend now answers that question itself.

`NumpyIndex` is not a toy: it is exact brute-force inner product, correct for
any corpus this size, and it doubles as the reference implementation that the
FAISS backend must agree with.

## Build sequence

```
source.get_*()            three raw frames, columns validated
      │
assemble_corpus()         join topics onto descriptions; drop blank/duplicate
      │                   titles; reset the index so position == vector row
      │
build_abbreviation_map()  normalise both sides so keys match real tokens
      │
normalizer.normalize_many()   clean -> expand acronyms -> lemmatise -> destop
      │
embedder.encode()         (n, dim) float32, L2-normalised
      │
index.add()               IndexFlatIP over unit vectors == cosine
      │
build_manifest()          model, dim, count, sha256(titles), backend, built_at
      │
_write_artifacts()        stage in a temp dir, then move into place, manifest last
```

The final step matters, and it is worth being exact about what it guarantees.
Everything is written to a temp directory first, so a build that fails *before*
the move — the common case, since embedding is the slow and fragile part —
cannot touch the deployed artifacts at all. A test kills the embedder mid-build
and asserts the previous mappings are byte-identical afterwards.

What staging cannot give is a single atomic swap: three files cannot be moved as
one operation. So the move is **ordered**, manifest last. Every reader reaches
the index through the manifest, so until the manifest is replaced the old build
still governs; and if the process dies between moving the mappings and moving
the manifest, the stale manifest's `titles_sha256` disagrees with the new
mappings and the pair is *refused at load time* rather than served as though the
build had finished. That path is tested too, by failing the manifest's move. The
property is failure-atomic, not atomic, and the manifest is what converts a
partial write into a loud error instead of a silent one.

## Query sequence

```
query text
   │  same TextNormalizer instance as the build (enforced via the manifest)
   ▼
normalize()  ──▶ ""?  ──▶ return []       (query was all stopwords)
   │
embedder.encode([query])      unit vector
   │
index.search(vector, top_k)   hits, already ordered by descending score
   │
filter min_score, stable dedupe by title, assign 1-based rank
   ▼
[SearchResult(rank, title, score), ...]
```

Ranking is preserved from FAISS through to the UI. The original sorted these ids
with `np.unique`, which returned results in corpus order instead.

## The integrity contract

An index is only meaningful alongside the exact titles and model it was built
from. `manifest.json` binds them:

| Field | Guards against |
|---|---|
| `titles_sha256` | mappings rebuilt without the index (or vice versa) |
| `num_vectors` | truncated or partially written artifacts |
| `embedding_model` | querying a MiniLM index with a different model |
| `text_backend` | documents normalised one way, queries another |
| `dimension` | a vector-shape mismatch reaching FAISS |
| `normalized` | reasoning about whether scores are cosine |

`load_search_service` checks all of them and raises `IndexIntegrityError` rather
than serving results it cannot vouch for. The API turns that into a `503` on
`/ready` and `/search`, and the UI renders it as a "not serving until rebuilt"
state — a visible outage is the correct response to silently wrong answers.

A damaged manifest is part of the same contract: malformed JSON, a payload that
is not an object, and a missing field all raise `IndexIntegrityError` naming
what is wrong and the command to run, rather than escaping as a
`JSONDecodeError` or a `TypeError` from the dataclass constructor.

## Testing strategy

| Layer | How it is tested |
|---|---|
| `text/` | pure functions; idempotence, degenerate inputs, no-mutation |
| `data/assembly` | schema, joins, dedupe, blank titles, index alignment |
| `index/` | ranking order, top-k capping, dimension guards, manifest tampering |
| `pipeline/` | full build→search→validate→monitor with fakes |
| `api/` | the real ASGI app over a real index; status codes and JSON shape |
| gates | added-findable, removed-not-findable, discrimination, vacuous-pass refusal, determinism |

122 tests, ~4 seconds, no network. The offline backends exist precisely so this
is true — a slow test stage is one that gets skipped under deadline.

Two of those tests exist because the thing they check was once asserted in prose
and turned out to be false: the deploy gate's discrimination probe could not
fail, and the build reported an index file it had never written. Anything this
document claims about behaviour should have a test named after it.
