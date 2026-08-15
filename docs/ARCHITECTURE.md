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
└── app/
    └── streamlit_app.py  UI. Caches the service; renders integrity errors.
```

Dependencies point one way: `app` and `cli` → `pipeline` → `index`/`embeddings`/
`text`/`data` → `config`. Nothing lower imports anything higher.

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
```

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
_write_artifacts()        stage in a temp dir, then move everything into place
```

The final step matters: a crash mid-build cannot leave a fresh index paired with
stale mappings, because nothing moves until all three files exist. There is a
test that kills the embedder mid-build and asserts the previous artifacts are
untouched.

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
than serving results it cannot vouch for. The Streamlit app renders that as a
"not serving until rebuilt" state — a visible outage is the correct response to
silently wrong answers.

## Testing strategy

| Layer | How it is tested |
|---|---|
| `text/` | pure functions; idempotence, degenerate inputs, no-mutation |
| `data/assembly` | schema, joins, dedupe, blank titles, index alignment |
| `index/` | ranking order, top-k capping, dimension guards, manifest tampering |
| `pipeline/` | full build→search→validate→monitor with fakes |
| gates | added-findable, removed-not-findable, vacuous-pass refusal, determinism |

84 tests, ~3 seconds, no network. The offline backends exist precisely so this
is true — a slow test stage is one that gets skipped under deadline.
