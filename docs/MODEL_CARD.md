# Model card — SBERT project search

## Overview

| | |
|---|---|
| **Task** | Semantic retrieval: free-text query → ranked data-science projects |
| **Model** | `all-MiniLM-L6-v2` (Sentence-Transformers), used as-is, not fine-tuned |
| **Embedding dim** | 384, L2-normalised |
| **Index** | FAISS `IndexFlatIP` — exact inner product over unit vectors = cosine |
| **Corpus** | 12 projects (seed data); each document is title + learn + description + video topics + domain |
| **Score range** | cosine similarity in [-1, 1]; in practice ~[0, 0.8] |

## Intended use

Ranking a small catalogue of data-science projects for a search bar, where
recall of *approximately* the right projects matters more than exact ordering
between two similar hits.

**Not intended for:** factual question answering, cross-lingual search,
retrieval over a catalogue orders of magnitude larger without revisiting the
index type, or any decision with consequences for a person.

## How a document is built

```
text = title + learn + description + topics + domain
```

then normalised: camel-case split → lowercase → punctuation and digits stripped
→ acronyms expanded from a 55-entry table (`ANN` → `Artificial Neural Network`)
→ lemmatised → stopwords removed (spaCy ∪ NLTK).

Queries pass through the **identical** normaliser. The manifest records which
text backend built the index, and the service refuses to load an index built
with a different one — a build/query mismatch degrades relevance silently, which
is the hardest kind of failure to notice.

## Known limitations

- **Descriptions dominate.** They average ~2,900 characters against a ~60
  character title. A query matching title wording can still be outranked by a
  project whose long description happens to overlap more. Weighting the title
  separately, or embedding title and body into two vectors, is the obvious
  improvement.
- **MiniLM truncates at 256 word pieces.** Most of a 2,900-character description
  is never seen by the model. Chunking documents and taking a max-over-chunks
  score would use the full text.
- **Acronym expansion is append-only and whole-token.** `ML` inside `HTML` is
  correctly ignored, but `ML` written as `M.L.` is missed after punctuation
  stripping.
- **Small corpus.** With 12 projects, cosine scores are not well separated;
  `SEARCH_MIN_SCORE` should be tuned against real queries before being raised
  above 0.
- **No personalisation, no popularity signal, no click feedback.** Ranking is
  purely semantic similarity.

## Evaluation — the honest picture

**There is no relevance evaluation set, and this is the most important gap in
the project.**

What exists is a *correctness* gate (`sbert-search validate`), which checks that:

- a newly added project is findable by its own title;
- a removed project is no longer findable;
- a meaningless control sentence scores **below the mean** of the genuine title
  probes — i.e. the index still tells signal from noise.

The third check is relative rather than an absolute score floor because cosine
scale depends on the embedding backend: the same control sentence scores 0.218
under `hashing-256` and 0.352 under `hashing-64` on this corpus, against genuine
minimums of 0.283 and 0.297. Any fixed threshold is either too loose for one or
a false alarm for the other.

It is worth knowing that this check previously could not fail at all — it asked
whether the control sentence appeared among the returned *titles*, which no
project is titled. See [AUDIT.md](AUDIT.md) §D1.

That is enough to catch a broken, stale or collapsed index. It says **nothing**
about whether results are *good* — a subtly worse model would still pass every
probe.

### What to build next

1. A labelled set of ~100 realistic queries with their relevant project(s).
2. Report recall@3, recall@10 and MRR on every build.
3. Add a regression gate: a build whose recall@3 drops more than a set margin
   below the deployed index does not ship.

Until (3) exists, model or preprocessing changes are being made blind, which is
why this rebuild deliberately did **not** change the model — normalisation and
ranking were fixed as bugs, not as tuning.

## Operational characteristics

| | |
|---|---|
| Index build | seconds for 12 projects; dominated by model load |
| Model load | once per process (`lru_cache`); previously once per query |
| Query latency | single 384-d encode + exact scan over 12 vectors |
| Index size | ~18 KB (12 × 384 × 4 bytes + overhead) |
| Scaling | `IndexFlatIP` is exact and linear; fine to ~10⁵ vectors, then move to IVF/HNSW |

## Reproducibility

A build is described by its manifest: embedding model, dimension, vector count,
normalisation flag, text backend, index backend, `sha256` of the ordered titles,
and build timestamp. Two builds from the same corpus and settings produce the
same index; `check-index` verifies the artifacts on disk agree with it.

The `hashing` embedding backend is deterministic (BLAKE2b, not Python's salted
`hash()`), so CI results are stable across runs and machines. It is **not
semantic** and must never be used in production.

## Data

- Source: MongoDB `MainDB` (`project_description`, `project_topics`,
  `Abbreviations`), or the committed CSV seeds in `data/`.
- Seeds: 12 projects, 234 topic rows, 55 abbreviations.
- No personal data. Project descriptions are public marketing copy.
- Drift is monitored nightly on title set membership only — a *rewritten*
  description that keeps its title is not currently detected. Hashing the
  document text would close that gap.
