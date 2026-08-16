# Roadmap

Ordered by what would most change the project's honesty about itself, not by
what is most interesting to build.

---

## 1. A relevance evaluation set — *the one that matters*

**The gap.** There is no labelled query set, so nothing measures whether results
are *good*. The deploy gate proves the index is not broken and, since the audit,
that it still discriminates. Neither notices a subtly worse model. As
[MODEL_CARD.md](MODEL_CARD.md) puts it: *a subtly worse model would pass every
probe.*

Until this exists, model and preprocessing changes are made blind, which is why
the rebuild deliberately did **not** change the model — normalisation and
ranking were fixed as bugs, not tuned as choices.

**The work.**

1. A labelled set of realistic queries with their relevant project(s).
2. Report recall@3, recall@10 and MRR on every build.
3. A regression gate: a build whose recall@3 drops more than a set margin below
   the deployed index does not ship.

**The constraint, before anyone starts.** The seed corpus is **12 projects**.
Recall@3 over 12 documents is close to saturated — picking 3 of 12 gives a
random baseline near 25% — so a 100-query set would be measuring almost nothing.
Doing this honestly means one of:

- widen the corpus first (see §2), then build the query set; or
- scope to ~30 queries, report confidence intervals, and state plainly what 12
  documents can and cannot support.

Building a 100-query harness against 12 documents would produce numbers that
look rigorous and mean very little. That failure mode is the reason this section
leads with the constraint instead of the metric.

## 2. Widen the corpus

Twelve projects is enough to exercise the pipeline and too few to evaluate
ranking. The Mongo source already supports a real catalogue; the CSV seeds are
deliberately small so the repository stays runnable offline. Growing the corpus
is a prerequisite for §1 being worth doing, and would also make
`SEARCH_MIN_SCORE` tunable against something real — at 12 documents the cosine
scores are not well separated enough to justify raising it above 0.

## 3. Weight the title separately from the description

Descriptions average ~2,900 characters against ~60-character titles, so a
project whose long description happens to overlap can outrank one whose title
matches the query exactly. Embedding title and body as two vectors and combining
the scores is the obvious improvement — and is only measurable once §1 exists.

## 4. Chunk documents past MiniLM's 256-word-piece limit

Most of a 2,900-character description is never seen by the model. Chunking and
taking a max-over-chunks score would use the full text. Same dependency on §1:
without a relevance metric there is no way to tell whether it helped.

## 5. Detect content drift, not just title membership

`monitor` diffs the *set of titles*. A description rewritten under an unchanged
title is invisible to it, so the index silently goes stale. Hashing the assembled
document text per title and diffing the hashes would close the gap, at the cost
of a monitor run that has to assemble the corpus rather than read a title list.

## 6. Exercise FAISS and Mongo in CI

Both have unit coverage through their shared contracts, and neither is run for
real: the ML extra is not installed in CI, and no integration test hits a live
database. A weekly job installing the full stack, building a FAISS index and
asserting it agrees with the numpy reference would close the larger of the two
gaps.

## 7. Authentication on the API

The service is unauthenticated. That is correct for something running on a
laptop or inside a private network, and wrong the moment it is exposed. Deferred
rather than dropped, because auth protecting a deployment that does not exist is
work spent on a hypothetical.

---

## Deliberately not planned

| Idea | Why not |
|---|---|
| Fine-tuning the embedding model | No evaluation set, so improvement could not be demonstrated. §1 first. |
| Swapping `IndexFlatIP` for IVF/HNSW | Exact search is correct and fast to ~10⁵ vectors. At 12, an approximate index would add failure modes and save nothing. |
| Query caching | No measured latency problem. The model load was the real cost and is already `lru_cache`d. |
| Multi-language support | The corpus is English. Nothing to serve. |
