# Plan

Challenge window: 25 Sep 2026 00:00 IST → 27 Sep 2026 23:59 IST (3 days).
5 submissions/day/team, reset daily (15 total across the challenge).

**Mid-challenge update from Amazon**: `candidate_pairs.tsv` is explicitly
scored on the final ranking now (independent of the leaderboard) — a smaller
candidate set per Source-1 entity ranks higher, since Amazon's real system
resolves entities across billions of records and blocking has to scale. The
real dataset backs this up: ~2.2M Source-1 / ~5M Source-2+3 records in train
alone. Use `shared/blocking.py` for candidate generation (vectorized,
document-frequency capped, hard per-entity cap) rather than a hand-rolled
inverted index -- a naive one won't scale and will blow past what's useful
for ranking anyway.

## Why 4 separate approaches instead of 4 pipeline stages

If we split by stage (one person on blocking, one on features, one on the
model, one on eval) we get a single pipeline and never find out whether a
totally different approach would've scored better — and if the one pipeline
has a weak link, the whole team is capped by it. Running 4 independent
approaches means:

- We get 4 real, comparable answers on the leaderboard by end of Day 1.
- No one is blocked waiting on someone else's stage to finish.
- We can ensemble/vote across whichever approaches turn out strongest on
  Day 2-3 (ensembling independently-built models is a cheap way to raise
  precision, which matters a lot under F_0.5).

The only shared piece is `shared/` (data loading, the F_0.5 scorer, and the
TSV writer) — that's infrastructure, not an approach, and skipping it would
just mean 4 people independently debugging the same TSV-formatting rules.

## Team assignment

| Member | Approach | Folder |
|---|---|---|
| Member 1 (dataset access / leader) | Rule-based fuzzy matching | `approaches/01_rule_based_fuzzy` |
| Member 2 | ML classifier on engineered features | `approaches/02_ml_classifier_features` |
| Member 3 | Embedding / bi-encoder similarity | `approaches/03_embedding_similarity` |
| Member 4 | Fine-tuned pairwise cross-encoder | `approaches/04_finetuned_pair_classifier` |

Swap names in as you assign — pick based on who's most comfortable with
classical string algorithms (1), sklearn/xgboost (2), embeddings/FAISS (3),
or fine-tuning transformers (4).

## Day 1 — build + first submission per approach

**Hour 0 (whoever has the dataset first, ~30-60 min):**
1. Team leader downloads the dataset from the portal, drops it into
   `dataset/train` and `dataset/test`, shares the raw files with the team
   (drive/zip — not git, see README).
2. Copy the organizer's `utils/validate_submission.py` into the repo (or
   note its path) so everyone can validate locally before uploading.
3. Sanity-check the harness: `python -m shared.tests`, then run
   `approaches/00_baseline_exact_match/run.py` against the real test set,
   validate its output, and **upload it as Submission #1**. This is a
   throwaway score — its only job is proving the full pipeline and file
   format are correct before anyone spends the day building.

**Hours 1-6ish: everyone builds their own approach in parallel**, independently:
- Own blocking strategy (each approach's docstring in `approaches/*/run.py`
  has a suggested starting point).
- Hold out a local validation split from `train/` (`shared.eval.train_val_split`)
  and score with `shared.eval.macro_f_beta` — this is what F_0.5 actually
  measures, so tune your threshold against it, not vibes. Remember: F_0.5
  punishes false-positive matches 2x harder than misses, so when in doubt
  favor a stricter threshold.
- Validate output format locally (`utils/validate_submission.py`) before
  spending a submission.

**As each approach becomes ready, submit it** — target order roughly
fastest-to-build first so we're not all uploading at 11:58pm:

| Submission | Approach | Owner |
|---|---|---|
| #1 | `00_baseline_exact_match` (sanity check) | whoever has the dataset first |
| #2 | `01_rule_based_fuzzy` | Member 1 |
| #3 | `02_ml_classifier_features` | Member 2 |
| #4 | `03_embedding_similarity` | Member 3 |
| #5 | `04_finetuned_pair_classifier` | Member 4 |

If someone finishes early with spare submission budget and another approach
is delayed, don't burn it on a marginal re-tune — hold it; there's no
carry-over but a wasted submission on approach A doesn't help approach D ship.

**End of Day 1: sync.** Fill in the scoreboard below with local F_0.5 (val
split) and public leaderboard score for all 5 submissions. Decide:
- Which 1-2 approaches look strongest → double down on Day 2.
- Whether an ensemble (e.g. union/intersection/voting across the top 2-3
  approaches' matches) is worth trying — likely yes, given F_0.5 rewards
  precision and independent models agreeing on a match is a strong precision
  signal.
- Whether any approach's blocking recall ceiling (check `candidate_pairs.tsv`
  vs ground truth) is the real bottleneck, independent of the matching model.

## Day 2-3 — iterate

Not detailed yet — depends entirely on Day 1 results. Likely shape: stop
building brand-new approaches, spend remaining ~10 submissions on
threshold/feature tuning for the 1-2 strongest approaches plus an ensemble
attempt, and start filling in `docs/Documentation_template.md` incrementally
rather than leaving it to the last hours.

## Scoreboard (fill in as submissions land)

| Approach | Local F_0.5 (val split) | Public leaderboard | Notes |
|---|---|---|---|
| 00 baseline exact match | | | sanity check only |
| 01 rule-based fuzzy | | | Real-data blocking recall ceiling ~29-90% depending on which blocking fix is checked out (see commit history) |
| 02 ML classifier | | | Running on Kaggle as of this writing (submit + validation runs in progress) |
| 03 embedding similarity | **0.5879** @ threshold=0.85 | not yet submitted | Ran full-scale on Kaggle T4 (`sentence-transformers/all-MiniLM-L6-v2`, HNSW index, `--local-validate`). **Recall ceiling: 396,113/441,365 = 89.75%** — by far the best of any approach, confirms embedding retrieval is the real recall escape hatch for the ~29% token-blocking ceiling. Avg candidates/entity: 20.0 (hit the cap). Full threshold sweep: 0.60→0.157, 0.65→0.177, 0.70→0.247, 0.75→0.373, 0.80→0.506, 0.85→**0.588**, 0.90→0.582. Note: 0.5879 is from a raw cosine-similarity cutoff, not a learned classifier — since recall ceiling is ~90%, there's real headroom left for a smarter precision layer (approach 4 rescoring these candidates, or an ensemble) rather than further threshold tuning alone. |
| 04 fine-tuned cross-encoder | pending | | In progress — inherits shared.blocking's recall ceiling (not fixed by this approach). Worth trying it rescoring approach 3's high-recall candidates instead of/in addition to blocking's, once its own numbers are in. |

**Suggested next step given the above**: approach 3's retrieval + approach 4's classifier is a natural retrieve-then-rerank combo — approach 3 solves recall, a trained scorer solves precision. Worth trying once approach 4 has real numbers, likely a better lever than more threshold tuning on any single approach.
