# Amazon ML Challenge 2026 — Business Entity Resolution

Match business records across 3 noisy sources (Source 1 = deduplicated
reference, Source 2 + Source 3 = records to match against it). Full problem
statement and challenge guidelines are in [`docs/`](docs/).

Scored on **macro-averaged F_0.5** (precision weighted 2x over recall,
singletons included). See `docs/problem_statement.pdf` for the exact rules —
in particular: no external data/API lookups (instant disqualification), final
model must be MIT/Apache-2.0 licensed and <=8B parameters, and every Source 1
test entity must appear in the submission.

**Update from Amazon (25 Sep, mid-challenge email — see `docs/`)**:
`candidate_pairs.tsv` is explicitly part of final ranking now, independent of
the leaderboard. Blocking has to scale (Amazon resolves entities across
billions of records) and **a smaller candidate set per Source-1 entity ranks
higher**. This isn't just a style preference — the real dataset is ~2.2M
Source-1 / ~5M Source-2+3 records in train alone (similar in test), so a
naive blocking implementation that doesn't cap candidates per entity will
also just be too slow/memory-heavy to finish. All approaches should generate
candidates through `shared/blocking.py` (vectorized, document-frequency
capped, hard per-entity cap) rather than a hand-rolled inverted index — see
that module's docstring for why.

## Strategy

Rather than one team-wide pipeline, we're running **4 independent
approaches in parallel** (one per member) so we get 4 genuinely different
answers to compare instead of 4 people polishing different stages of the
same idea:

| # | Approach | Folder |
|---|----------|--------|
| 1 | Rule-based fuzzy matching (no trained model) | [`approaches/01_rule_based_fuzzy`](approaches/01_rule_based_fuzzy) |
| 2 | Classical ML classifier on engineered similarity features | [`approaches/02_ml_classifier_features`](approaches/02_ml_classifier_features) |
| 3 | Embedding / bi-encoder similarity (nearest neighbor) | [`approaches/03_embedding_similarity`](approaches/03_embedding_similarity) |
| 4 | Fine-tuned pairwise classifier (cross-encoder) | [`approaches/04_finetuned_pair_classifier`](approaches/04_finetuned_pair_classifier) |

Approach 0 (`approaches/00_baseline_exact_match`) is not a real attempt — it's
a working exact-match baseline whose only job is to prove the full
load -> match -> write -> validate -> upload pipeline before anyone spends
the day building. See [`PLAN.md`](PLAN.md) for the day-by-day plan, who owns
what, and how the 5 daily submissions are allocated.

Everyone uses the same `shared/` helpers so local validation scores are
apples-to-apples comparable across the 4 approaches.

## Results so far

Local validation = macro F_0.5 on a 20% held-out split of train (441,365
Source-1 entities), via each approach's `--local-validate`.

**Approach 6 (approach 5's siamese retrieval + a multilingual cross-encoder
reranker) is our best: 0.9686 at threshold 0.76** on 100k held-out entities.
Stage 1 is approach 5's fine-tuned bi-encoder + IVF (K=10: 95.7% of true
pairs retrieved, 87% of entities fully reachable). Stage 2 is
distilbert-base-multilingual-cased trained on stage 1's own top-10 candidates
for 120k train entities (1.2M pairs, i.e. the hard negatives it faces at test
time). Final score = 0.7 x cross-encoder P(match) + 0.3 x cosine; Jaro-Winkler
got zero weight. Kaggle T4 run (`kaggle_kernel_approach6/`), ~6.5h.

| K | pair recall | entities fully reachable | best F_0.5 |
|---|---|---|---|
| 5 | 0.8732 | 0.6844 | 0.9584 |
| 8 | 0.9503 | 0.8516 | 0.9681 |
| **10** | 0.9569 | 0.8700 | **0.9686** |

| threshold | 0.76 | 0.80 | 0.84 | 0.88 | 0.92 | 0.96 |
|---|---|---|---|---|---|---|
| macro F_0.5 (exclusive) | **0.9686** | 0.9684 | 0.9678 | 0.9663 | 0.9531 | 0.8379 |

Unlike approach 5, extra candidates now pay off (K=10 > K=5): the
cross-encoder separates look-alikes that cosine could not, so F is close to
the retrieval ceiling.

Approach 5 (country blocking + fine-tuned multilingual BERT embeddings +
FAISS IVF + Jaro-Winkler) scored 0.7554 at threshold 0.80**, with
only 5 candidates per S1 entity. It replaces token blocking entirely: at K=10
it finds 95.7% of true pairs (87% of entities fully reachable, vs 76% for token
blocking at K=20). Kaggle T4 run (`kaggle_kernel_approach5/`): bert-base-
multilingual-cased fine-tuned 1 epoch on 400k train pairs, ~6.3h for validate +
test. The grid search settled on 0.9 x embedding cosine + 0.1 x address
Jaro-Winkler, so the fine-tuned embeddings carry almost all of the signal.

| K | pair recall | entities fully reachable | best F_0.5 |
|---|---|---|---|
| **5** | 0.8746 | 0.6882 | **0.7554** |
| 10 | 0.9571 | 0.8713 | 0.7554 (no gain) |
| 20 | 0.9658 | 0.8956 | 0.7554 (no gain) |

| threshold | 0.60 | 0.70 | 0.74 | 0.78 | **0.80** | 0.82 | 0.86 | 0.90 |
|---|---|---|---|---|---|---|---|---|
| macro F_0.5 (exclusive) | 0.6820 | 0.7316 | 0.7465 | 0.7544 | **0.7554** | 0.7530 | 0.7349 | 0.6743 |

Approach 4 (fine-tuned DistilBERT cross-encoder) is next: 0.6935 at threshold
0.95 (with exclusive assignment), vs 0.6274 for approach 2. Same
blocking and recall ceiling, so the whole gain is better pair scoring. Kaggle
T4 run (`kaggle_kernel_approach4/`): 1 epoch on 100k train entities (828k
pairs, ~75 min), scored on a random 100k-entity slice of the same val split.

| threshold | 0.30 | 0.50 | 0.70 | 0.80 | 0.85 | 0.90 | 0.92 | **0.95** | 0.97 | 0.99 |
|---|---|---|---|---|---|---|---|---|---|---|
| macro F_0.5 (exclusive) | 0.6290 | 0.6486 | 0.6708 | 0.6808 | 0.6854 | 0.6900 | 0.6918 | **0.6935** | 0.6924 | 0.6779 |

Approach 2 (XGBoost on similarity features) is next: 0.6274 at threshold 0.85
(with exclusive assignment). Its first local run below: 200k-entity training
sample, 1.66M labelled pairs, ~41 min and ~8.4GB peak RAM on a 16GB Mac.

| threshold | 0.30 | 0.40 | 0.50 | 0.60 | 0.70 | 0.80 | **0.90** |
|---|---|---|---|---|---|---|---|
| macro F_0.5 | 0.5337 | 0.5501 | 0.5645 | 0.5790 | 0.5993 | 0.6205 | **0.6238** |

F_0.5 weights precision 2x, so high thresholds win. A wider sweep on Kaggle
(`kaggle_kernel_approach2/`, 500k training entities, exclusive assignment on)
puts the peak at **0.85: 0.6274** (0.90: 0.6244, 0.95: 0.5966, 0.99: 0.4602),
so the default `--threshold` for approach 2 is 0.85. 500k training entities
scored the same as 200k (0.6227 vs 0.6238 at 0.90), so more data isn't the
lever -- features and blocking recall are.

| Approach | Best macro F_0.5 | Threshold |
|---|---|---|
| 6: siamese retrieval + cross-encoder rerank | **0.9686** | 0.76 (exclusive, K=10) |
| 5: bert embeddings + IVF + Jaro-Winkler | 0.7554 | 0.80 (exclusive, K=5) |
| 4: cross-encoder | 0.6935 | 0.95 (exclusive) |
| 2: ML classifier | 0.6274 | 0.85 (exclusive) |
| 3: embeddings | 0.5879 | 0.85 |
| 1: rule-based fuzzy | 0.5240 | 0.82 |

Blocking reaches the true matches for 76% of validation entities (up to 20
candidates each), so that is the recall ceiling for approaches 1/2/4.

Approach 3 (`sentence-transformers/all-MiniLM-L6-v2` + FAISS HNSW, full-scale
Kaggle T4 run, `--local-validate`) does its own embedding-based
retrieval instead of `shared/blocking.py`, and its recall ceiling is far
higher — **396,113/441,365 = 89.75%** of validation entities have their true
match reachable, vs. 76% for the token-blocking approaches. Its F_0.5 is
still the lowest of the trained approaches, though, because the match
decision is just a raw cosine-similarity cutoff, not a learned classifier —
full threshold sweep: 0.60→0.157, 0.65→0.177, 0.70→0.247, 0.75→0.373,
0.80→0.506, 0.85→**0.588**, 0.90→0.582.

**Worth trying**: approach 3 solves recall (89.75% ceiling), approach 4
solves precision (best F_0.5 of any approach on what blocking gives it) —
having approach 4's trained classifier rescore approach 3's higher-recall
candidate set (classic retrieve-then-rerank) could beat both approaches
run independently, since neither the recall ceiling nor the classifier
quality would be the limiting factor anymore.

Approaches 1, 2 and 4 also keep each S2/S3 record under only its
best-scoring S1 entity (`--no-exclusive` to turn off): in train every
matched record belongs to exactly one S1 entity. On validation it adds up
to +0.01 at lower thresholds and ~+0.002 at the best one; it should help
more on test, where all S1 entities compete for the same records.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # or .venv\Scripts\activate on Windows
pip install -r requirements-common.txt
pip install -r approaches/<your-approach>/requirements.txt
```

**Dataset**: already downloaded and placed in this repo's `dataset/` folder
(only the team leader has portal access — get the raw files from them
directly, e.g. drive/zip, not via git):

```
dataset/
├── train/
│   ├── train_source1.tsv       (2.2M rows)
│   ├── train_source2.tsv       (5.0M rows)
│   ├── train_source3.tsv       (5.3M rows)
│   └── train_ground_truth.tsv  (2.2M rows)
└── test/
    ├── test_source1.tsv        (1.7M rows)
    ├── test_source2.tsv        (4.9M rows)
    └── test_source3.tsv        (5.1M rows)
```

`dataset/` is gitignored (huge + only the leader has redistribution rights
from the portal) — if you're setting up a fresh clone, get the raw files
from the team leader, not from git.

The organizer's format checker is in `utils/validate_submission.py` — run it
before spending a submission on the portal:

```bash
python3 utils/validate_submission.py \
  --matching output/<approach>/matching_results.tsv \
  --candidate output/<approach>/candidate_pairs.tsv \
  --test-dir dataset/test
```

## Running an approach

Every approach script has the same CLI shape:

```bash
python approaches/01_rule_based_fuzzy/run.py \
  --dataset-root dataset --split test --output-dir output/01_rule_based_fuzzy
```

Outputs land in `output/<approach>/matching_results.tsv` and
`candidate_pairs.tsv`, ready to validate and upload.

## Shared library (`shared/`)

- `data_loader.py` — load the tab-separated source/ground-truth files.
- `text_utils.py` — name/address normalization (legal suffixes, address
  abbreviations, landmark stripping), both row-level and vectorized
  (`*_series`) variants for bulk preprocessing at millions-of-rows scale.
- `blocking.py` — `block_candidates()`, the shared vectorized/
  document-frequency-capped candidate generator every approach should use.
  Read its docstring before writing a new blocking implementation — a naive
  per-row inverted index does not scale to this dataset's real size and
  produces unbounded candidate sets, which now directly hurts your ranking.
- `eval.py` — `macro_f_beta()`, the exact metric the portal uses, for scoring
  your own held-out validation split (`train_val_split()`) before submitting.
- `submission.py` — write correctly-formatted `matching_results.tsv` /
  `candidate_pairs.tsv` (dedupes ids, fills singletons, covers every
  Source-1 id) so nobody hand-rolls the TSV writer and trips a format rule.

Run `python -m shared.tests` any time to sanity-check the harness itself.
