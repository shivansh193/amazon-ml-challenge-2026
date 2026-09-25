# Amazon ML Challenge 2026 — Business Entity Resolution

Match business records across 3 noisy sources (Source 1 = deduplicated
reference, Source 2 + Source 3 = records to match against it). Full problem
statement and challenge guidelines are in [`docs/`](docs/).

Scored on **macro-averaged F_0.5** (precision weighted 2x over recall,
singletons included). See `docs/problem_statement.pdf` for the exact rules —
in particular: no external data/API lookups (instant disqualification), final
model must be MIT/Apache-2.0 licensed and <=8B parameters, and every Source 1
test entity must appear in the submission.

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

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # or .venv\Scripts\activate on Windows
pip install -r requirements-common.txt
pip install -r approaches/<your-approach>/requirements.txt
```

**Dataset**: only the team leader has portal access. Once downloaded, place
the organizer's `student_resource/dataset/` contents into this repo's
`dataset/` folder:

```
dataset/
├── train/
│   ├── train_source1.tsv
│   ├── train_source2.tsv
│   ├── train_source3.tsv
│   └── train_ground_truth.tsv
└── test/
    ├── test_source1.tsv
    ├── test_source2.tsv
    └── test_source3.tsv
```

Also copy the organizer's `utils/validate_submission.py` into `shared/` (or
run it from wherever the leader downloaded `student_resource/`) — it's the
official format checker and catches rejection-causing mistakes before you
spend a submission on the portal:

```bash
python3 utils/validate_submission.py \
  --matching output/<approach>/matching_results.tsv \
  --candidate output/<approach>/candidate_pairs.tsv \
  --test-dir dataset/test
```

`dataset/` is gitignored (large + only the leader has redistribution rights
from the portal) — share it with the team directly (drive/zip), not via git.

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
- `eval.py` — `macro_f_beta()`, the exact metric the portal uses, for scoring
  your own held-out validation split (`train_val_split()`) before submitting.
- `submission.py` — write correctly-formatted `matching_results.tsv` /
  `candidate_pairs.tsv` (dedupes ids, fills singletons, covers every
  Source-1 id) so nobody hand-rolls the TSV writer and trips a format rule.

Run `python -m shared.tests` any time to sanity-check the harness itself.
