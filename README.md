# Amazon ML Challenge 2026 — Business Entity Resolution

Match noisy business records from Source 2 and Source 3 to the deduplicated
Source 1 reference. Scored on **macro F_0.5** per Source-1 entity (precision
counts double, singletons included).

Hard rules (`docs/problem_statement.pdf`, `docs/guidelines.pdf`): no external
data or API lookups, final model MIT/Apache-2.0 and <= 8B params, every test
Source-1 entity in the output. `candidate_pairs.tsv` is reviewed for the final
ranking and **smaller candidate sets per entity rank higher**. Deadline
27 Sep 2026, 23:59 IST, max 5 uploads/day (log them in `docs/SUBMISSIONS.md`).

## Results

Macro F_0.5 on a held-out 20% of train (`--local-validate`, same split for
every approach). "Recall" = share of true pairs that retrieval puts in the
candidate list; "reachable" = share of entities with *all* their true
matches in it.

| # | Approach | Retrieval | Scorer | Validation F_0.5 | Leaderboard |
|---|---|---|---|---|---|
| **6** | **Siamese retrieval + cross-encoder** | fine-tuned mBERT bi-encoder, FAISS IVF, K=10 (95.7% recall, 87% reachable) | multilingual DistilBERT cross-encoder trained on the retriever's hard negatives, blended 0.7/0.3 with cosine | **0.9686** (t=0.76) | – |
| 4c | Cross-encoder on char retrieval (teammate) | char-trigram TF-IDF | fine-tuned cross-encoder | 0.9095 (t=0.8) | 0.895 |
| 5 | BERT embeddings + IVF + Jaro-Winkler | country block, fine-tuned mBERT, IVF, K=5 (87.5% recall) | 0.9 cosine + 0.1 address Jaro-Winkler | 0.7554 (t=0.80) | – |
| 4 | Cross-encoder on token blocking | token/IDF blocking (76% reachable) | fine-tuned DistilBERT | 0.6935 (t=0.95) | – |
| 2 | ML classifier | token/IDF blocking | XGBoost on 12 similarity features | 0.6274 (t=0.85) | 0.6227 |
| 3 | Embedding similarity (teammate) | sentence-embedding kNN | cosine threshold | 0.5879 (t=0.85) | – |
| 1 | Rule-based fuzzy | token/IDF blocking | weighted rapidfuzz ratios | 0.5240 (t=0.82) | – |
| 0 | Exact-match baseline | – | exact normalized match | pipeline check only | – |

Thresholds use **exclusive assignment**: each S2/S3 record is kept under at
most one S1 entity (true for every record in train). Still running at the
time of writing: approach 5 v2 (Euclidean IVF, finer cells, per-country
thresholds) and an approach 6 rerun that adds char-trigram candidates.

What mattered, in order: (1) retrieval that can find the match at all —
token blocking capped at 76% reachable, the fine-tuned bi-encoder reaches 87%
at K=10; (2) a pair scorer that reads both records together — cosine alone
plateaus at ~0.76, the cross-encoder takes the same candidates to 0.97;
(3) multilingual models — ~10% of S2 names are Devanagari/Gujarati/Malayalam
and test adds France.

## Architecture

```
dataset (S1, S2+S3)
   │  country = hard block (agrees on 100% of true pairs)
   ▼
retrieval ── token/IDF (shared/blocking.py) | char-trigram (shared/char_blocking.py) | BERT + FAISS IVF (approach 5)
   │  top-K candidates per S1  ->  candidate_pairs.tsv
   ▼
scoring ──── rules (1) | XGBoost (2) | cosine (3, 5) | cross-encoder (4, 6)
   │  exclusive assignment + threshold
   ▼
matching_results.tsv  ->  utils/validate_submission.py  ->  portal
```

```
approaches/0N_*/run.py      one approach per folder, same CLI; test_run.py beside it
  05_embedding_ivf_jw/      bi-encoder fine-tune, fp16 memmap embeddings, IVF, Jaro-Winkler, grid + diagnostics
  06_siamese_cross_rerank/  run.py (full pipeline), rerun.py (reuses saved models/embeddings)
shared/                     data_loader, text_utils (normalization), blocking + char_blocking (retrieval),
                            eval (macro_f_beta, train_val_split), submission (TSV writers, exclusive_assignment)
kaggle_kernel_*/            one Kaggle GPU runner per experiment (kernel.py + kernel-metadata.json)
scripts/                    ensembling, blocking/recall measurement, research labs
utils/validate_submission.py  organizer's format checker
docs/                       rules, methodology template, reports, submission log
```

## Running

Heavy jobs run on Kaggle GPUs, not laptops. Code goes up as a private dataset;
each experiment is a kernel that reads it plus the competition data:

```bash
git archive HEAD approaches shared utils scripts requirements-common.txt | tar -x -C /tmp/code
kaggle datasets version -p /tmp/code -m "code at $(git rev-parse --short HEAD)" --dir-mode zip
kaggle kernels push -p kaggle_kernel_approach6 --accelerator NvidiaTeslaT4
kaggle kernels output <owner>/<kernel> -p /tmp/out     # outputs + log once it finishes
```

Local setup (tests and small checks):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-common.txt -r approaches/<approach>/requirements.txt
python -m shared.tests
python approaches/<approach>/test_run.py
```

Every `run.py` takes `--dataset-root dataset` plus either `--local-validate`
(threshold sweep on the held-out split) or `--split test --output-dir
output/<approach>`. Check files before uploading:

```bash
python3 utils/validate_submission.py --matching output/<a>/matching_results.tsv \
  --candidate output/<a>/candidate_pairs.tsv --test-dir dataset/test --check-ids
```

Data lives in `dataset/{train,test}/` (gitignored; get it from the team lead,
not git): train 2.2M S1 / 10.3M S2+S3 with ground truth, test 1.7M S1 /
10.0M S2+S3.

## Docs

| File | What |
|---|---|
| `docs/problem_statement.pdf`, `docs/guidelines.pdf` | Official rules |
| `docs/Documentation_template.md` | Methodology write-up for the final zip |
| `docs/SUBMISSIONS.md` | Every leaderboard upload (required history) |
| `docs/FINAL_DAY_PLAN.md` | Final-day plan and shortlisting notes |
| `docs/DATA_PATTERNS_REPORT.md` | Noise patterns mined from train pairs |
| `docs/IDENTIFIER_SIGNALS_REPORT.md` | Phone / PIN / domain signals |
| `docs/RESEARCH_REMAINING_GAP.md` | Where the remaining F_0.5 is lost |
| `PLAN.md` | Original team plan and approach ownership |
