# Agent Handoff — Amazon ML Challenge 2026 (Business Entity Resolution)

Status document for the next coding agent taking over this repo.
Repo: `C:\gg\amazon-ml-challenge-2026` (master, GitHub remote `origin`).
Challenge window per `PLAN.md`: 25–27 Sep 2026.

---

## 1. Quick context

3-source business entity resolution scored on **macro-F_0.5** (precision weighted 2x). Source 1 = deduplicated reference; find all Source-2/Source-3 matches for each Source-1 entity. Constraints (hard rules, instant DQ if violated):
- No external data/API lookup.
- Final model ≤8B params, MIT/Apache-2.0 license.
- Every Source-1 test entity must appear in the submission (one row each).
- Output = `matching_results.tsv` + `candidate_pairs.tsv`, tab-separated, S2-/S3-only IDs, no dupes, every S1 id present.
- `candidate_pairs.tsv` is **explicitly** scored on final ranking (Amazon mid-challenge update): **smaller candidate sets per S1 entity rank higher**.

Real dataset scale (per docs): ~2.2M S1 / ~5M S2+S3 in train, similar in test. The repo currently has **no data** — `dataset/{train,test}/` contain only `.gitkeep`. All claims in docs about "measured on real data" came from a prior session whose data isn't present. See §5.

Strategy: 4 independent approaches (rule fuzzy / ML classifier / embeddings / fine-tuned cross-encoder) sharing `shared/` infra, plus a baseline (approach 0).

## 2. Environment

This machine (the one I worked on): Windows, Python 3.10. Installed: pandas 2.1.0, numpy 1.24.3, rapidfuzz 3.12.1, scikit-learn 1.4.2, joblib, sentence-transformers 3.0.1, torch 2.3.0, transformers 4.41.2. **Not installed:** xgboost, faiss-cpu. So:
- Approach 1 (and shared.tests) run fine.
- Approaches 2 and 4 `test_run.py` currently **cannot execute** (import-time failure: `no module named xgboost`).
- Approach 3 test_run also needs faiss (falls back to numpy path, which works without faiss) and sentence-transformers (present).

To reproduce the dev env:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-common.txt
pip install -r approaches/02_ml_classifier_features/requirements.txt   # pulls xgboost+sklearn
pip install -r approaches/03_embedding_similarity/requirements.txt     # sentence-transformers+faiss+torch
pip install -r approaches/04_finetuned_pair_classifier/requirements.txt # torch+transformers+datasets
```
Note `pip` isn't on PATH on this box — use `python -m pip ...`.

Default shell here is PowerShell; git heredocs (`<<'EOF'`) do **not** work. Commit messages must be written to a file and passed via `git commit -F <path>`, with the co-author trailer at the end.

## 3. Git workflow (important)

- Branch: `master`. Commit locally per finished step. The co-author trailer is mandatory per team policy:
  ```
  Co-authored-by: CommandCodeBot <noreply@commandcode.ai>
  ```
- `.commandcode/` (taste/session config) is now gitignored and should **not** be committed.
- Datasets and final `output/**/*.tsv` files are gitignored (dataset is restricted; outputs regenerated). Only commit code + docs + small config.
- **Push to GitHub** is a shared-state action — I committed locally but did **not** push. Decide whether to push per-commit or once at the end; either is fine, just don't leave local-only commits.

## 4. Testing

One-command check (I added `scripts/run_all_tests.py` — wire it up): `python scripts/run_all_tests.py` should run:
- `python -m shared.tests`
- `python approaches/01_rule_based_fuzzy/test_run.py`
- `python approaches/02_ml_classifier_features/test_run.py`
- `python approaches/03_embedding_similarity/test_run.py`
- `python approaches/04_finetuned_pair_classifier/test_run.py`

All must pass before claiming a step done. On this machine, 02/04 will only be green after `pip install xgboost` (and transformers already present). I verified 01 + shared pass; 02/04 I could not run here — **verify them before moving on.**

## 5. Completed work (as of this handoff)

**Todo 1 — DONE & committed (`e544981`):** Phonetic (Soundex) blocking pass.
- `shared/text_utils.py`: added `soundex()` (American Soundex, no new deps).
- `shared/blocking.py`: third `__explode_phonetic_tokens` pass over name tokens (keys computed once over unique tokens to stay vectorized), ratio-scaled DF cutoff, separately capped + unioned into candidates; `block_candidates(..., use_phonetic=True)`; docstring/docstring step list updated.
- `approaches/01.../02.../04.../run.py`: `--no-phonetic` flag threaded through `main`/`local_validate`/`train_*`/`_train_*`.
- Tests: `test_soundex` in `shared/tests.py`; `test_transliterated_name_surfaces_via_phonetic_blocking` (with `--no-phonetic` negative control) in approach 1.
- Verified: `python -m shared.tests` ✓, `python approaches/01_rule_based_fuzzy/test_run.py` ✓.

## 6. Remaining work — the fix plan (priority order)

These are independent fixes; pick up from here. Each item should be its own commit.

### Todo 2 (in progress) — `--extra-candidates` recall union
Let approaches 1/2/4 union in another approach's `candidate_pairs.tsv` (esp. approach 3's embedding candidates, the only one that escapes the token-only recall ceiling) so the recall gains from embeddings benefit all models.
- Add a loader in `shared/blocking.py` or a small `shared/submission.py` reader: `read_id_map(path) -> dict[str, list[str]]`.
- Add `--extra-candidates PATH [PATH ...]` to approaches 1/2/4 `main()`. After `block(...)`, union extras (blocked-first ordering, dedupe, cap at max_candidates), write both into `candidate_pairs.tsv` and use the merged set for scoring/predict.
- Rationale: a matched ID absent from candidates triggers a validator warning and signals a pipeline bug; unioning keeps matches ⊆ candidates honest while widening recall.
- Keep the cap so candidate_pairs.tsv stays small (scored explicitly now).

### Todo 3 — Scale approach 3 (FAISS IVF/HNSW + chunked numpy fallback)
`IndexFlatIP` is O(n) per query — at ~1.7M queries × ~10M pool it's infeasible (OOM in the numpy fallback too, which materializes the full `(q × n)` matrix).
- `approach/03.../run.py`: `build_index(..., index_kind="auto")`: flat for small pools, **IVF** (`IndexIVFFlat`, nlist~4096) or **HNSW** (`IndexHNSWFlat`, m=32) for big pools. HNSW needs no train pass — prefer it as the default for >~200k pool.
- `_numpy_topk_search`: process queries in chunks sized to a memory budget (default ~1GB): `chunk = max(1, int(budget_bytes // (n_other*4)))`, so it never materializes the full `(q×n)` matrix.
- Add `--index-kind {auto,flat,ivf,hnsw}` and `--memory-budget-bytes` CLI args; keep `use_faiss` test param working (test_run passes `use_faiss=False`).

### Todo 4 — Model save/load for approaches 2 and 4
`train_*` runs every time; no reuse across the 5 daily submissions. Re-training approach 4 (transformer fine-tune) per submission is the most expensive mistake possible.
- Approach 2: `--save-model PATH` → `joblib.dump({"clf": clf, "featurizer": featurizer}, PATH)`; `--load-model PATH` → load and skip training.
- Approach 4: `--save-model DIR` → `model.save_pretrained(DIR)` + `tokenizer.save_pretrained(DIR)`; `--load-model DIR` → restore and skip training. Handle the `_Constant*` fallbacks gracefully (skip if no model to save).
- Update the docstring "Run" blocks with the new flags.

### Todo 5 — Ensemble script with local validation (`scripts/ensemble.py`)
Highest-expected-value remaining single step. PLAN already commits to ensembling; it's just not implemented.
- Reads N `matching_results.tsv` files (approach outputs on a train val split), applies `--strategy {union,intersection,majority,weighted}` + `--weights`, writes an ensembled `matching_results.tsv`.
- `--local-validate`: needs test-source1 IDs (from `dataset/{split}/..._source1.tsv`) + ground truth → print each approach's macro-F_0.5 and the ensemble's on the val split, so you pick the winner **before** burning a submission.
- Majority/voting is a strong precision signal (two independent models agreeing >> either alone under F_0.5).

### Todo 6 — Hard-negative mining in approaches 2 and 4
Negatives are currently sampled only from each entity's blocked candidates. Under F_0.5, same-name-different-business and same-name-different-country pairs are where you bleed precision — and they're not emphasized.
- In `build_pairs_labeled`, add a small name-token inverted index over the other pool (df-capped, to bound size) and inject `hard_negatives_per_entity` (default ~3) of (a) same-name-token-different-country pairs and (b) same-name-token-different-entity pairs that blocking ranked highly.
- Add `--hard-negatives-per-entity` CLI arg to both.

### Todo 7 — Batch TF-IDF featurization + referenced-only normalization (approach 2)
Performance / correctness at scale.
- `Featurizer`: replace per-pair `_tfidf_cosine` (re-transforms each pair) with a batched path — transform the corpus once, cache L2-normalized rows (TfidfVectorizer with `norm='l2'` already yields unit rows, so cosine = dot), compute per-pair cosine via row dot products.
- `predict_matches` / `_records_by_id` in approaches 2 and 4: normalize **only** records referenced by the candidate set (approach 1 already does this via `referenced_ids`) — do NOT run regex-heavy `normalize_name/Address` over the full 10M-row S2+S3 pool on the predict path. Same pattern for approach 4's `_records_for` in `predict_matches` and `score_pairs`.
- This is the difference between "runs in an hour" and "OOM swap" at full scale.

### Todo 8 — Polish (small but worth it)
- `shared/text_utils.py` `normalize_name`: iterate legal-suffix stripping to a fixed point ("Acme Corp Limited Ltd" → "acme") — currently strips only one trailing suffix.
- `shared/tests.py`: add macro-F_0.5 edge cases (all-singleton val split; prediction ⊃ truth; partial precision/recall) so the metric is locked down.
- `scripts/run_all_tests.py`: one-shot runner (listed in §4).
- `scripts/build_submission_zip.py`: assemble `<team_submission>.zip` = `output/{matching_results,candidate_pairs}.tsv` + `code/business_entity_resolution/src/` (shared + the chosen approach + utils) + `README.md` + `requirements.txt` (snapshot `pip freeze` of the locked env) + filled `Documentation_template.md`. The scorer requires exact structure (§Final Submission Package).
- Pin requirements: `requirements/<approach>/requirements.txt` with `==` pins (current files are `>=`, won't reproduce).
- `.gitignore` already excludes `.commandcode/`, datasets, outputs, `*.zip`, model artifacts — good; keep it that way.

## 7. Judge-level observations to remember when writing up docs/submission

- Blocking recall ceiling (~29% for token-only) is the real ceiling to break; precision-only differences across approaches 1/2/4 are not "real diversity." Approach 3 (embedding retrieval) is the recall escape hatch — **union its candidates into 1/2/4** (Todo 2) or at minimum report its recall ceiling separately.
- `candidate_pairs.tsv` now directly affects final ranking (not just leaderboard): keep per-entity candidate counts low and capped.
- F_0.5 punishes false merges 2x; err toward stricter thresholds and higher precision; correctly calling singletons (empty list) earns 1.0 each — protect singleton precision ruthlessly.
- France is in test but not train, and country must be treated as an open string set (don't hard-code {US, India}).

## 8. File map (reference)

```
shared/        infra (data_loader, text_utils, blocking, eval, submission, tests, __init__)
approaches/00  baseline exact-match sanity (throwaway)
approaches/01  rule-based fuzzy  (rapidfuzz)        -> shared.blocking + phonetic
approaches/02  XGBoost classifier on features       -> shared.blocking, train save/load
approaches/03  embedding/bi-encoder NN retrieval    -> faiss/HNSW scaling (independent blocking)
approaches/04  fine-tuned cross-encoder (distilbert)-> shared.blocking, model save/load
scripts/       run_all_approaches.py, (add: ensemble.py, run_all_tests.py, build_submission_zip.py)
utils/         validate_submission.py  (stdlib validator; run --check-ids once)
docs/          PLAN.md, README.md, Documentation_template.md, problem_statement.pdf, guidelines.pdf, HANDOFF.md
```

## 9. Immediate next step
Resume at **Todo 2** (`--extra-candidates` union), then Todos 3–8 in order. Verify 02/04 tests locally after installing xgboost. Commit each step with the co-author trailer and push per your preference.
