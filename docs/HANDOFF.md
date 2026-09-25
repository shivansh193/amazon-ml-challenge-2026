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

Real dataset scale (per docs): ~2.2M S1 / ~5M S2+S3 in train, similar in test. The repo currently has **no data** — `dataset/{train,test}/` contain only `.gitkeep`. All claims in docs about "measured on real data" came from a prior session whose data isn't present. See §6.

Strategy: 4 independent approaches (rule fuzzy / ML classifier / embeddings / fine-tuned cross-encoder) sharing `shared/` infra, plus a baseline (approach 0).

---

## 2. Environment

This machine (Windows, Python 3.10). Installed and verified: pandas 2.1.0, numpy 1.24.3, rapidfuzz 3.12.1, scikit-learn 1.4.2, **xgboost 3.2.0** (installed during this session, was missing), joblib, sentence-transformers 3.0.1, torch 2.6.0, transformers 4.41.2, faiss-cpu = **NOT installed** but that's fine — approach 3 degrades to the (now chunked) numpy fallback which works without faiss.

Implications:
- Approach 1 + `shared.tests` run fine.
- Approaches 2, 3, 4 `test_run.py` can now execute (xgboost present). Approach 4's `test_end_to_end_train_and_predict_round_trip` does a **real** tiny distilbert fine-tune which needs a one-time model download (HuggingFace cache); the constant-fallback save/load test does NOT need it.
- Approach 3's real-model test also downloads a sentence-transformer.

To reproduce:
```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-common.txt
python -m pip install -r approaches/02_ml_classifier_features/requirements.txt   # xgboost+sklearn
python -m pip install -r approaches/03_embedding_similarity/requirements.txt      # sentence-transformers+faiss+torch
python -m pip install -r approaches/04_finetuned_pair_classifier/requirements.txt # torch+transformers+datasets
```
`pip` is NOT on PATH on this box — always use `python -m pip ...`.

Default shell is cmd.exe (PowerShell `Select-String`/`head` and bash heredocs `<<'EOF'` do **not** work). Commit messages are written to a scratchpad file and passed via `git commit -F <path>` with the co-author trailer at the end. Env var `$COMMANDCODE_SCRATCHPAD` does **not** expand in the shell — use literal absolute paths.

---

## 3. Git workflow

- Branch: `master`. Commit locally per finished step WITH the co-author trailer:
  ```
  Co-authored-by: CommandCodeBot <noreply@commandcode.ai>
  ```
- `.commandcode/` (taste/session config) is gitignored and must never be committed.
- Dataset TSVs and `output/**/*.tsv` (regenerated) and `*.zip`/model artifacts are gitignored. Only commit code + docs + small config.
- **Push per-step** (the team lead asked for it): `git push` after each commit. These are fast-forward pushes.
- ⚠️ **Interleaved prior session**: the remote master already contained two commits from an earlier agent pass before this session resumed work: `e3206e4` ("Add approximate FAISS index for approach 3 at real scale") and `85abc54` ("Add agent handoff document"). This session's commits were rebased on top of them and pushed (`e3206e4..1bc413f`).
  - `e3206e4` implemented approach-3 scaling with IVF/`use_approx`/`nprobe` but **no chunked numpy fallback** (its `--no-faiss` path would OOM on the real ~10M pool). This session's `e865110` **supersedes** it: the current `approaches/03_embedding_similarity/run.py` is the chunked-numpy + IVF/HNSW/flat version. `e3206e4` remains in history only as a superseded ancestor — safe to ignore, do not re-apply.
  - The `85abc54` handoff text you are reading is being **replaced** by this document.

---

## 4. Testing

On this machine, run suites separately (the `cmd.exe` `;` chaining of `python -m shared.tests; python ...` is unreliable here — run one command per call):
```
python -m shared.tests
python approaches\01_rule_based_fuzzy\test_run.py
python approaches\02_ml_classifier_features\test_run.py
python approaches\03_embedding_similarity\test_run.py
python approaches\04_finetuned_pair_classifier\test_run.py
```
All must pass before claiming a step done. xgboost is now installed so 02/04 are green locally; 03/04's real-model tests need a one-time HF download. A one-shot runner `scripts/run_all_tests.py` is in the plan (§6, Todo 8) — it shells out to each suite above and reports pass/fail per approach (so the real-model downloads don't block the lightweight checks).

---

## 5. Completed work (committed + pushed as of this handoff)

All committed with the co-author trailer and pushed (`git push` fast-forwarded `master` to `1bc413f`).

**Todo 1 — DONE (`2e653e3`): Phonetic (Soundex) blocking pass.**
- `shared/text_utils.py`: `soundex()` (American Soundex, no new deps).
- `shared/blocking.py`: `_explode_phonetic_tokens()` third pass over name tokens (soundex computed once over the *unique* token set to stay vectorized), ratio-scaled DF cutoff, separately capped + unioned into candidates; `block_candidates(..., use_phonetic=True)`; docstring step list updated. Targets the ~29% recall ceiling (DBA/trade-name/transliteration variants like krishna/krisna).
- `approaches/01/02/04/.../run.py`: `--no-phonetic` flag threaded through `main`/`local_validate`/`train_*`.
- Tests: `test_soundex` in `shared/tests.py`; `test_transliterated_name_surfaces_via_phonetic_blocking` (+ `--no-phonetic` negative control) in approach 1.
- Verified: `shared.tests` ✓, approach-1 `test_run.py` ✓.

**Todo 2 — DONE (`565346a`): `--extra-candidates` recall union.**
- `shared/submission.py`: `read_id_map(path)` reads any `source1_entity_id,<list>` TSV.
- `shared/blocking.py`: `merge_candidates(base, extras, max_candidates)` (base-first ordering, dedupe, cap) + `load_and_merge_candidates(candidates, paths, max)` (union loader, skips missing files).
- `approaches/01/02/04/.../run.py`: `--extra-candidates` threaded into `main`, `local_validate`, and `train_*`/`_train_*` (training sees the merged candidates so negatives include embeddings-retrieved ones).
- Tests: `test_read_id_map_and_merge_round_trip` (+ cap) in `shared/tests.py`.
- Verified: `shared.tests` ✓, approach-1 ✓, approach-2 ✓ (xgboost now installed).

**Todo 3 — DONE (`e865110`): Scale approach 3 — FAISS IVF/HNSW/auto + chunked numpy fallback.**
- `approaches/03_embedding_similarity/run.py`: `build_index(embeddings, use_faiss=True, index_kind="auto", nlist=4096, hnsw_m=32, hnsw_ef=200, train_sample=200000)` — `"auto"` picks `flat` (n≤100k), `ivf` (≤2M), `hnsw` (>2M); all with `METRIC_INNER_PRODUCT` (inputs are L2-normalized → cosine = IP). IVF trains on a sample; HNSW needs no train pass.
- `_numpy_topk_search`: processes queries in **chunks** sized by a 1 GiB memory budget so it never materializes the `(n_queries × n_other)` matrix that OOMs at ~10M scale. `search_index`/`nearest_neighbor_candidates` updated to thread `max_bytes`.
- CLI: `--index-kind {auto,flat,ivf,hnsw}`, `--nlist`, `--hnsw-m`, `--hnsw-ef`, `--max-bytes`, `--no-faiss`. `local_validate` uses `index_kind="flat"` for a trustworthy exact val score.
- ✅ Supersedes the prior session's `e3206e4` (which lacked the chunked fallback). Verified: the non-networked approach-3 tests pass (`faiss` is not installed here, so all kinds gracefully degrade to the chunked numpy path, which itself returns sorted results matching the old exact path).
- Note: the real `faiss`/`hnsw` build paths can only be exercised on a machine with `faiss-cpu` installed (not present here).

**Todo 4 — DONE (`1bc413f`): Model save/load for approaches 2 and 4.**
- Approach 2: `save_model(path, clf, featurizer)` / `load_model(path)` via joblib (dumps the XGB model + the featurizer with its fitted TF-IDF vectorizers). `main()` gains `--save-model`/`--load-model`; `--load-model` skips training. Added `test_save_load_model_round_trip_preserves_predictions`.
- Approach 4: `save_model(dir, model, tokenizer)` / `load_model(dir)` with two paths — transformer (`save_pretrained`+`meta.json`, version-guarded) and degenerate constant fallback (joblib on `constant.joblib`). `main()` gains `--save-model`/`--load-model` with load-or-train in `main`. Added `test_save_load_constant_fallback_preserves_predictions`.
- Verified: approach-2 `test_run.py` ✓ (incl. round-trip); approach-4 constant-fallback save/load test ✓.

---

## 6. Remaining work — the fix plan (priority order)

These are independent fixes; do them in order, one commit each.

### Todo 5 — Ensemble script (`scripts/ensemble.py`) ✅ next
`PLAN.md` commits to ensembling; it's the highest-EV untapped step.
- `read_tsv_matches(path) -> dict[s1_id, list[matched_id]]`.
- `--inputs a.tsv b.tsv [...] --strategy {union,intersection,majority,weighted} [--weights w1 w2 ...]`.
- `--output PATH` writes the ensembled `matching_results.tsv`.
- `--local-validate --dataset-root dataset/<val-split> --ground-truth ...`: score each input + the ensemble with `macro_f_beta` (reuse `shared/eval.py`) so the winner is chosen *before* burning a submission. Majority/voting is a strong precision signal under F_0.5.
- Majority vote rule: an (s1, match) pair is kept if it appears in ≥ ceil(k/2) inputs. Weighted: sum weights ≥ `--vote-threshold`.

### Todo 6 — Hard-negative mining (approaches 2 and 4)
`build_pairs_labeled` currently samples negatives only from each entity's blocked candidates. F_0.5 bleeds on same-name-different-business and same-name-different-country pairs.
- Add a name-token inverted index over `other_records` (df-capped to bound size) and inject `hard_negatives_per_entity` (default 3) of: (a) same-name-token-different-country, (b) same-name-token-different-entity-but-blocked-high.
- Add `--hard-negatives-per-entity` to both approaches' `main`/`train_*`.

### Todo 7 — Batch featurization + referenced-only normalization (approach 2; approach 4 already batched)
At full scale, approach 2's per-pair `_tfidf_cosine` (`vectorizer.transform` per pair) and `predict_matches`'s `_records_by_id` over the full 10M-row pool would OOM/swap.
- `Featurizer`: transform the corpus **once**, cache L2-normalized rows (sklearn `TfidfVectorizer(norm='l2')` already yields unit rows → cosine = row dot), compute per-pair cosine via cached row dot products; `build_features`/`predict_matches` use the cached rows. Keep `featurize_pair` for tests.
- Approaches 2 **and 4 `predict_matches`**: normalize **only** records referenced by the candidate set (port approach 1's `referenced_ids` pattern) — never run regex over the full S2+S3 pool on the predict path.

### Todo 8 — Polish
- `shared/text_utils.py` `normalize_name`: iterate legal-suffix stripping to a fixed point ("Acme Corp Limited Ltd" → "acme").
- `shared/tests.py`: macro-F_0.5 edge cases (all-singleton val split; prediction ⊃ truth; partial precision/recall).
- `scripts/run_all_tests.py`: one-shot runner (see §4).
- `scripts/build_submission_zip.py`: assemble `<team>_submission.zip` = `output/{matching_results,candidate_pairs}.tsv` + `code/business_entity_resolution/src/` (shared + chosen approach + utils) + `README.md` + `requirements.txt` (snapshot `pip freeze` of the locked env) + filled `Documentation_template.md`. Scorer requires the exact structure.
- Pin requirements: replace `>=` pins with `==` in `requirements/<approach>/requirements.txt` for reproducibility.

---

## 7. Judge-level observations to remember

- Blocking recall ceiling (~29% for token-only) is the real ceiling to break; precision-only differences across approaches 1/2/4 are not "real diversity." Approach 3 (embedding retrieval) is the recall escape hatch — **union its candidates into 1/2/4** (Todo 2, done as `--extra-candidates`) or at minimum report its recall ceiling separately.
- `candidate_pairs.tsv` now directly affects final ranking: keep per-entity candidate counts low and capped.
- F_0.5 punishes false merges 2x; err toward stricter thresholds/higher precision; correctly calling singletons (empty list) earns 1.0 each — protect singleton precision ruthlessly.
- France is in test but not train; country is an open string set (don't hard-code {US, India}).
- The #1 DQ risk is an **incomplete submission** (missing S1 rows, dupes, S2/S3 IDs only). Run `python utils/validate_submission.py <matching_results.tsv> --check-ids` on every output before zipping.

---

## 8. File map (reference)

```
shared/        infra (data_loader, text_utils[soundex], blocking, eval, submission, tests)
approaches/00  baseline exact-match sanity (throwaway)
approaches/01  rule-based fuzzy  (rapidfuzz)        -> shared.blocking + phonetic + --extra-candidates
approaches/02  XGBoost classifier on features       -> shared.blocking, train save/load, --extra-candidates
approaches/03  embedding/bi-encoder NN retrieval    -> faiss IVF/HNSW/auto + chunked numpy fallback (CURRENT tree = session commit e865110)
approaches/04  fine-tuned cross-encoder (distilbert)-> shared.blocking, model save/load, --extra-candidates
scripts/       run_all_approaches.py, (add: ensemble.py, run_all_tests.py, build_submission_zip.py)
utils/         validate_submission.py  (stdlib validator; run --check-ids once)
docs/          PLAN.md, README.md, Documentation_template.md, problem_statement.pdf, guidelines.pdf, HANDOFF.md
```

---

## 9. Immediate next step

Resume at **Todo 5** (`scripts/ensemble.py`). Then Todos 6 → 8. Verify the full test suite after each step. Commit + push per step with the co-author trailer.
