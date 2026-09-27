# Final day plan — 27 Sep 2026

Deadline: **23:59 IST 27 Sep** (docs/guidelines.pdf). Freeze new work by
~21:00; final upload by ~23:30.

From docs/guidelines.pdf: max **5 submissions per day**; keep every
submission's version history (docs/SUBMISSIONS.md); shortlisting uses BOTH
public and private leaderboards; **only the top 100 teams are shortlisted**
(top 30 were all >= 0.988, so the cut is likely ~0.985); required artefacts:
a 1-2 page write-up (docs/Documentation_template.md sections) and source
code with comments describing the functions; no simultaneous portal logins
per participant.
Top-10 cutoff is ~0.990 and still rising. Leaderboard shows us at 0.6227.

## Where we are (04:30)

All numbers are macro F_0.5 on held-out train entities. Local validation has
matched the leaderboard exactly (0.62 local = 0.62 leaderboard), and a 60k
slice matched full scale (0.6709 slice vs 0.6725 full), so trust these.

| Setup | F_0.5 | Best threshold |
|---|---|---|
| Approach 2, word-token retrieval (full 441k val) | 0.6725 | 0.70 |
| Approach 2, char retrieval v1 | 0.8433 | 0.70 |
| Approach 2, char v2 (+address_missing, targeted passes, street abbrevs) | 0.8495 | 0.70 |
| Approach 2, char v3 (+house-number, number-jaccard, partial-name, address-ratio) | 0.8815 | 0.70 |
| **Approach 4 cross-encoder, char retrieval** (1 epoch, 100k train entities) | **0.9095** | **0.80–0.85** |

Fallback already saved by Shivansh: approach 4 on word-token retrieval (~0.69).

## What changed our score (the story)

1. **Root cause:** every approach retrieved candidates by exact whole-word
   match, but the noise is character-level ("Cfusotm" for "Custom",
   "5OFTAWRE", "004789" for "4789"). R0 showed ~97% of lost score was recall.
   `shared/char_blocking.py` (char-trigram TF-IDF per country, top-k cosine)
   fixed it: pair recall 65.5% -> 85.8%, F_0.5 0.67 -> 0.84.
2. **Scorer features:** `digit_overlap` ignored numbers under 4 digits, so
   house numbers were invisible. New features: +0.030.
3. **Cross-encoder** on char candidates: +0.03 over approach 2 v3.

Dead ends (measured, don't redo): embedded phone/postal/domain keys (R2,
8-51% precise), margin-gated decoding (R3, +0.0003), sibling clustering
(-0.001 to -0.26), reverse word-token pass (+0.7-1.9pt recall), six extra
XGBoost features (char cosine, Jaro-Winkler, rank, gap-to-best, address
partial/sort, source flag: all within +/-0.001).

**Ceiling:** a perfect scorer on the v1 top-20 candidates scores 0.938
(oracle). Past that, gains must come from retrieval.

## Problem-statement items checked at 05:30 (full statement re-read)

- **France is 15% of test Source-1 (259,452 / 1,732,544) and absent from
  train.** Country is an open set: no country-specific rules for France.
  Fixed: US/Indian state codes now apply only to their own country (they
  were rewriting French "DE LA" into "delaware louisiana"), and "N°19" keeps
  its number. Leave-one-country-out (approach 2, same features): an unseen
  country costs 0.022-0.064 F_0.5, so expect France below validation.
- **India is the weak country: 0.83 vs 0.92 for the US, and 47% of test.**
  India-focused fixes likely pay the most.
- **Final ranking uses the PRIVATE leaderboard** (public is a subset). Pick
  by validation; don't tune many knobs on the public score.
- **Smaller candidate sets rank higher**, and `candidate_pairs.tsv` must be
  exactly what the model scores. Cascade measured: approach 2's top-8 of 20
  keeps oracle 0.9363 vs 0.9371 (top-10: 0.9367), a 60% smaller candidate
  file and ~2.5x less approach-4 scoring. **Final architecture: wide
  multi-pass char retrieval -> approach 2 prunes to top-10 -> approach 4
  scores -> exclusive + threshold.** Write the pruned list as
  `candidate_pairs.tsv`.
- **Final zip package** (output/, code/business_entity_resolution/src +
  README + pinned requirements, filled Documentation_template.md) is not
  started; top teams' packages are audited. Budget 1-2 hours.
- Licenses: DistilBERT (Apache 2.0), XGBoost (Apache 2.0) fit the rule.
  anyascii is an offline transliteration table, not an external lookup.

## Afternoon (27 Sep, 15:45) — current state

- Leaderboard: approach 4 char (validation 0.9095) scored **0.895**.
- Approach 2 v4 (34 features, max_df 0.03 + targeted passes) validates
  **0.9507 @0.80**; approach 4 en validates **0.9504 @0.85**.
- **Validation overstates false positives:** 70.6% of approach 2 v4's
  validation FPs belong to an S1 entity outside the 60k slice. On test all
  entities compete, so exclusive assignment hands those back. Removing them
  ("test-like"), approach 2 v4 scores **0.9635 @0.50** (0.9592 @0.80), so the
  final threshold should be ~0.5-0.6, not 0.8 (projection; probe on the LB).
- That implies France (15% of test, unseen) scored ~0.76-0.81 in the 0.895
  file; 12.7% of French entities got no match, mostly because French names
  are common words dropped at max_df 0.01. Final runs use 0.03.
- Tried and dead: margin-based acceptance (-0.001), cluster-majority voting
  of house number / legal form (no separation gain).
- Final run (teammate account `rishabh020194`, token only via env var):
  `amlc-a2-shard-0..4` (approach 2 v4 + fixed skeleton + skeleton retrieval
  pass) -> `amlc-a4-train` (model + validation scores) -> `amlc-a4-score-a/b`
  (approach 4 on approach 2's top-8 per entity, auto-launched by a watcher)
  -> merge on Kaggle with `scripts/merge_shards.py --scores-b --weight-b
  --country-thresholds`. Weight/threshold from `decoding-lab-v5` (your
  account) + `amlc-a4-train` validation dumps.
- Submissions left today: 4. Plan: ensemble @~0.55; probe France at a lower
  threshold; spend the rest on the winning direction.

## Retrieval results (05:50) — the biggest lever left

`char-variants` on a 50k validation sample (oracle = perfect scorer):

| Retrieval | Pair recall | Oracle F_0.5 |
|---|---|---|
| top-20, max_df 0.01 (used by tonight's runs) | 0.858 | 0.937 |
| top-20, max_df 0.03 | 0.930 | 0.973 |
| top-40, max_df 0.03 + targeted passes | **0.950** | **0.981** |

max_df 0.01 kept only ~6-11 trigrams per record. **`DEFAULT_MAX_DF` is now
0.03.** A second sweep (max_df 0.05 / 0.1) is running as `char-variants`
v2. Approach 4 reached ~96% of its oracle (0.9095 of 0.9488), so a 0.981
ceiling projects to ~0.94 before better training.

`retrieval-lab` (06:42, all at max_df 0.01, top-20 base 0.858 / 0.937):
3-4-grams 0.908 / 0.962 (no extra candidates); reverse top-1 (each record
also picks its best S1) 0.900 / 0.957; weighted name/address 0.892 / 0.952;
every pass unioned 0.961 / 0.985 but ~135 candidates. Now options
`ngram_range` / `reverse_k` in `char_block_candidates`; measured at max_df
0.03 with all S1 competing by `blocking-ngram34` and `blocking-ngram34-rev1`
(compare to current 0.9399 / 0.9772). If they win, rerun approach 4's test
scoring with the approach-4-en model (`--load-model`) on the new candidates.

Tried for France-style generalization: a language-agnostic abbreviation
match feature (prefix/subsequence) gave +0.002 within-country, +0.002 on an
unseen country. Small; not a priority.

## Runs in flight (Kaggle account `shivanshkalra`)

| Kernel | Produces | Use |
|---|---|---|
| `amazon-ml-2026-approach-4-char-test` (GPU) | test submissions at 0.7/0.5/0.6/0.8/0.9/0.95 + `test_scores.pkl` + model | **Submit `matching_results_0.8.tsv` + `candidate_pairs.tsv`** (validated 0.9095) |
| `amazon-ml-2026-approach-2-char-test-v3` | approach 2 v3 test submission | backup; `matching_results.tsv` (0.70), ~0.88 |
| `amazon-ml-2026-approach-2-char-test` / `-v2` | older approach 2 char submissions | superseded by v3 |
| `amazon-ml-2026-char-variants` | pair recall + oracle for top-20/30/40, max_df 0.01/0.03, targeted passes | picks retrieval settings |
| local: `scripts/retrieval_lab.py` | same for weighted name/address, 3-4-grams, reverse union | picks retrieval settings |

Download outputs:

```bash
kaggle kernels output shivanshkalra/amazon-ml-2026-approach-4-char-test -p output/a4_char
python utils/validate_submission.py --matching output/a4_char/output/matching_results_0.8.tsv --candidate output/a4_char/output/candidate_pairs.tsv --test-dir dataset/test
```

Read a kernel's log (works mid-run for `-f`, bound it with `timeout`):

```bash
timeout 60 kaggle kernels logs -f shivanshkalra/amazon-ml-2026-char-variants
```

## Plan for the final cycle, in order

1. **Submit approach 4 char (`matching_results_0.8.tsv`) as soon as it lands.**
   Run the format checker first. That locks in ~0.91.
2. **Pick retrieval settings** from `char-variants` + the local retrieval lab:
   choose whichever raises the oracle most at a candidate count we can afford
   (approach 4 scoring time scales with candidates). Update the defaults in
   `shared/char_blocking.py`, run `python -m shared.tests`, push.
3. **Final approach 4 run with the better retrieval.** Consider 2 epochs
   and/or 200k train entities if time allows (approach 4 test took 5+ hours
   on Kaggle; start by ~12:00). Use AWS in parallel if Kaggle is slow.
   **Wider candidates make test scoring slower** (approach 4 already takes
   5+ hours at ~26 candidates/entity), so score the test set in shards in
   parallel, reusing the trained model saved by the test kernel
   (`/kaggle/working/model`):
   ```bash
   python approaches/04_finetuned_pair_classifier/run.py --dataset-root <data> --split test --retrieval char \
       --load-model <model_dir> --shard 0/4 --dump-scores s0.pkl --output-dir out0 --threshold 0.8
   # ... shards 1/4, 2/4, 3/4 on other GPUs (2 on Kaggle at once, more on AWS)
   python scripts/merge_shards.py --scores s0.pkl s1.pkl s2.pkl s3.pkl \
       --candidates out0/candidate_pairs.tsv out1/candidate_pairs.tsv out2/candidate_pairs.tsv out3/candidate_pairs.tsv \
       --test-dir dataset/test --output-dir output/merged --thresholds 0.8 0.85 0.9 0.7
   ```
   The merge applies exclusive assignment across all shards (a record's
   competing entities can sit in different shards), so shards must use
   `--dump-scores`.
4. **Ensemble approach 2 v3 + approach 4 (optional, only if validated).**
   Needs both models' scores on the same validation entities: add a
   `--dump-scores` to approach 4's `local_validate`, and use
   `scripts/decoding_lab.py` scores for approach 2. Average probabilities,
   pick the threshold on validation. On test: approach 4 already dumps
   `test_scores.pkl`; approach 2's test path needs the same dump flag.
5. Freeze ~21:00. Submit the best validated file by ~23:00.

## AWS (approved)

- CLI logged in as **root**, account 047719641022, region us-east-1. The
  user approved using root: the account has test credits only, no billing
  details.
- **The user uploads the dataset to S3 themselves** (competition data; not an
  upload Claude does):
  ```bash
  aws s3 mb s3://amlc2026-cavemen
  aws s3 cp dataset s3://amlc2026-cavemen/dataset --recursive
  ```
- Launch instances with `--instance-initiated-shutdown-behavior terminate`
  and `shutdown -h +<minutes>` in user-data so they die on their own.
  Candidates: c6i.8xlarge (32 vCPU, 64GB, ~$1.36/h) for approach 2;
  g5.xlarge/g5.2xlarge (A10G, ~$1-1.2/h) for approach 4. Quote instance,
  cost and runtime to the user before launching.

## Working rules

- No AI co-author/attribution lines in commits or PR descriptions.
- Kaggle allows 5 concurrent CPU sessions. After `kaggle datasets version`,
  sleep ~20s then poll `kaggle datasets status` until `ready` before pushing
  a kernel, or it can mount the previous code version.
- Code dataset `shivanshkalra/amazon-ml-challenge-2026-code` is built from
  `kaggle_code_staging/` (robocopy /MIR of shared, approaches, scripts,
  utils + requirements-common.txt).
- The laptop has 16GB RAM with ~4GB free: heavy jobs go to Kaggle.
- `--retrieval char` switches approaches 2 and 4 to char retrieval.
