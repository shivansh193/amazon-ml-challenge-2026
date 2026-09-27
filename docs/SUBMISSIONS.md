# Submission log

The guidelines require keeping the version history of every leaderboard
submission ("shortlisting will be based on the submitted solutions"). Record
each upload here: 5 per day max; window closes **27 Sep 2026, 11:59 PM IST**.

| # | When (IST) | File | Produced by (kernel / script) | Code commit | Validation F_0.5 | Leaderboard |
|---|---|---|---|---|---|---|
| 1 | 26 Sep 22:05 | approach 2 `matching_results.tsv` (word-token retrieval) | teammate's `kaggle_kernel_approach2` | pre-`501f96d` | 0.6274 | 0.622738 |
| 2 | 27 Sep 14:40 | approach 4 char retrieval, `matching_results_0.8.tsv` | `amazon-ml-2026-approach-4-char-test` | `9899e9e` (retrieval max_df 0.01 + targeted passes) | 0.9095 | **0.895** |
| 3 | 27 Sep ~20:30 | approach 6 `matching_results.tsv` (siamese mBERT retrieval + multilingual cross-encoder, K=10, t=0.76) | `pragun49/amazon-ml-2026-approach-6` | `6429546` | **0.9686** | (fill in) |

Final package: `cavemen_submission.zip` (approach 6 outputs + `approaches/05`, `approaches/06`, `shared/`, runners, filled `Documentation_template.md`); its `output/matching_results.tsv` is upload #3 (sha1 `d2ac7e76`).

Planned for 27 Sep (fill in as they happen):

- approach 4, char retrieval: `amazon-ml-2026-approach-4-char-test`, `matching_results_0.8.tsv` (validated 0.9095)
- approach 2 v4 (34 features): `amazon-ml-2026-approach-2-test-v4`, threshold from `decoding-lab-v4`
- approach 4 en (legal form, 96 tokens): `amazon-ml-2026-approach-4-en`, threshold from its own validation sweep
- average of approach 2 v4 + approach 4 en, if validation says it helps

## Tonight's plan (27 Sep, written 16:45) — 4 uploads left, deadline 23:59

Files land automatically (orchestrator in the scratchpad pushes both merges and
downloads them): `output/final_dict/` (approach 2 + learned Indic dictionary,
my account) and `output/final_team/` (approach 2 + approach 4 ensemble,
teammate account). Both are checked with utils/validate_submission.py on Kaggle.

| # | When | matching_results.tsv | candidate_pairs.tsv | Why |
|---|---|---|---|---|
| 1 | ~21:45 | `output/final_dict/main/matching_results.tsv` | `output/final_dict/main/candidate_pairs.tsv` | Indic dictionary, threshold 0.5 (test-like optimum), no-address 0.3 |
| 2 | ~21:45 | `output/final_team/ens/matching_results.tsv` | `output/final_team/a2/candidate_pairs.tsv` | approach 2 + approach 4 average (if approach 4 failed: `final_team/a2/`) |
| 3 | after 1-2 | France probe of the better one: `final_dict/fr035/` or `final_team/ens_fr035/` (same candidate file as its pipeline) | | France alone at 0.35: the leaderboard is the only France label |
| 4 | last, before 23:30 | best of 1-3 (or its `matching_results_0.6.tsv` if validation says so) | | |

### Update 20:55 — dictionary validated, ensemble dropped

`decoding-lab-v6` (approach 2 + learned Indic dictionary): validation **0.9574**
vs 0.9507 without it (+0.0067 measured; India fully-correct entities 13,098 ->
14,541, never-retrieved 248 -> 167). Test-like ~0.970. The approach 4 ensemble
cannot finish scoring before the deadline, so the teammate merge is approach 2
alone (no dictionary) -- a fallback only.

| # | Upload | Why |
|---|---|---|
| 1 | `output/final_dict/main/matching_results.tsv` + `output/final_dict/main/candidate_pairs.tsv` | best measured pipeline |
| 2 | `output/final_dict/fr035/matching_results.tsv` + `output/final_dict/main/candidate_pairs.tsv` | France alone at 0.35: keep it if it beats #1 |
| 3 | `output/final_dict/main/matching_results_0.6.tsv` + main candidates | threshold 0.6 vs 0.5 (flat on validation) |
| 4 | best so far, or `final_team/a2/` only if final_dict failed | |

### 21:05 — combo_v1 (upload next)

`output/combo_v1/`: approach 6 (leaderboard 0.955) as base, plus 143,178 records
approach 6 left unassigned where approach 2 (teammate merge, threshold 0.5) and
approach 4 (the 0.895 file, threshold 0.8) independently chose the same entity.
Built with `scripts/combine_submissions.py --min-votes 2`; validator PASS.
Rationale: for F0.5 an added pair helps when its precision exceeds ~F/1.25
(~0.77 here), and approach 6's 5.5M pairs sit below the ~5.9M true pairs the
train ownership rate (74% of records) implies.
