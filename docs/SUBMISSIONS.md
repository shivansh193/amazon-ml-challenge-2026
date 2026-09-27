# Submission log

The guidelines require keeping the version history of every leaderboard
submission ("shortlisting will be based on the submitted solutions"). Record
each upload here: 5 per day max; window closes **27 Sep 2026, 11:59 PM IST**.

| # | When (IST) | File | Produced by (kernel / script) | Code commit | Validation F_0.5 | Leaderboard |
|---|---|---|---|---|---|---|
| 1 | 26 Sep 22:05 | approach 2 `matching_results.tsv` (word-token retrieval) | teammate's `kaggle_kernel_approach2` | pre-`501f96d` | 0.6274 | 0.622738 |
| 2 | 27 Sep 14:40 | approach 4 char retrieval, `matching_results_0.8.tsv` | `amazon-ml-2026-approach-4-char-test` | `9899e9e` (retrieval max_df 0.01 + targeted passes) | 0.9095 | **0.895** |

Planned for 27 Sep (fill in as they happen):

- approach 4, char retrieval: `amazon-ml-2026-approach-4-char-test`, `matching_results_0.8.tsv` (validated 0.9095)
- approach 2 v4 (34 features): `amazon-ml-2026-approach-2-test-v4`, threshold from `decoding-lab-v4`
- approach 4 en (legal form, 96 tokens): `amazon-ml-2026-approach-4-en`, threshold from its own validation sweep
- average of approach 2 v4 + approach 4 en, if validation says it helps
