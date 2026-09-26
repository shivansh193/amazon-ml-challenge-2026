"""Approach 1: Rule-based fuzzy matching (no trained model).

Blocking is the shared, scalable pandas pipeline in shared/blocking.py
(document-frequency-capped, vectorized -- see that module's docstring for
why a naive per-row Python inverted index doesn't work at this dataset's
real scale of millions of records). What makes this approach 1 specifically
is the matching model on top of those candidates:

Scoring: weighted rapidfuzz similarity over name + address, hard-gated on
exact country match (country is a clean label per the problem statement, not
a noisy field, so mismatches are rejected outright rather than penalized).
A candidate is kept as a match if its score clears --threshold; a Source-1
entity can end up with zero, one, or many matches.

Run:
    python approaches/01_rule_based_fuzzy/run.py \
        --dataset-root dataset --output-dir output/01_rule_based_fuzzy

Tune --threshold (and --max-candidates/--max-token-df) against your own
held-out F_0.5 before spending a submission on it:
    python approaches/01_rule_based_fuzzy/run.py --local-validate
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.blocking import (  # noqa: E402
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_TOKEN_DF,
    DEFAULT_MAX_TOKEN_DF_RATIO,
    block_candidates,
    load_and_merge_candidates,
    normalize_records,
    records_lookup,
)
from shared.data_loader import ground_truth_to_dict, load_split  # noqa: E402
from shared.eval import macro_f_beta, train_val_split  # noqa: E402
from shared.submission import exclusive_assignment, write_candidate_pairs, write_matching_results  # noqa: E402

NAME_WEIGHT = 0.5
NAME_SET_WEIGHT = 0.2
ADDRESS_WEIGHT = 0.3

# re-exported for test_run.py / anyone importing this module's `block`
block = block_candidates


def score_pair(record_a: dict, record_b: dict) -> float:
    name_sim = fuzz.token_sort_ratio(record_a["name"], record_b["name"]) / 100
    name_set_sim = fuzz.token_set_ratio(record_a["name"], record_b["name"]) / 100
    addr_sim = fuzz.token_set_ratio(record_a["address"], record_b["address"]) / 100
    return NAME_WEIGHT * name_sim + NAME_SET_WEIGHT * name_set_sim + ADDRESS_WEIGHT * addr_sim


def score_candidates(candidates, s1, s2, s3) -> dict[str, list[tuple[str, float]]]:
    """Score every (s1, candidate) pair ONCE, independent of any threshold.

    Only normalizes/looks up records for entities actually referenced by
    `candidates` (both sides), not the full Source-2/3 pool -- the candidate
    set is a small, capped fraction of a multi-million-row pool, so this
    avoids re-running the regex-heavy normalization over rows nothing will
    ever look at. Callers sweeping multiple thresholds should call this once
    and reuse the result via apply_threshold(), not call score_and_match()
    in a loop (that would redo this work per threshold).

    Return dict[s1_entity_id, list[(candidate_entity_id, score)]].
    """
    s1_ids = set(candidates.keys())
    referenced_ids = {cid for ids in candidates.values() for cid in ids}

    s1_subset = s1[s1["entity_id"].isin(s1_ids)]
    other_subset = pd.concat(
        [s2[s2["entity_id"].isin(referenced_ids)], s3[s3["entity_id"].isin(referenced_ids)]],
        ignore_index=True,
    )

    s1_by_id = records_lookup(normalize_records(s1_subset))
    other_by_id = records_lookup(normalize_records(other_subset))

    scored: dict[str, list[tuple[str, float]]] = {}
    for s1_id, cand_ids in candidates.items():
        if not cand_ids:
            continue
        rec_a = s1_by_id.get(s1_id)
        if rec_a is None:
            continue
        pair_scores = []
        for cand_id in cand_ids:
            rec_b = other_by_id.get(cand_id)
            if rec_b is None or rec_b["country"] != rec_a["country"]:
                continue
            pair_scores.append((cand_id, score_pair(rec_a, rec_b)))
        if pair_scores:
            scored[s1_id] = pair_scores

    return scored


def apply_threshold(scored: dict[str, list[tuple[str, float]]], threshold: float) -> dict[str, list[str]]:
    """Cheap filter over a score_candidates() result -- no re-scoring."""
    matches: dict[str, list[str]] = {}
    for s1_id, pair_scores in scored.items():
        kept = [cid for cid, score in pair_scores if score >= threshold]
        if kept:
            matches[s1_id] = kept
    return matches


def score_and_match(candidates, s1, s2, s3, threshold: float) -> dict[str, list[str]]:
    """Single-threshold convenience wrapper. Sweeping multiple thresholds?
    Call score_candidates() once and apply_threshold() per threshold instead.
    """
    return apply_threshold(score_candidates(candidates, s1, s2, s3), threshold)


def local_validate(
    dataset_root: str,
    thresholds: list[float],
    val_fraction: float = 0.2,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_token_df: int = DEFAULT_MAX_TOKEN_DF,
    max_token_df_ratio: float = DEFAULT_MAX_TOKEN_DF_RATIO,
    use_phonetic: bool = True,
    extra_candidates: list[str] | None = None,
):
    """Sweep thresholds on a held-out split of train/, report macro F_0.5 for
    each so you can pick --threshold with evidence instead of a guess.

    `extra_candidates` is a list of candidate_pairs.tsv paths (e.g. from
    approach 3's embedding retrieval) to union in before scoring, so you can
    measure whether the recall-lift actually improves F_0.5 before spending a
    submission on the ensemble.
    """
    data = load_split(dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]

    _, val_ids = train_val_split(gt, val_fraction=val_fraction)
    val_ids = set(val_ids)
    s1_val = s1[s1["entity_id"].isin(val_ids)]
    truth = {k: v for k, v in ground_truth_to_dict(gt).items() if k in val_ids}

    candidates = block(
        s1_val, s2, s3, max_candidates=max_candidates,
        max_token_df=max_token_df, max_token_df_ratio=max_token_df_ratio,
        use_phonetic=use_phonetic,
    )
    candidates = load_and_merge_candidates(candidates, extra_candidates, max_candidates)

    candidate_sizes = [len(v) for v in candidates.values()]
    avg_candidates = sum(candidate_sizes) / len(candidate_sizes) if candidate_sizes else 0.0
    reachable = sum(
        1 for s1_id, matched in truth.items()
        if not matched or matched & set(candidates.get(s1_id, []))
    )
    print(f"Blocking recall ceiling: {reachable}/{len(truth)} entities have all/no matches reachable")
    print(f"Avg candidates per Source-1 entity: {avg_candidates:.1f} (cap={max_candidates})")

    scored = score_candidates(candidates, s1_val, s2, s3)
    exclusive = exclusive_assignment(scored)
    for threshold in thresholds:
        score = macro_f_beta({sid: set(v) for sid, v in apply_threshold(scored, threshold).items()}, truth)
        score_x = macro_f_beta({sid: set(v) for sid, v in apply_threshold(exclusive, threshold).items()}, truth)
        print(f"threshold={threshold:.2f}  macro F_0.5={score:.4f}  exclusive={score_x:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/01_rule_based_fuzzy")
    ap.add_argument("--threshold", type=float, default=0.82)
    ap.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES)
    ap.add_argument("--max-token-df", type=int, default=DEFAULT_MAX_TOKEN_DF)
    ap.add_argument(
        "--max-token-df-ratio", type=float, default=DEFAULT_MAX_TOKEN_DF_RATIO,
        help="effective token-drop cutoff is max(--max-token-df, this fraction * other-pool size)",
    )
    ap.add_argument(
        "--no-phonetic", action="store_true",
        help="disable the Soundex blocking pass (recall net for transliterated names)",
    )
    ap.add_argument(
        "--extra-candidates", nargs="*", default=None,
        help="union one or more external candidate_pairs.tsv files (e.g. from "
        "approach 03's embedding retrieval) into this approach's blocked candidates",
    )
    ap.add_argument(
        "--no-exclusive", action="store_true",
        help="don't restrict each S2/S3 record to its single best-scoring S1 entity",
    )
    ap.add_argument(
        "--local-validate", action="store_true",
        help="sweep thresholds on a held-out split of train/ instead of writing a submission",
    )
    args = ap.parse_args()

    use_phonetic = not args.no_phonetic

    if args.local_validate:
        local_validate(
            args.dataset_root, thresholds=[0.70, 0.75, 0.80, 0.82, 0.85, 0.90, 0.95],
            max_candidates=args.max_candidates, max_token_df=args.max_token_df,
            max_token_df_ratio=args.max_token_df_ratio, use_phonetic=use_phonetic,
            extra_candidates=args.extra_candidates,
        )
        return

    data = load_split(args.dataset_root, args.split)
    s1, s2, s3 = data["source1"], data["source2"], data["source3"]
    all_s1_ids = list(s1["entity_id"])

    candidates = block(
        s1, s2, s3, max_candidates=args.max_candidates,
        max_token_df=args.max_token_df, max_token_df_ratio=args.max_token_df_ratio,
        use_phonetic=use_phonetic,
    )
    candidates = load_and_merge_candidates(candidates, args.extra_candidates, args.max_candidates)
    scored = score_candidates(candidates, s1, s2, s3)
    matches = apply_threshold(scored if args.no_exclusive else exclusive_assignment(scored), args.threshold)

    out_dir = Path(args.output_dir)
    write_candidate_pairs(out_dir / "candidate_pairs.tsv", candidates, all_s1_ids)
    write_matching_results(out_dir / "matching_results.tsv", matches, all_s1_ids)

    n_matched = sum(1 for v in matches.values() if v)
    print(f"{n_matched}/{len(all_s1_ids)} Source-1 entities got >=1 match")
    print(f"Wrote {out_dir / 'matching_results.tsv'} and {out_dir / 'candidate_pairs.tsv'}")


if __name__ == "__main__":
    main()
