"""Cascade step: keep each Source-1 entity's top-k candidates by approach 2's
score, as a candidate_pairs.tsv for approach 4 (--candidates-file) to score.

Approach 2's top-8 of 20 kept the oracle ceiling at 0.9363 vs 0.9371 on a
validation slice, while cutting cross-encoder work by more than half -- the
difference between finishing test scoring before the deadline or not.

    python scripts/topk_candidates.py --scores a2_scores_0of5.pkl --k 8 --out top8_0.tsv
"""
import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.submission import write_candidate_pairs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    top: dict[str, list[str]] = {}
    for path in args.scores:
        with open(path, "rb") as f:
            scored = pickle.load(f)
        for s, pairs in scored.items():
            top[s] = [c for c, _ in sorted(pairs, key=lambda x: -x[1])[: args.k]]
    write_candidate_pairs(args.out, top, list(top))
    print(f"{len(top)} entities, {sum(map(len, top.values()))} pairs -> {args.out}")


if __name__ == "__main__":
    main()
