"""Merge approach 4 test shards (run.py --shard i/n --dump-scores) into one
submission.

Exclusive assignment (each S2/S3 record kept only under its best-scoring S1
entity) has to see every shard's scores at once -- a record's competing S1
entities can land in different shards -- so shards dump raw scores and the
exclusivity and thresholds are applied here.

    python scripts/merge_shards.py --scores s0.pkl s1.pkl --candidates c0.tsv c1.tsv \
        --test-dir dataset/test --output-dir output/merged --thresholds 0.8 0.85 0.9
"""
import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from shared.submission import (  # noqa: E402
    exclusive_assignment,
    read_id_map,
    write_candidate_pairs,
    write_matching_results,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--thresholds", type=float, nargs="+", required=True,
                    help="first -> matching_results.tsv, others -> matching_results_<t>.tsv")
    ap.add_argument("--no-exclusive", action="store_true")
    args = ap.parse_args()

    scored: dict[str, list[tuple[str, float]]] = {}
    for path in args.scores:
        with open(path, "rb") as f:
            part = pickle.load(f)
        overlap = scored.keys() & part.keys()
        if overlap:
            sys.exit(f"{path}: {len(overlap)} Source-1 ids already seen in another shard")
        scored.update(part)
    if not args.no_exclusive:
        scored = exclusive_assignment(scored)

    all_ids = list(pd.read_csv(Path(args.test_dir) / "test_source1.tsv", sep="\t", dtype=str,
                               keep_default_na=False, usecols=["entity_id"])["entity_id"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(args.thresholds):
        matches = {s: [c for c, p in pairs if p >= t] for s, pairs in scored.items()}
        name = "matching_results.tsv" if i == 0 else f"matching_results_{t}.tsv"
        write_matching_results(out / name, matches, all_ids)
        print(f"threshold={t}: {sum(1 for v in matches.values() if v)}/{len(all_ids)} entities matched -> {name}")

    candidates: dict[str, list[str]] = {}
    for path in args.candidates:
        candidates.update({s: ids for s, ids in read_id_map(path).items() if ids})
    write_candidate_pairs(out / "candidate_pairs.tsv", candidates, all_ids)
    print(f"candidate_pairs.tsv: {len(candidates)} entities with candidates, {len(all_ids)} rows")


if __name__ == "__main__":
    main()
