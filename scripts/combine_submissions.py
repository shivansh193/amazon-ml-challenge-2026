"""Combine two submissions: keep every match of --base, then add --add's matches
only for records --base left unassigned (a record keeps a single owner).

Approach 6 (multilingual siamese retrieval + cross-encoder, top-10) and approach
2 + name dictionary (char-trigram top-20 + targeted passes) retrieve
differently, so each finds records the other never scores. Pass a
high-threshold --add file (e.g. matching_results_0.9.tsv) so the additions stay
precise: F0.5 weights precision twice as much as recall.

    python scripts/combine_submissions.py --base a6/matching_results.tsv \
        --add final_dict/main/matching_results_0.9.tsv \
        --candidates a6/candidate_pairs.tsv final_dict/main/candidate_pairs.tsv \
        --test-dir dataset/test --out output/combined
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from shared.submission import read_id_map, write_candidate_pairs, write_matching_results  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--add", nargs="+", required=True)
    ap.add_argument("--min-votes", type=int, default=1,
                    help="add a record only if this many --add files give it the same entity")
    ap.add_argument("--candidates", nargs="*", default=[])
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    s1 = pd.read_csv(Path(args.test_dir) / "test_source1.tsv", sep="\t", dtype=str,
                     keep_default_na=False, usecols=["entity_id"])
    all_ids = list(s1["entity_id"])
    base = {s: list(v) for s, v in read_id_map(args.base).items()}
    taken = {r for v in base.values() for r in v}
    votes: dict[tuple[str, str], int] = {}
    for path in args.add:
        for s, v in read_id_map(path).items():
            for r in v:
                if r not in taken:
                    votes[(s, r)] = votes.get((s, r), 0) + 1
    added = 0
    for (s, r), n in votes.items():
        if n >= args.min_votes and r not in taken:
            base.setdefault(s, []).append(r)
            taken.add(r)
            added += 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_matching_results(out / "matching_results.tsv", base, all_ids)
    print(f"added {added} records (>= {args.min_votes} of {len(args.add)} files agree); "
          f"{sum(1 for v in base.values() if v)}/{len(all_ids)} entities matched")
    if args.candidates:
        cand: dict[str, list[str]] = {}
        for path in args.candidates:
            for s, ids in read_id_map(path).items():
                have = cand.setdefault(s, [])
                seen = set(have)
                have.extend(i for i in ids if i not in seen)
        for s, v in base.items():
            have = cand.setdefault(s, [])
            seen = set(have)
            have.extend(r for r in v if r not in seen)
        write_candidate_pairs(out / "candidate_pairs.tsv", cand, all_ids)
        print(f"candidate_pairs.tsv: {sum(map(len, cand.values()))} pairs")


if __name__ == "__main__":
    main()
