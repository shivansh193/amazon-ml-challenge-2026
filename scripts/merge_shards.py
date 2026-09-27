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
    ap.add_argument("--scores-b", nargs="+", default=None,
                    help="a second model's shard scores on the same pairs, averaged in with --weight-b")
    ap.add_argument("--weight-b", type=float, default=0.5)
    ap.add_argument("--country-thresholds", nargs="+", default=[],
                    help="country=threshold overrides (lower-cased country label), e.g. france=0.7")
    ap.add_argument("--scores-extra", nargs="+", default=None,
                    help="supplementary scored pairs (e.g. approach 2 on key_candidates.py pairs); "
                    "a pair already scored above keeps its score")
    ap.add_argument("--rule-pairs", default=None,
                    help="scripts/deterministic_rules.py output: records the model left unassigned go to the rule's entity")
    ap.add_argument("--rule-override", action="store_true",
                    help="rule pairs also replace the model's assignment of the same record")
    ap.add_argument("--noaddr-threshold", type=float, default=None,
                    help="threshold for records with no address (they rank right but score lower; "
                    "0.3 measured +0.0006 on validation)")
    args = ap.parse_args()

    def load(paths):
        out: dict[str, list[tuple[str, float]]] = {}
        for path in paths:
            with open(path, "rb") as f:
                part = pickle.load(f)
            overlap = out.keys() & part.keys()
            if overlap:
                sys.exit(f"{path}: {len(overlap)} Source-1 ids already seen in another shard")
            out.update(part)
        return out

    scored = load(args.scores)
    if args.scores_b:
        # average where both models scored the pair; keep model A's score where only it did
        b = {s: dict(v) for s, v in load(args.scores_b).items()}
        w = args.weight_b
        scored = {s: [(c, (1 - w) * p + w * b[s][c]) if c in b.get(s, {}) else (c, p) for c, p in v]
                  for s, v in scored.items()}
    if args.scores_extra:
        added = 0
        for path in args.scores_extra:
            with open(path, "rb") as f:
                part = pickle.load(f)
            for sid, pairs in part.items():
                have = {c for c, _ in scored.get(sid, [])}
                new = [(c, p) for c, p in pairs if c not in have]
                if new:
                    scored.setdefault(sid, []).extend(new)
                    added += len(new)
        print(f"scores-extra: {added} new pairs")
    if not args.no_exclusive:
        scored = exclusive_assignment(scored)

    s1 = pd.read_csv(Path(args.test_dir) / "test_source1.tsv", sep="\t", dtype=str,
                     keep_default_na=False, usecols=["entity_id", "country"])
    all_ids = list(s1["entity_id"])
    country = dict(zip(s1["entity_id"], s1["country"].str.strip().str.lower()))
    overrides = {k.lower(): float(v) for k, v in (x.split("=") for x in args.country_thresholds)}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rules = {}
    if args.rule_pairs:
        rp = pd.read_csv(args.rule_pairs, sep="\t", dtype=str, keep_default_na=False)
        rules = dict(zip(rp["record_id"], rp["source1_entity_id"]))
    noaddr = set()
    if args.noaddr_threshold is not None:
        for f in ("test_source2.tsv", "test_source3.tsv"):
            df = pd.read_csv(Path(args.test_dir) / f, sep="\t", dtype=str, keep_default_na=False,
                             usecols=["entity_id", "business_address"])
            noaddr.update(df["entity_id"][df["business_address"].str.strip() == ""])
    for i, t in enumerate(args.thresholds):
        def keep(s, c, p, t=t):
            th = overrides.get(country.get(s), t)
            return p >= (min(th, args.noaddr_threshold) if c in noaddr else th)
        matches = {s: [c for c, p in pairs if keep(s, c, p)] for s, pairs in scored.items()}
        if rules:
            taken = {c for v in matches.values() for c in v}
            if args.rule_override:
                matches = {s: [c for c in v if c not in rules] for s, v in matches.items()}
                taken -= rules.keys()
            added = 0
            for r, s in rules.items():
                if r not in taken:
                    matches.setdefault(s, []).append(r)
                    added += 1
            print(f"threshold={t}: rules added {added} records")
        name = "matching_results.tsv" if i == 0 else f"matching_results_{t}.tsv"
        write_matching_results(out / name, matches, all_ids)
        print(f"threshold={t}: {sum(1 for v in matches.values() if v)}/{len(all_ids)} entities matched -> {name}")

    candidates: dict[str, list[str]] = {}
    for path in args.candidates:
        for s, ids in read_id_map(path).items():
            if ids:
                have = candidates.setdefault(s, [])
                seen = set(have)
                have.extend(i for i in ids if i not in seen)
    for r, s in rules.items():
        if r not in candidates.setdefault(s, []):
            candidates[s].append(r)
    write_candidate_pairs(out / "candidate_pairs.tsv", candidates, all_ids)
    print(f"candidate_pairs.tsv: {len(candidates)} entities with candidates, {len(all_ids)} rows")


if __name__ == "__main__":
    main()
