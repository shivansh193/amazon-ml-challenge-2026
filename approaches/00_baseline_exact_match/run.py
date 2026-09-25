"""Submission #1 for Day 1: sanity-check baseline.

Purpose: prove the whole pipeline (load -> match -> write -> validate ->
upload) works end-to-end BEFORE anyone spends the day building a real model.
Not meant to score well. Blocking = exact normalized (name, country); a
Source-1 entity matches a Source-2/3 entity iff their normalized names are
identical and countries match.

Run:
    python approaches/00_baseline_exact_match/run.py \
        --dataset-root dataset --output-dir output/00_baseline_exact_match
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.data_loader import load_split  # noqa: E402
from shared.submission import write_candidate_pairs, write_matching_results  # noqa: E402

LEGAL_SUFFIXES = [
    "private limited", "pvt ltd", "pvt. ltd.", "pvt ltd.", "pte ltd",
    "limited", "ltd", "incorporated", "inc", "corporation", "corp",
    "llc", "llp", "co", "company", "gmbh", "sarl", "sas",
]


def normalize_name(name: str) -> str:
    n = name.lower().strip()
    n = n.replace("&", " and ")
    n = re.sub(r"[^\w\s]", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    for suffix in LEGAL_SUFFIXES:
        if n.endswith(" " + suffix):
            n = n[: -(len(suffix) + 1)].strip()
    return n


def build_index(df):
    """(normalized_name, country) -> list[entity_id]"""
    index: dict[tuple[str, str], list[str]] = {}
    for row in df.itertuples(index=False):
        key = (normalize_name(row.business_name), row.country.strip().lower())
        index.setdefault(key, []).append(row.entity_id)
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/00_baseline_exact_match")
    args = ap.parse_args()

    data = load_split(args.dataset_root, args.split)
    s1, s2, s3 = data["source1"], data["source2"], data["source3"]

    index2 = build_index(s2)
    index3 = build_index(s3)

    all_s1_ids = list(s1["entity_id"])
    matches: dict[str, list[str]] = {}

    for row in s1.itertuples(index=False):
        key = (normalize_name(row.business_name), row.country.strip().lower())
        found = index2.get(key, []) + index3.get(key, [])
        if found:
            matches[row.entity_id] = found

    out_dir = Path(args.output_dir)
    write_matching_results(out_dir / "matching_results.tsv", matches, all_s1_ids)
    # candidates == matches here since blocking and matching are the same exact-key lookup
    write_candidate_pairs(out_dir / "candidate_pairs.tsv", matches, all_s1_ids)

    n_matched = sum(1 for v in matches.values() if v)
    print(f"{n_matched}/{len(all_s1_ids)} Source-1 entities got >=1 match")
    print(f"Wrote {out_dir / 'matching_results.tsv'} and {out_dir / 'candidate_pairs.tsv'}")


if __name__ == "__main__":
    main()
