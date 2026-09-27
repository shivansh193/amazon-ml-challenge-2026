"""Supplementary retrieval: exact-key joins within each country, for pairs the
char-trigram top-k misses when an entity's 20 slots fill up with look-alikes
("Sw0rd India Pvt. (Ltd.)" at the identical address, never retrieved).

Keys, each within a country and skipped when more than --cap Source-1 entities
share the key (a common name is not evidence):
  name      normalized name (dictionary-translated, legal forms stripped)
  sorted    the name's sorted unique tokens (word-order changes)
  first+no  first sorted name token + first house number

Output is a candidate_pairs.tsv for approach 2 --candidates-file; merge the
scores with merge_shards.py --scores-extra.

    python scripts/key_candidates.py --dataset-root dataset --out key_pairs.tsv
"""
import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from shared import name_dictionary  # noqa: E402
from shared.data_loader import load_split  # noqa: E402
from shared.submission import write_candidate_pairs  # noqa: E402
from shared.text_utils import normalize_address_series, normalize_name_series  # noqa: E402


def keys(df):
    nn = normalize_name_series(df["business_name"])
    srt = nn.map(lambda x: " ".join(sorted(set(x.split()))))
    na = normalize_address_series(df["business_address"], df["country"])
    num = na.str.extract(r"(\d+)")[0].fillna("").str.lstrip("0")
    first = srt.map(lambda x: x.split()[0] if x else "")
    fn = [f"{a}|{b}" if a and b else "" for a, b in zip(first, num)]
    return {"name": list(nn), "sorted": list(srt), "first+no": fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", nargs="+", default=["name", "sorted", "first+no"])
    ap.add_argument("--cap", type=int, default=5)
    ap.add_argument("--no-dictionary", action="store_true")
    args = ap.parse_args()
    if not args.no_dictionary:
        tr = load_split(args.dataset_root, "train")
        n = name_dictionary.install([tr["source1"], tr["source2"], tr["source3"]], tr["ground_truth"])
        print(f"name dictionary: {n} tokens", flush=True)
        del tr
    data = load_split(args.dataset_root, args.split)
    s1 = data["source1"].reset_index(drop=True)
    recs = pd.concat([data["source2"], data["source3"]], ignore_index=True)
    k1, k2 = keys(s1), keys(recs)
    print("keyed", flush=True)
    out: dict[str, list[str]] = collections.defaultdict(list)
    seen = set()
    for name in args.keys:
        cap = args.cap * 2 if name == "first+no" else args.cap
        idx = collections.defaultdict(list)
        for e, k, c in zip(s1["entity_id"], k1[name], s1["country"]):
            if k:
                idx[(c, k)].append(e)
        n = 0
        for r, k, c in zip(recs["entity_id"], k2[name], recs["country"]):
            es = idx.get((c, k)) if k else None
            if not es or len(es) > cap:
                continue
            for e in es:
                if (e, r) not in seen:
                    seen.add((e, r))
                    out[e].append(r)
                    n += 1
        print(f"{name}: {n} new pairs", flush=True)
    write_candidate_pairs(args.out, dict(out), list(s1["entity_id"]))
    print(f"{len(seen)} pairs for {len(out)} entities -> {args.out}")


if __name__ == "__main__":
    main()
