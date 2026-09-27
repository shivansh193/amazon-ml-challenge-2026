"""Sample failing pairs from a decoding-lab score pickle and attach raw text.

Buckets (exclusive assignment + threshold): rejected (true, retrieved, not
predicted), fp (predicted, not true), missed (true, never retrieved), plus
accepted true pairs as a control. Streams the train TSVs in chunks and keeps
only the ids needed, so memory stays small.

    python scripts/research/sample_failures.py <scores.pkl> <out.pkl> [per_bucket]
"""
import pickle
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared.submission import exclusive_assignment  # noqa: E402

THR = 0.7


def stream(path, ids):
    parts = []
    for ch in pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, chunksize=500_000):
        parts.append(ch[ch["entity_id"].isin(ids)])
    return pd.concat(parts)


def main():
    lab = pickle.load(open(sys.argv[1], "rb"))
    out_path = sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    rng = random.Random(0)
    exc = exclusive_assignment(lab["scored"])
    raw = {s: dict(v) for s, v in lab["scored"].items()}
    kept = {s: dict(v) for s, v in exc.items()}
    buckets = {"rejected": [], "fp": [], "missed": [], "accepted": []}
    for s, T in lab["truth"].items():
        C = set(lab["candidates"].get(s, []))
        P = {c for c, p in kept.get(s, {}).items() if p >= THR}
        ctry = lab["country"].get(s)
        for r in (T & C) - P:
            buckets["rejected"].append((s, r, raw.get(s, {}).get(r), ctry))
        for r in P - T:
            buckets["fp"].append((s, r, raw[s][r], ctry))
        for r in T - C:
            buckets["missed"].append((s, r, None, ctry))
        for r in P & T:
            buckets["accepted"].append((s, r, raw[s][r], ctry))
    sample = []
    for b, rows in buckets.items():
        for ctry in ("us", "india"):
            sub = [x for x in rows if x[3] == ctry]
            for x in rng.sample(sub, min(k, len(sub))):
                sample.append((b,) + x)
    s1_ids = {x[1] for x in sample}
    rec_ids = {x[2] for x in sample}
    # context: the entity's true records and top-scored candidates
    for b, s, r, sc, c in list(sample):
        rec_ids |= set(lab["truth"][s])
        rec_ids |= {cid for cid, _ in sorted(raw.get(s, {}).items(), key=lambda t: -t[1])[:5]}
    d = ROOT / "dataset" / "train"
    s1 = stream(d / "train_source1.tsv", s1_ids)
    other = pd.concat([stream(d / "train_source2.tsv", rec_ids), stream(d / "train_source3.tsv", rec_ids)])
    text = {row.entity_id: (row.business_name, row.business_address, row.country)
            for df in (s1, other) for row in df.itertuples(index=False)}
    pickle.dump({"sample": sample, "text": text, "truth": {x[1]: lab["truth"][x[1]] for x in sample},
                 "scores": {x[1]: raw.get(x[1], {}) for x in sample},
                 "cands": {x[1]: lab["candidates"].get(x[1], []) for x in sample}},
                open(out_path, "wb"))
    print({b: len(v) for b, v in buckets.items()}, len(sample), len(text))


if __name__ == "__main__":
    main()
