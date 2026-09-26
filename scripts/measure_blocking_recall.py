"""How much true-pair recall does text blocking lose to the per-entity cap,
and how much would a record-side (reverse) pass recover?

Blocking only, no training. Measures on a sample of validation S1 entities,
but against the FULL pools on both sides -- the forward ranking needs the full
S2+S3 pool's document frequencies, and the reverse ranking must see every S1
entity a record could belong to (as at test time), or a record whose true home
is outside the sample would wrongly pick a sampled entity.

Reported per variant: pair recall (true (S1, record) pairs retrieved) and
entity recall (entities with at least one true match retrieved; the "recall
ceiling" local_validate prints counts singletons as reachable, this doesn't).

    python scripts/measure_blocking_recall.py --dataset-root dataset --val-sample 50000
"""
import argparse
import random
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.blocking import (  # noqa: E402
    DEFAULT_MAX_TOKEN_DF,
    DEFAULT_MAX_TOKEN_DF_RATIO,
    _capped_join,
    _explode_address_word_tokens,
    _explode_name_tokens,
    normalize_records,
)
from shared.data_loader import ground_truth_to_dict, load_split  # noqa: E402
from shared.eval import train_val_split  # noqa: E402

_T0 = time.time()


def _log(msg):
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


def _text_tokens(records):
    return pd.concat(
        [_explode_name_tokens(records), _explode_address_word_tokens(records)], ignore_index=True
    ).drop_duplicates(subset=["entity_id", "token"])


def _ranked(joined, query_col):
    # _capped_join emits each query entity's kept rows in descending-score order
    joined = joined.copy()
    joined["rank"] = joined.groupby(query_col).cumcount()
    return joined


def _pairs(df, s1_col, rec_col):
    return set(zip(df[s1_col], df[rec_col]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--val-sample", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--forward-caps", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--reverse-ks", type=int, nargs="+", default=[1, 2, 3, 5])
    args = ap.parse_args()

    data = load_split(args.dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]
    _, val_ids = train_val_split(gt, val_fraction=0.2, seed=args.seed)
    val_ids = sorted(val_ids)
    val_ids = set(random.Random(args.seed).sample(val_ids, min(args.val_sample, len(val_ids))))
    truth = {k: v for k, v in ground_truth_to_dict(gt).items() if k in val_ids and v}
    true_pairs = {(s, r) for s, recs in truth.items() for r in recs}
    true_recs = {r for _, r in true_pairs}
    _log(f"{len(truth)} non-singleton val entities, {len(true_pairs)} true pairs")

    s1_rec = normalize_records(s1)
    other_rec = pd.concat([normalize_records(s2), normalize_records(s3)], ignore_index=True)
    _log("normalized")
    s1_tok = _text_tokens(s1_rec)
    other_tok = _text_tokens(other_rec)
    del s1_rec, other_rec
    _log(f"tokens: s1 {len(s1_tok)}, other {len(other_tok)}")

    fwd = _ranked(_capped_join(
        s1_tok[s1_tok["entity_id"].isin(truth)], other_tok,
        DEFAULT_MAX_TOKEN_DF, max(args.forward_caps), DEFAULT_MAX_TOKEN_DF_RATIO,
    ), "entity_id_s1")
    _log("forward join done")

    rev = _ranked(_capped_join(
        other_tok[other_tok["entity_id"].isin(true_recs)], s1_tok,
        DEFAULT_MAX_TOKEN_DF, max(args.reverse_ks), DEFAULT_MAX_TOKEN_DF_RATIO,
    ), "entity_id_s1")  # query column here is the record
    _log("reverse join done")

    def report(label, got):
        hit = got & true_pairs
        ents = {s for s, _ in hit}
        print(f"  {label:34s} pair recall {len(hit) / len(true_pairs):.4f}   "
              f"entity recall {len(ents) / len(truth):.4f}", flush=True)

    print("\n=== forward (per-S1 cap), text pass only ===")
    fwd_sets = {}
    for k in sorted(args.forward_caps):
        fwd_sets[k] = _pairs(fwd[fwd["rank"] < k], "entity_id_s1", "entity_id_other")
        report(f"forward top-{k}", fwd_sets[k])

    print("\n=== reverse (per-record top-k S1), true records only ===")
    rev_sets = {}
    for k in sorted(args.reverse_ks):
        rev_sets[k] = _pairs(rev[rev["rank"] < k], "entity_id_other", "entity_id_s1")
        report(f"reverse top-{k}", rev_sets[k])

    print("\n=== union ===")
    base = min(args.forward_caps)
    for k in sorted(args.reverse_ks):
        report(f"forward top-{base} + reverse top-{k}", fwd_sets[base] | rev_sets[k])
    print(f"\nnote: digit/phonetic passes excluded, so absolute numbers sit below "
          f"local_validate's ceiling; compare variants against each other.")


if __name__ == "__main__":
    main()
