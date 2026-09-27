"""Measure shared.char_blocking.char_block_candidates end to end at test-like
scale: ALL train Source-1 entities are retrieved for (so reverse passes see
every entity a record could belong to, as at test time), and pair recall,
the oracle macro F_0.5 ceiling and the real candidate count are reported on
the usual 50k validation sample.

    python scripts/measure_char_blocking.py --dataset-root dataset --ngram 3 4 --reverse-k 1
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.char_blocking import char_block_candidates  # noqa: E402
from shared.data_loader import ground_truth_to_dict, load_split  # noqa: E402
from shared.eval import macro_f_beta, train_val_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--val-sample", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-candidates", type=int, default=20)
    ap.add_argument("--max-df", type=float, default=0.03)
    ap.add_argument("--ngram", type=int, nargs=2, default=[3, 3])
    ap.add_argument("--reverse-k", type=int, default=0)
    ap.add_argument("--extra-k", type=int, default=3)
    ap.add_argument("--query-keep", type=int, default=0)
    ap.add_argument("--skeleton-pass", action="store_true")
    ap.add_argument("--s1-sample-only", action="store_true",
                    help="retrieve only for the validation sample (fast; reverse then sees a subset of S1)")
    args = ap.parse_args()
    t0 = time.time()

    data = load_split(args.dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]
    _, val_ids = train_val_split(gt, val_fraction=0.2, seed=args.seed)
    val_ids = set(random.Random(args.seed).sample(sorted(val_ids), min(args.val_sample, len(val_ids))))
    truth = {k: v for k, v in ground_truth_to_dict(gt).items() if k in val_ids}
    true_pairs = {(s, r) for s, recs in truth.items() for r in recs}

    if args.s1_sample_only:
        s1 = s1[s1["entity_id"].isin(val_ids)]
    cands = char_block_candidates(s1, s2, s3, max_candidates=args.max_candidates, max_df=args.max_df,
                                  extra_k=args.extra_k, ngram_range=tuple(args.ngram), reverse_k=args.reverse_k,
                                  query_keep=args.query_keep, skeleton_pass=args.skeleton_pass)
    got = {(s, r) for s in truth for r in cands.get(s, [])}
    oracle = {s: truth[s] & set(cands.get(s, [])) for s in truth}
    sizes = [len(cands.get(s, [])) for s in truth]
    print(f"\nsettings: {vars(args)}")
    print(f"pair recall {len(got & true_pairs) / len(true_pairs):.4f}   oracle F0.5 {macro_f_beta(oracle, truth):.4f}   "
          f"candidates/entity mean {np.mean(sizes):.1f} p95 {np.percentile(sizes, 95):.0f} max {max(sizes)}   "
          f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
