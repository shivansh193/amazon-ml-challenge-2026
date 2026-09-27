"""Decompose the lost macro F_0.5 of a decoding-lab score pickle into
counterfactual buckets, overall and per country.

For each validation entity (truth T, retrieved candidates C, predicted P after
exclusive assignment + threshold):
  - fix_fp:        drop false positives (P & T)            -> gain = precision loss
  - fix_rejected:  add true records that were retrieved but not predicted
  - fix_retrieval: add true records never retrieved (on top of fix_rejected)
Gains are computed sequentially (fp, then rejected, then retrieval) so they
sum to the total loss.

    python scripts/research/loss_decomposition.py <scores.pkl> [threshold]
"""
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.eval import f_beta_for_entity  # noqa: E402
from shared.submission import exclusive_assignment  # noqa: E402


def decompose(lab, threshold):
    exc = exclusive_assignment(lab["scored"])
    raw = {s: dict(v) for s, v in lab["scored"].items()}
    kept = {s: dict(v) for s, v in exc.items()}
    out = defaultdict(lambda: Counter())
    rej_reason = defaultdict(Counter)
    for s, T in lab["truth"].items():
        ctry = lab["country"].get(s, "?")
        C = set(lab["candidates"].get(s, []))
        P = {c for c, p in kept.get(s, {}).items() if p >= threshold}
        f0 = f_beta_for_entity(P, T)
        P1 = P & T
        f1 = f_beta_for_entity(P1, T) if T else (1.0)
        P2 = (T & C) | P1
        f2 = f_beta_for_entity(P2, T) if T else 1.0
        f3 = 1.0
        o = out[ctry]
        o["n"] += 1
        o["loss_total"] += 1 - f0
        o["loss_fp"] += f1 - f0
        o["loss_rejected"] += f2 - f1
        o["loss_retrieval"] += f3 - f2
        o["singleton"] += not T
        o["fp_singleton"] += (not T) and bool(P)
        o["true_pairs"] += len(T)
        o["pairs_retrieved"] += len(T & C)
        o["pairs_pred_true"] += len(P1)
        o["pairs_fp"] += len(P - T)
        # why were retrieved true records rejected?
        for r in (T & C) - P:
            sc = raw.get(s, {}).get(r)
            if sc is None:
                rej_reason[ctry]["not_scored"] += 1
            elif r not in kept.get(s, {}):
                rej_reason[ctry]["lost_to_exclusivity"] += 1
            elif sc >= 0.5:
                rej_reason[ctry]["score_0.5_to_thr"] += 1
            elif sc >= 0.2:
                rej_reason[ctry]["score_0.2_to_0.5"] += 1
            else:
                rej_reason[ctry]["score_below_0.2"] += 1
    return out, rej_reason


def main():
    lab = pickle.load(open(sys.argv[1], "rb"))
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
    out, rej = decompose(lab, thr)
    tot = Counter()
    for c in out.values():
        tot.update(c)
    out["ALL"] = tot
    N = tot["n"]
    print(f"threshold {thr}, {N} entities; losses as macro-F0.5 points of the WHOLE set")
    print(f"{'country':8s} {'n':>6s} {'F0.5':>7s} {'fp':>7s} {'rejected':>9s} {'retrieval':>9s} "
          f"{'pairRec':>8s} {'pairPrec':>8s} {'fpSingl':>7s}")
    for c, o in sorted(out.items()):
        print(f"{c:8s} {o['n']:6d} {1 - o['loss_total'] / o['n']:7.4f} {o['loss_fp'] / N:7.4f} "
              f"{o['loss_rejected'] / N:9.4f} {o['loss_retrieval'] / N:9.4f} "
              f"{o['pairs_pred_true'] / o['true_pairs']:8.4f} "
              f"{o['pairs_pred_true'] / max(1, o['pairs_pred_true'] + o['pairs_fp']):8.4f} "
              f"{o['fp_singleton']:7d}")
    print("\nwithin-country loss (points of that country's own F0.5):")
    for c, o in sorted(out.items()):
        n = o["n"]
        print(f"  {c:8s} fp {o['loss_fp'] / n:.4f}  rejected {o['loss_rejected'] / n:.4f}  "
              f"retrieval {o['loss_retrieval'] / n:.4f}  retrieved-pair recall {o['pairs_retrieved'] / o['true_pairs']:.4f}")
    print("\nretrieved-but-not-predicted true pairs, by reason:")
    for c, r in sorted(rej.items()):
        print(f"  {c:8s}", dict(r))


if __name__ == "__main__":
    main()
