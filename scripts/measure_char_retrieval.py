"""Character-trigram TF-IDF retrieval recall, on the same validation sample
as scripts/measure_blocking_recall.py (word-token forward top-20 there:
pair recall 0.6545, entity recall 0.7720).

The noise in this dataset is character-level ("Cfusotm" for "Custom",
"5OFTAWRE" for "SOFTWARE", "Iimaprojct" for "Infraproject"): one typo removes
a whole word from word-token blocking, but only 2-3 of its ~10 trigrams. For
each country, S2+S3 records are TF-IDF vectorized on char_wb 3-grams and
every validation S1 entity keeps its top-k by cosine.

    python scripts/measure_char_retrieval.py --dataset-root dataset
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.blocking import normalize_records  # noqa: E402
from shared.data_loader import ground_truth_to_dict, load_split  # noqa: E402
from shared.eval import train_val_split  # noqa: E402

_T0 = time.time()


def _log(msg):
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


def _topn_scipy(Q, PT, k, chunk=500):
    out = []
    for st in range(0, Q.shape[0], chunk):
        C = (Q[st:st + chunk] @ PT).tocsr()
        for i in range(C.shape[0]):
            s, e = C.indptr[i], C.indptr[i + 1]
            d, ix = C.data[s:e], C.indices[s:e]
            if e - s > k:
                sel = np.argpartition(-d, k)[:k]
                d, ix = d[sel], ix[sel]
            out.append(ix[np.argsort(-d)])
    return out


def topn(Q, PT, k):
    """Per query row: pool column indices of its top-k cosine scores, best first."""
    try:
        from sparse_dot_topn import sp_matmul_topn
        C = sp_matmul_topn(Q, PT, top_n=k, sort=True, n_threads=os.cpu_count() or 1).tocsr()
        return [C.indices[C.indptr[i]:C.indptr[i + 1]] for i in range(C.shape[0])]
    except Exception as e:  # missing package or API mismatch: slower but equivalent
        _log(f"sparse_dot_topn unavailable ({type(e).__name__}: {e}); using scipy fallback")
        return _topn_scipy(Q, PT, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--val-sample", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 50])
    ap.add_argument("--max-df", type=float, default=0.01,
        help="drop trigrams in more than this fraction of the pool (stopword-like, and the main cost)")
    args = ap.parse_args()

    data = load_split(args.dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]
    _, val_ids = train_val_split(gt, val_fraction=0.2, seed=args.seed)
    val_ids = set(random.Random(args.seed).sample(sorted(val_ids), min(args.val_sample, len(val_ids))))
    truth = {k: v for k, v in ground_truth_to_dict(gt).items() if k in val_ids and v}
    true_pairs = {(s, r) for s, recs in truth.items() for r in recs}
    _log(f"{len(truth)} non-singleton val entities, {len(true_pairs)} true pairs")

    q_rec = normalize_records(s1[s1["entity_id"].isin(truth)])
    pool = pd.concat([normalize_records(s2), normalize_records(s3)], ignore_index=True)
    for df in (q_rec, pool):
        df["name"] = df["name"].fillna("")
        df["address"] = df["address"].fillna("")
    _log(f"normalized: {len(q_rec)} queries, {len(pool)} pool records")

    variants = {
        "name only": lambda df: df["name"],
        "name + address": lambda df: df["name"] + " " + df["address"],
    }
    kmax = max(args.ks)
    found = {v: {k: set() for k in args.ks} for v in variants}
    for country in sorted(q_rec["country"].unique()):
        q = q_rec[q_rec["country"] == country].reset_index(drop=True)
        p = pool[pool["country"] == country].reset_index(drop=True)
        p_ids = p["entity_id"].to_numpy()
        for vname, text in variants.items():
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=1,
                                  max_df=args.max_df, sublinear_tf=True, dtype=np.float32)
            P = vec.fit_transform(text(p))
            Q = vec.transform(text(q))
            _log(f"{country} / {vname}: pool {P.shape}, nnz {P.nnz}")
            hits = topn(Q, P.T.tocsr(), kmax)
            for qi, cols in enumerate(hits):
                s1_id = q["entity_id"].iat[qi]
                ranked = p_ids[cols]
                for k in args.ks:
                    found[vname][k].update((s1_id, r) for r in ranked[:k])
            del P, Q, hits
            _log(f"{country} / {vname}: done")

    print("\n=== char-trigram TF-IDF retrieval (word-token top-20 baseline: pair 0.6545, entity 0.7720) ===")
    for vname in variants:
        for k in args.ks:
            hit = found[vname][k] & true_pairs
            ents = {s for s, _ in hit}
            print(f"  {vname:15s} top-{k:<3d} pair recall {len(hit) / len(true_pairs):.4f}   "
                  f"entity recall {len(ents) / len(truth):.4f}", flush=True)
    both = (found["name only"][20] | found["name + address"][20]) & true_pairs
    print(f"  {'union of both':15s} top-20  pair recall {len(both) / len(true_pairs):.4f}")


if __name__ == "__main__":
    main()
