"""How we compare texts in char retrieval: does it raise the oracle ceiling?

Variants (all against the same validation sample as measure_char_variants.py,
reporting pair recall and ORACLE macro F_0.5 = a perfect scorer on the
retrieved candidates; top-20 concat trigrams scored 0.938 on a slice):

  concat 3-gram       name + " " + address, char_wb (3,3)   (current)
  concat 3-4-gram     same text, char_wb (3,4)
  weighted w=...      separate name and address vectors, query side scaled so
                      the dot product is w*cos(name) + (1-w)*cos(address);
                      concatenating lets the longer address dominate
  + reverse top-k     each true record's own top-k S1 entities (full S1 pool),
                      unioned into the concat top-20

Memory-lean for a 16GB laptop: records are normalized in 1M-row chunks and
only normalized text is kept; one country at a time. Normalized data is
cached, so a rerun skips straight to the variants.

    python scripts/retrieval_lab.py --dataset-root dataset --cache <path>.pkl
"""
import argparse
import gc
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.blocking import normalize_records  # noqa: E402
from shared.char_blocking import record_text, topn  # noqa: E402
from shared.data_loader import ground_truth_to_dict  # noqa: E402
from shared.eval import macro_f_beta, train_val_split  # noqa: E402

_T0 = time.time()


def _log(msg):
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


def build_cache(root, val_sample, seed):
    gt = pd.read_csv(root / "train" / "train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False)
    _, val_ids = train_val_split(gt, val_fraction=0.2, seed=seed)
    val_ids = set(random.Random(seed).sample(sorted(val_ids), min(val_sample, len(val_ids))))
    truth = {k: v for k, v in ground_truth_to_dict(gt).items() if k in val_ids}
    del gt
    s1 = pd.read_csv(root / "train" / "train_source1.tsv", sep="\t", dtype=str, keep_default_na=False)
    s1n = normalize_records(s1)
    del s1
    _log(f"S1 normalized: {len(s1n)}")
    parts = []
    for src in ("source2", "source3"):
        for ch in pd.read_csv(root / "train" / f"train_{src}.tsv", sep="\t", dtype=str,
                              keep_default_na=False, chunksize=1_000_000):
            parts.append(normalize_records(ch))
            gc.collect()
        _log(f"{src} normalized")
    pool = pd.concat(parts, ignore_index=True)
    return {"truth": truth, "s1": s1n, "pool": pool}


def vec(ngrams, n_docs, max_df=0.01):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=ngrams, min_df=1,
                           max_df=max(int(max_df * n_docs), 50), sublinear_tf=True, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--val-sample", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if os.path.exists(args.cache):
        with open(args.cache, "rb") as f:
            C = pickle.load(f)
        _log("loaded cache")
    else:
        C = build_cache(Path(args.dataset_root), args.val_sample, args.seed)
        with open(args.cache, "wb") as f:
            pickle.dump(C, f, protocol=pickle.HIGHEST_PROTOCOL)
        _log("cache written")
    truth, s1n, pool = C["truth"], C["s1"], C["pool"]
    for df in (s1n, pool):
        df["name"] = df["name"].fillna("")
        df["address"] = df["address"].fillna("")
    true_pairs = {(s, r) for s, recs in truth.items() for r in recs}
    true_recs = {r for _, r in true_pairs}

    lists = {}  # variant -> {s1_id: [record ids best first]}
    rev = {}    # k -> {s1_id: [record ids]}
    for country in sorted(s1n["country"].dropna().unique()):
        q = s1n[s1n["entity_id"].isin(truth) & (s1n["country"] == country)]
        if q.empty:
            continue
        p = pool[pool["country"] == country]
        s1c = s1n[s1n["country"] == country]
        qids, pids = list(q["entity_id"]), p["entity_id"].to_numpy()

        for label, ngrams in (("concat 3-gram", (3, 3)), ("concat 3-4-gram", (3, 4))):
            v = vec(ngrams, len(p))
            P = v.fit_transform(record_text(p))
            hits = topn(v.transform(record_text(q)), P.T.tocsr(), 40)
            lists.setdefault(label, {}).update(zip(qids, (list(pids[h]) for h in hits)))
            if ngrams == (3, 3):
                # reverse: each true record's top-k S1 entities over the country's full S1 pool
                rmask = p["entity_id"].isin(true_recs).to_numpy()
                S = v.transform(record_text(s1c))
                s1ids = s1c["entity_id"].to_numpy()
                for rec_id, h in zip(pids[rmask], topn(P[rmask], S.T.tocsr(), 3)):
                    for k in (1, 2, 3):
                        for s in s1ids[h[:k]]:
                            rev.setdefault(k, {}).setdefault(s, []).append(rec_id)
                del S
            del P
            gc.collect()
            _log(f"{country} {label} done")

        vn, va = vec((3, 3), len(p)), vec((3, 3), len(p))
        Pn, Pa = vn.fit_transform(p["name"]), va.fit_transform(p["address"])
        Qn, Qa = vn.transform(q["name"]), va.transform(q["address"])
        PT = sp.hstack([Pn, Pa]).T.tocsr()
        for w in (0.5, 0.65):
            hits = topn(sp.hstack([w * Qn, (1 - w) * Qa]).tocsr(), PT, 40)
            lists.setdefault(f"weighted w={w}", {}).update(zip(qids, (list(pids[h]) for h in hits)))
        del PT
        # single-field passes over the full pool: sampled misses fail on ONE
        # field (junk/Indic name with a good address, empty or partial address)
        for label, Qf, Pf in (("name-only", Qn, Pn), ("address-only", Qa, Pa)):
            hits = topn(Qf, Pf.T.tocsr(), 40)
            lists.setdefault(label, {}).update(zip(qids, (list(pids[h]) for h in hits)))
        del Pn, Pa
        gc.collect()
        _log(f"{country} weighted done")

    def report(label, cand):
        got = {(s, r) for s, ids in cand.items() for r in ids}
        oracle = {s: truth[s] & set(cand.get(s, [])) for s in truth}
        avg = np.mean([len(cand.get(s, [])) for s in truth])
        print(f"  {label:36s} pair recall {len(got & true_pairs) / len(true_pairs):.4f}   "
              f"oracle F0.5 {macro_f_beta(oracle, truth):.4f}   avg cands {avg:5.1f}", flush=True)

    print("\n=== retrieval lab ===")
    for label, cand in lists.items():
        for k in (20, 40):
            report(f"{label} top-{k}", {s: ids[:k] for s, ids in cand.items()})
    base = {s: ids[:20] for s, ids in lists["concat 3-gram"].items()}
    for k in (1, 2, 3):
        merged = {s: list(dict.fromkeys(base.get(s, []) + rev[k].get(s, []))) for s in truth}
        report(f"concat 3-gram top-20 + reverse top-{k}", merged)

    def union(parts):
        return {s: list(dict.fromkeys(x for label, k in parts for x in lists[label].get(s, [])[:k]))
                for s in truth}

    print("\n=== unions (the cross-encoder decides; these only widen candidates) ===")
    for main in ("concat 3-gram", "weighted w=0.5"):
        for side_k in (5, 10, 20):
            report(f"{main} 20 + name {side_k} + addr {side_k}",
                   union([(main, 20), ("name-only", side_k), ("address-only", side_k)]))
        report(f"{main} 40 + name 20 + addr 20",
               union([(main, 40), ("name-only", 20), ("address-only", 20)]))
    everything = union([("concat 3-gram", 40), ("concat 3-4-gram", 40), ("weighted w=0.5", 40),
                        ("weighted w=0.65", 40), ("name-only", 40), ("address-only", 40)])
    for k, recs in rev.items():
        if k == 3:
            for s, extra in recs.items():
                if s in everything:
                    everything[s] = list(dict.fromkeys(everything[s] + extra))
    report("EVERYTHING (all passes top-40 + reverse 3)", everything)


if __name__ == "__main__":
    main()
