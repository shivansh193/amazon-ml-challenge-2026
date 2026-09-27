"""Second stage: re-score every (Source-1, record) pair with the competition
around it, which the pairwise scorer never sees.

"Health Foundation | 299 Sabbathday Road" vs "Health Foundation LP | 301
SABBATHDAY ROAD" scores 0.07 pairwise (house numbers differ), yet no other
Source-1 entity comes close for that record -- so it is the owner. Features:
the pair's score, its rank and margin on the record side (vs the record's other
Source-1 candidates) and on the entity side, and simple counts.

Train on a validation score pickle (scripts/decoding_lab.py --out), apply to
merged test scores:
    python scripts/stage2.py train --val-pickle v.pkl --model stage2.json
    (merge_shards.py --stage2 stage2.json applies it)
"""
import argparse
import collections
import pickle
import sys
from pathlib import Path

import numpy as np

FEATURES = ["p", "rec_rank", "rec_margin", "rec_n", "rec_n_hi", "ent_rank", "ent_margin_next",
            "ent_n", "ent_n_hi", "ent_sum_hi", "rec_second"]


def features(scored: dict[str, list[tuple[str, float]]]):
    """scored: s1 -> [(record, p)]. Returns (keys, X) with keys [(s1, record)]."""
    by_rec = collections.defaultdict(list)
    for s, pairs in scored.items():
        for r, p in pairs:
            by_rec[r].append((p, s))
    rec_stats = {}
    for r, lst in by_rec.items():
        lst.sort(reverse=True)
        ps = [p for p, _ in lst]
        rec_stats[r] = (ps, {s: i for i, (_, s) in enumerate(lst)})
    keys, rows = [], []
    for s, pairs in scored.items():
        ps = sorted((p for _, p in pairs), reverse=True)
        n_hi = sum(p >= 0.5 for p in ps)
        sum_hi = sum(p for p in ps if p >= 0.5)
        order = sorted(pairs, key=lambda x: -x[1])
        for i, (r, p) in enumerate(order):
            rps, rrank = rec_stats[r]
            k = rrank[s]
            other = rps[1] if k == 0 and len(rps) > 1 else (rps[0] if k > 0 else 0.0)
            nxt = order[i + 1][1] if i + 1 < len(order) else 0.0
            keys.append((s, r))
            rows.append([p, k, p - other, len(rps), sum(x >= 0.5 for x in rps), i, p - nxt,
                         len(pairs), n_hi, sum_hi, rps[1] if len(rps) > 1 else 0.0])
    return keys, np.asarray(rows, dtype=np.float32)


def rescore(model, scored):
    keys, X = features(scored)
    p2 = model.predict_proba(X)[:, 1]
    out = collections.defaultdict(list)
    for (s, r), p in zip(keys, p2):
        out[s].append((r, float(p)))
    return {s: out.get(s, []) for s in scored}


def load_model(path):
    from xgboost import XGBClassifier
    m = XGBClassifier()
    m.load_model(path)
    return m


def train(args):
    from xgboost import XGBClassifier
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))
    from shared.eval import macro_f_beta
    from shared.submission import exclusive_assignment

    d = pickle.load(open(args.val_pickle, "rb"))
    sc, tr = d["scored"], d["truth"]
    owner = {r: s for s, t in tr.items() for r in t}
    # test-like: a record owned by an entity outside the slice would face its
    # owner on test; drop it rather than teach "unopposed wrong entity"
    in_slice = set(tr)
    all_owned = set()
    if args.ground_truth:
        import pandas as pd
        gt = pd.read_csv(args.ground_truth, sep="\t", dtype=str, keep_default_na=False)
        for m in gt["matched_entity_ids"]:
            all_owned.update(filter(None, m.split(",")))
    outside = all_owned - set(owner)
    sc = {s: [(r, p) for r, p in v if r not in outside] for s, v in sc.items()}
    ents = sorted(sc)
    rng = np.random.default_rng(0)
    rng.shuffle(ents)
    half = len(ents) // 2

    def fit(ids):
        sub = {s: sc[s] for s in ids}
        keys, X = features(sub)
        y = np.array([owner.get(r) == s for s, r in keys], dtype=np.int32)
        m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.9, eval_metric="logloss", n_jobs=-1)
        m.fit(X, y)
        return m

    def evaluate(m, ids, label):
        sub = {s: sc[s] for s in ids}
        truth = {s: tr[s] for s in ids}
        base = exclusive_assignment(sub)
        new = exclusive_assignment(rescore(m, sub)) if m is not None else None
        for t in args.thresholds:
            b = macro_f_beta({s: {r for r, p in v if p >= t} for s, v in base.items()}, truth)
            line = f"{label} thr={t:.2f}  stage1={b:.4f}"
            if new is not None:
                n = macro_f_beta({s: {r for r, p in v if p >= t} for s, v in new.items()}, truth)
                line += f"  stage2={n:.4f}"
            print(line, flush=True)

    m = fit(ents[:half])
    evaluate(m, ents[half:], "held-out half")
    final = fit(ents)
    final.save_model(args.model)
    print(f"saved {args.model}; importances:",
          dict(sorted(zip(FEATURES, final.feature_importances_.round(3)), key=lambda x: -x[1])))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--val-pickle", required=True)
    t.add_argument("--ground-truth", default="dataset/train/train_ground_truth.tsv")
    t.add_argument("--model", required=True)
    t.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7])
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
