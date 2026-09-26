"""Which char-retrieval settings raise the ceiling? For each variant, report
pair recall and the ORACLE macro F_0.5 (a perfect scorer on the retrieved
candidates: predict truth & candidates). The oracle for the current setup
(top-20, max_df 0.01, main pass only) was 0.938 on a validation slice, so
retrieval alone caps us there.

Same validation sample as measure_char_retrieval.py. Normalizes once; every
top-k is a prefix of the top-40 list.

    python scripts/measure_char_variants.py --dataset-root dataset
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.blocking import normalize_records  # noqa: E402
from shared.char_blocking import _INDIC_SCRIPT_RE, _char_topk, record_text  # noqa: E402
from shared.data_loader import ground_truth_to_dict, load_split  # noqa: E402
from shared.eval import macro_f_beta, train_val_split  # noqa: E402

_T0 = time.time()


def _log(msg):
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--val-sample", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-dfs", type=float, nargs="+", default=[0.01, 0.03])
    args = ap.parse_args()

    data = load_split(args.dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]
    _, val_ids = train_val_split(gt, val_fraction=0.2, seed=args.seed)
    val_ids = set(random.Random(args.seed).sample(sorted(val_ids), min(args.val_sample, len(val_ids))))
    truth = {k: v for k, v in ground_truth_to_dict(gt).items() if k in val_ids}
    true_pairs = {(s, r) for s, recs in truth.items() for r in recs}

    q_all = normalize_records(s1[s1["entity_id"].isin(val_ids)])
    pool = pd.concat([normalize_records(s2), normalize_records(s3)], ignore_index=True)
    raw_names = pd.concat([s2["business_name"], s3["business_name"]], ignore_index=True)
    pool["_no_address"] = pool["address"].fillna("").str.strip() == ""
    pool["_indic_name"] = raw_names.fillna("").str.contains(_INDIC_SCRIPT_RE, regex=True).to_numpy()
    _log(f"normalized {len(q_all)} val entities, {len(pool)} records "
         f"({pool['_no_address'].mean():.3f} no address, {pool['_indic_name'].mean():.3f} Indic name)")

    lists = {}  # variant -> {s1_id: [ids]}
    for country in sorted(q_all["country"].dropna().unique()):
        q = q_all[q_all["country"] == country]
        p = pool[pool["country"] == country]
        qids = list(q["entity_id"])
        for max_df in args.max_dfs:
            top = _char_topk(record_text(q), record_text(p), p["entity_id"].to_numpy(), 40, max_df)
            for k in (20, 30, 40):
                lists.setdefault(f"main top-{k} max_df={max_df}", {}).update(zip(qids, (t[:k] for t in top)))
            _log(f"{country} main max_df={max_df} done")
        sub = p[p["_no_address"]]
        name_pass = _char_topk(record_text(q, "name"), record_text(sub, "name"), sub["entity_id"].to_numpy(), 3, 0.01)
        sub = p[p["_indic_name"]]
        addr_pass = (_char_topk(q["address"].fillna(""), sub["address"].fillna(""), sub["entity_id"].to_numpy(), 3, 0.01)
                     if not sub.empty else [[] for _ in qids])
        lists.setdefault("extra name-only (no-address pool)", {}).update(zip(qids, name_pass))
        lists.setdefault("extra address-only (Indic-name pool)", {}).update(zip(qids, addr_pass))
        _log(f"{country} targeted passes done")

    def report(label, cand):
        got = {(s, r) for s, ids in cand.items() for r in ids}
        oracle = {s: truth[s] & set(cand.get(s, [])) for s in truth}
        print(f"  {label:52s} pair recall {len(got & true_pairs) / len(true_pairs):.4f}   "
              f"oracle F0.5 {macro_f_beta(oracle, truth):.4f}", flush=True)

    print("\n=== retrieval variants (oracle = perfect scorer on these candidates) ===")
    for label, cand in lists.items():
        if label.startswith("main"):
            report(label, cand)
    for df in args.max_dfs:
        for k in (20, 40):
            main = lists[f"main top-{k} max_df={df}"]
            merged = {s: list(dict.fromkeys(main.get(s, []) + lists["extra name-only (no-address pool)"].get(s, [])
                                            + lists["extra address-only (Indic-name pool)"].get(s, [])))
                      for s in truth}
            report(f"main top-{k} max_df={df} + both targeted passes", merged)


if __name__ == "__main__":
    main()
