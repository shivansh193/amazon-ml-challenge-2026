"""Kaggle-ready: retrieve with the current best char settings (max_df 0.03,
top-40 main pass + both targeted passes) on a validation sample and dump the
true pairs that are STILL not retrieved, with raw text, so they can be
categorized locally.

    python scripts/research/dump_retrieval_misses.py --dataset-root <data> \
        --val-sample 20000 --out retrieval_misses.tsv

Output TSV columns: country, s1_id, s1_name, s1_address, rec_id, rec_name,
rec_address, n_true (entity's true-record count), n_retrieved_true.
Also prints pair recall / oracle F_0.5 for the sample (should match
char-variants' 0.9495 / 0.9810 at 50k).
"""
import argparse
import random
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.blocking import normalize_records  # noqa: E402
from shared.char_blocking import _INDIC_SCRIPT_RE, _char_topk, record_text  # noqa: E402
from shared.data_loader import ground_truth_to_dict, load_split  # noqa: E402
from shared.eval import macro_f_beta, train_val_split  # noqa: E402

T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--val-sample", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--max-df", type=float, default=0.03)
    ap.add_argument("--extra-k", type=int, default=3)
    ap.add_argument("--out", default="retrieval_misses.tsv")
    args = ap.parse_args()

    data = load_split(args.dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]
    _, val_ids = train_val_split(gt, val_fraction=0.2, seed=args.seed)
    val_ids = set(random.Random(args.seed).sample(sorted(val_ids), min(args.val_sample, len(val_ids))))
    truth = {k: v for k, v in ground_truth_to_dict(gt).items() if k in val_ids}

    q_all = normalize_records(s1[s1["entity_id"].isin(val_ids)])
    pool = pd.concat([normalize_records(s2), normalize_records(s3)], ignore_index=True)
    raw_names = pd.concat([s2["business_name"], s3["business_name"]], ignore_index=True)
    pool["_no_address"] = pool["address"].fillna("").str.strip() == ""
    pool["_indic_name"] = raw_names.fillna("").str.contains(_INDIC_SCRIPT_RE, regex=True).to_numpy()
    log(f"normalized {len(q_all)} val entities, {len(pool)} records")

    cand = {}
    for country in sorted(q_all["country"].dropna().unique()):
        q = q_all[q_all["country"] == country]
        p = pool[pool["country"] == country]
        found = _char_topk(record_text(q), record_text(p), p["entity_id"].to_numpy(), args.k, args.max_df)
        for sub, field in ((p[p["_no_address"]], "name"), (p[p["_indic_name"]], "address")):
            if sub.empty or args.extra_k <= 0:
                continue
            q_text = q[field].fillna("") if field == "address" else record_text(q, "name")
            p_text = sub[field].fillna("") if field == "address" else record_text(sub, "name")
            extra = _char_topk(q_text, p_text, sub["entity_id"].to_numpy(), args.extra_k, args.max_df)
            found = [list(dict.fromkeys(a + b)) for a, b in zip(found, extra)]
        cand.update(zip(q["entity_id"], found))
        log(f"{country} done")

    true_pairs = [(s, r) for s, rs in truth.items() for r in rs]
    missed = [(s, r) for s, r in true_pairs if r not in set(cand.get(s, []))]
    oracle = {s: truth[s] & set(cand.get(s, [])) for s in truth}
    print(f"pair recall {1 - len(missed) / len(true_pairs):.4f}  oracle F0.5 {macro_f_beta(oracle, truth):.4f}  "
          f"missed pairs {len(missed)}", flush=True)

    s1_raw = s1.set_index("entity_id")
    other = pd.concat([s2, s3]).set_index("entity_id")
    rows = []
    for s, r in missed:
        a, b = s1_raw.loc[s], other.loc[r]
        rows.append({"country": a["country"], "s1_id": s, "s1_name": a["business_name"],
                     "s1_address": a["business_address"], "rec_id": r, "rec_name": b["business_name"],
                     "rec_address": b["business_address"], "n_true": len(truth[s]),
                     "n_retrieved_true": len(oracle[s])})
    pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)
    log(f"wrote {len(rows)} missed pairs to {args.out}")


if __name__ == "__main__":
    main()
