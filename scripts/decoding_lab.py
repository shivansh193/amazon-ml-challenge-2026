"""Score once, then run decoding experiments on the saved scores.

Stage 1 (skipped with --from-pickle): approach 2's block -> train -> score on a
held-out slice of train, dumped to --out as a pickle. This is the expensive
part (blocking the ~10M-record pool), so do it once on Kaggle.

Stage 2 (seconds): on those scores, print
  R0 -- miss-type breakdown per S1 entity, overall and by country, so we know
        whether losses are recall (never retrieved), threshold (retrieved but
        rejected), or collisions (wrong entity chosen);
  R3 -- margin-gated decoding (shared/decoding.py) vs exclusive_assignment()
        at each global threshold.

    python scripts/decoding_lab.py --dataset-root dataset --out scores.pkl
    python scripts/decoding_lab.py --from-pickle scores.pkl
"""
import argparse
import importlib.util
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.data_loader import ground_truth_to_dict, load_split  # noqa: E402
from shared.decoding import margin_gated_assignment  # noqa: E402
from shared.eval import macro_f_beta, train_val_split  # noqa: E402
from shared.submission import exclusive_assignment  # noqa: E402

_T0 = time.time()


def _log(msg: str) -> None:
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


def _load_approach2():
    path = ROOT / "approaches" / "02_ml_classifier_features" / "run.py"
    spec = importlib.util.spec_from_file_location("approach02_run", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["approach02_run"] = module
    spec.loader.exec_module(module)
    return module


def score_validation(args) -> dict:
    a2 = _load_approach2()
    data = load_split(args.dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]

    train_ids, val_ids = train_val_split(gt, val_fraction=0.2, seed=args.seed)
    gt_train = gt[gt["source1_entity_id"].isin(set(train_ids))]
    if args.name_dictionary:  # learned from the train portion only
        from shared import name_dictionary
        _log(f"name dictionary: {name_dictionary.install([s1, s2, s3], gt_train)} native-script tokens")
        a2.USE_NAME_DICTIONARY = True
    if len(gt_train) > args.max_train_entities:
        gt_train = gt_train.sample(n=args.max_train_entities, random_state=args.seed)
    s1_train = s1[s1["entity_id"].isin(set(gt_train["source1_entity_id"]))]

    val_ids = sorted(val_ids)
    if len(val_ids) > args.val_sample:
        val_ids = random.Random(args.seed).sample(val_ids, args.val_sample)
    val_ids = set(val_ids)
    s1_val = s1[s1["entity_id"].isin(val_ids)]

    _log(f"blocking {len(s1_train)} train + {len(s1_val)} val entities vs {len(s2) + len(s3)} records")
    if args.retrieval == "char":
        from shared.char_blocking import char_block_candidates
        a2.block = char_block_candidates  # _train_classifier_on uses the module global too
    all_candidates = a2.block(pd.concat([s1_train, s1_val], ignore_index=True), s2, s3)
    candidates = {k: all_candidates[k] for k in s1_val["entity_id"]}

    _log("training classifier")
    clf, featurizer = a2._train_classifier_on(
        s1_train, s2, s3, gt_train, 5, args.seed,
        a2.DEFAULT_MAX_CANDIDATES, a2.DEFAULT_MAX_TOKEN_DF, a2.DEFAULT_MAX_TOKEN_DF_RATIO,
        True, None, max_train_entities=args.max_train_entities, candidates=all_candidates,
    )
    del all_candidates

    _log("scoring val candidates")
    scored = a2.predict_probs(clf, featurizer, candidates, s1_val, s2, s3)
    truth = {k: v for k, v in ground_truth_to_dict(gt).items() if k in val_ids}
    country = dict(zip(s1_val["entity_id"], s1_val["country"].str.strip().str.lower()))
    return {"scored": scored, "candidates": candidates, "truth": truth, "country": country}


def _matches(assigned, threshold):
    return {sid: {cid for cid, p in pairs if p >= threshold} for sid, pairs in assigned.items()}


def miss_type(truth_set, cand_set, predicted):
    if not truth_set:
        return "correct_singleton" if not predicted else "false_positive_singleton"
    if not (truth_set & cand_set):
        return "never_retrieved"
    if not predicted:
        return "retrieved_but_rejected"
    if not (predicted & truth_set):
        return "wrong_entity_chosen"
    return "correct_full" if predicted == truth_set else "partial_match"


def report_r0(lab, threshold):
    predicted = _matches(exclusive_assignment(lab["scored"]), threshold)
    by_cat, by_country, loss = Counter(), {}, Counter()
    for sid, truth_set in lab["truth"].items():
        pred = predicted.get(sid, set())
        cat = miss_type(truth_set, set(lab["candidates"].get(sid, [])), pred)
        by_cat[cat] += 1
        by_country.setdefault(lab["country"].get(sid, "?"), Counter())[cat] += 1
        # F_0.5 points lost by this entity -- what each category actually costs
        loss[cat] += 1.0 - macro_f_beta({sid: pred}, {sid: truth_set})

    n = sum(by_cat.values())
    print(f"\n=== R0: miss types at threshold {threshold:.2f} (exclusive), {n} val entities ===")
    print(f"  {'category':26s} {'entities':>9s} {'share':>7s} {'F0.5 lost':>10s}")
    for cat, c in by_cat.most_common():
        print(f"  {cat:26s} {c:9d} {100 * c / n:6.1f}% {loss[cat] / n:10.4f}")
    print(f"  {'total F0.5 lost':26s} {'':9s} {'':7s} {sum(loss.values()) / n:10.4f}")
    for ctry, counts in sorted(by_country.items()):
        cn = sum(counts.values())
        print(f"\n  {ctry} ({cn} entities)")
        for cat, c in counts.most_common():
            print(f"    {cat:24s} {c:8d} {100 * c / cn:6.1f}%")


def report_r3(lab, thresholds, margins):
    exclusive = exclusive_assignment(lab["scored"])
    print("\n=== R3: margin-gated decoding vs exclusive_assignment ===")
    print(f"  {'threshold':>9s} {'baseline':>9s} " + " ".join(f"m={m:<5.2f}" for m in margins))
    gated = {m: margin_gated_assignment(lab["scored"], min_margin=m) for m in margins}
    for t in thresholds:
        base = macro_f_beta(_matches(exclusive, t), lab["truth"])
        cells = " ".join(f"{macro_f_beta(_matches(gated[m], t), lab['truth']):7.4f}" for m in margins)
        print(f"  {t:9.2f} {base:9.4f} {cells}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--from-pickle", default=None, help="skip scoring, load a previous --out")
    ap.add_argument("--out", default="decoding_lab_scores.pkl")
    ap.add_argument("--max-train-entities", type=int, default=60_000)
    ap.add_argument("--val-sample", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retrieval", choices=["token", "char"], default="token")
    ap.add_argument("--name-dictionary", action="store_true")
    ap.add_argument("--r0-threshold", type=float, default=0.85)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.7, 0.8, 0.85, 0.9, 0.95])
    ap.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.1, 0.2, 0.3])
    args = ap.parse_args()

    if args.from_pickle:
        with open(args.from_pickle, "rb") as f:
            lab = pickle.load(f)
    else:
        lab = score_validation(args)
        with open(args.out, "wb") as f:
            pickle.dump(lab, f, protocol=pickle.HIGHEST_PROTOCOL)
        _log(f"saved scores to {args.out}")

    report_r0(lab, args.r0_threshold)
    report_r3(lab, args.thresholds, args.margins)


if __name__ == "__main__":
    main()
