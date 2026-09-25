"""Ensemble matching_results.tsv from the independent approaches.

Highest-EV untapped step under macro-F_0.5. Approaches 1/2/4 all share the same
blocking recall ceiling (~29%, see shared/blocking.py docstring), so they are
*not* independently diverse on recall -- but their match predictions are
independently produced (different models/features), so agreement between them
is a strong precision signal, and F_0.5 weights precision 2x. This script
aggregates per-(s1, match) agreement across N outputs so you can pick the best
combination *before* burning a submission.

Strategies (operate on sets of matched ids per source1 entity):
  union        -> a match is kept if ANY approach predicts it  (maximizes recall)
  intersection -> a match is kept only if ALL approaches predict it (max precision)
  majority     -> kept if >= ceil(k/2) approaches agree (k = #inputs)
  weighted     -> kept if sum(weights[i] for predicting it) >= --vote-threshold

--local-validate scores every input *and* the ensemble against train
ground_truth (read via shared.data_loader.load_split) and prints macro-F_0.5, so
you ship the winner, not your hope.

Run (pick a winner before submitting):
    python scripts/ensemble.py \
        --inputs output/01_*/matching_results.tsv \
                 output/02_*/matching_results.tsv \
                 output/04_*/matching_results.tsv \
        --strategy majority \
        --local-validate --dataset-root dataset \
        --output output/ensemble/matching_results.tsv
"""
import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.eval import macro_f_beta  # noqa: E402
from shared.data_loader import load_split, ground_truth_to_dict  # noqa: E402
from shared.submission import read_id_map, write_matching_results  # noqa: E402


def read_tsv_matches(path) -> dict[str, set[str]]:
    """Load a matching_results.tsv into dict[source1_entity_id, set[matched_id]]."""
    return {s1: set(v) for s1, v in read_id_map(path).items()}


def _all_keys(inputs: list[dict[str, set[str]]]) -> list[str]:
    seen: set[str] = set()
    order: list[str] = []
    for d in inputs:
        for k in d:
            if k not in seen:
                seen.add(k)
                order.append(k)
    return order


def ensemble_union(inputs: list[dict[str, set[str]]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for d in inputs:
        for k, v in d.items():
            out.setdefault(k, set()).update(v)
    for k in _all_keys(inputs):
        out.setdefault(k, set())
    return out


def ensemble_intersection(inputs: list[dict[str, set[str]]]) -> dict[str, set[str]]:
    keys = _all_keys(inputs)
    out: dict[str, set[str]] = {}
    for k in keys:
        sets = [d.get(k, set()) for d in inputs]
        out[k] = set.intersection(*sets) if sets else set()
    return out


def ensemble_majority(inputs: list[dict[str, set[str]]], threshold: int | None = None) -> dict[str, set[str]]:
    """Keep a match if it appears in >= threshold (default ceil(k/2)) inputs."""
    if not inputs:
        return {}
    thr = threshold if threshold is not None else math.ceil(len(inputs) / 2)
    votes: dict[str, dict[str, int]] = {}
    for d in inputs:
        for k, v in d.items():
            box = votes.setdefault(k, {})
            for m in v:
                box[m] = box.get(m, 0) + 1
    out: dict[str, set[str]] = {}
    for k, counts in votes.items():
        out[k] = {m for m, c in counts.items() if c >= thr}
    for k in _all_keys(inputs):
        out.setdefault(k, set())
    return out


def ensemble_weighted(
    inputs: list[dict[str, set[str]]], weights: list[float], vote_threshold: float | None
) -> dict[str, set[str]]:
    """Keep a match if the sum of weights of approaches predicting it >= threshold
    (default threshold = sum(weights)/2)."""
    if len(weights) != len(inputs):
        raise ValueError(f"--weights needs one per input: got {len(weights)} weights, {len(inputs)} inputs")
    thr = vote_threshold if vote_threshold is not None else sum(weights) / 2.0
    votes: dict[str, dict[str, float]] = {}
    for d, w in zip(inputs, weights):
        for k, v in d.items():
            box = votes.setdefault(k, {})
            for m in v:
                box[m] = box.get(m, 0.0) + w
    out: dict[str, set[str]] = {}
    for k, scores in votes.items():
        out[k] = {m for m, s in scores.items() if s >= thr}
    for k in _all_keys(inputs):
        out.setdefault(k, set())
    return out


STRATEGIES = {
    "union": ensemble_union,
    "intersection": ensemble_intersection,
    "majority": ensemble_majority,
}


def build_predictions(inputs, strategy, args):
    if strategy == "weighted":
        return ensemble_weighted(inputs, args.weights, args.vote_threshold)
    fn = STRATEGIES[strategy]
    if strategy == "majority":
        return fn(inputs, args.majority_threshold)
    return fn(inputs)


def score_inputs(inputs, truth, labels):
    """Print macro-F_0.5 for each input + return the per-input scores dict."""
    def pred_from(d):
        # ensure every truth source1 id is present (missing -> empty set = all FN)
        return {k: d.get(k, set()) for k in truth}
    scores = {}
    for label, d in zip(labels, inputs):
        s = macro_f_beta(pred_from(d), truth)
        scores[label] = s
        print(f"  {label:42s} macro-F_0.5 = {s:.4f}")
    return scores


def _load_truth(dataset_root):
    data = load_split(dataset_root, "train")
    gt = ground_truth_to_dict(data["ground_truth"])
    source1_ids = list(data["source1"]["entity_id"])
    return gt, source1_ids


def main():
    ap = argparse.ArgumentParser(description="Ensemble approach matching_results.tsv outputs.")
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="two or more matching_results.tsv paths to combine")
    ap.add_argument("--strategy", default="majority", choices=["union", "intersection", "majority", "weighted"],
                    help="how per-(s1,match) votes are aggregated (default: majority)")
    ap.add_argument("--weights", type=float, nargs="+", default=None,
                    help="per-input weights (only for --strategy weighted)")
    ap.add_argument("--vote-threshold", type=float, default=None,
                    help="threshold for weighted vote (default: sum(weights)/2)")
    ap.add_argument("--majority-threshold", type=int, default=None,
                    help="override majority threshold (default: ceil(k/2))")
    ap.add_argument("--output", required=True,
                    help="where to write the ensembled matching_results.tsv")
    ap.add_argument("--local-validate", action="store_true",
                    help="score each input + the ensemble against train ground_truth")
    ap.add_argument("--dataset-root", default="dataset",
                    help="dataset dir (used for --local-validate truth + source1 ids)")
    ap.add_argument("--source1-ids", default=None,
                    help="optional one-id-per-line file for output coverage; defaults to the union of --inputs' source1 ids")
    args = ap.parse_args()

    if len(args.inputs) < 2:
        ap.error("--strategy union/intersection/majority/weighted needs >=2 --inputs")

    inputs = [read_tsv_matches(p) for p in args.inputs]
    labels = [f"{i}:{Path(p).parent.name}" for i, p in enumerate(args.inputs)]

    if args.local_validate:
        truth, train_s1_ids = _load_truth(args.dataset_root)
        print(f"local-validate: {len(train_s1_ids)} source1 train entities, {sum(1 for v in truth.values() if v)} with >=1 match")
        score_inputs(inputs, truth, labels)

    result = build_predictions(inputs, args.strategy, args)

    all_s1_ids: list[str]
    if args.source1_ids:
        all_s1_ids = [line.strip() for line in Path(args.source1_ids).read_text().splitlines() if line.strip()]
    else:
        all_s1_ids = sorted(set().union(*[set(d) for d in inputs]) if inputs else [])

    if args.local_validate:
        s = macro_f_beta({k: result.get(k, set()) for k in truth}, truth)
        print(f"  {'ENSEMBLE (' + args.strategy + ')':42s} macro-F_0.5 = {s:.4f}")

    out_path = Path(args.output)
    write_matching_results(out_path, result, all_s1_ids)
    n_matched = sum(1 for v in result.values() if v)
    print(f"wrote {out_path}: {n_matched}/{len(all_s1_ids)} entities with >=1 match "
          f"({len(all_s1_ids)} rows)")


if __name__ == "__main__":
    main()
