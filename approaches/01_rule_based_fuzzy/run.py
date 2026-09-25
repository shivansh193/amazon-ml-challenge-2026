"""Approach 1: Rule-based fuzzy matching (no trained model).

Blocking: inverted index on normalized-name tokens (same country required),
plus a second index on numeric address tokens (PIN/postal codes, building
numbers) to catch DBA/trade-name cases where the business name differs but
the address doesn't. Candidates are the union of both, deduped.

Scoring: weighted rapidfuzz similarity over name + address, hard-gated on
exact country match (country is a clean label per the problem statement, not
a noisy field, so mismatches are rejected outright rather than penalized).
A candidate is kept as a match if its score clears --threshold; a Source-1
entity can end up with zero, one, or many matches.

Run:
    python approaches/01_rule_based_fuzzy/run.py \
        --dataset-root dataset --output-dir output/01_rule_based_fuzzy

Tune --threshold against your own held-out F_0.5 (shared/eval.py) before
spending a submission on it -- see local_validate() below for a ready-made
sweep over the training ground truth.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.data_loader import ground_truth_to_dict, load_split  # noqa: E402
from shared.eval import macro_f_beta, train_val_split  # noqa: E402
from shared.submission import write_candidate_pairs, write_matching_results  # noqa: E402
from shared.text_utils import normalize_address, normalize_name, tokenize  # noqa: E402

NAME_WEIGHT = 0.5
NAME_SET_WEIGHT = 0.2
ADDRESS_WEIGHT = 0.3


def _digit_tokens(address: str) -> list[str]:
    """Numeric tokens (PIN codes, building/house numbers) length >= 4 --
    strong signal when present, absent when the address lacks them."""
    return [tok for tok in address.split() if tok.isdigit() and len(tok) >= 4]


def _build_indexes(df):
    """Return (name_token_index, address_digit_index, country_by_id, record_by_id).

    name_token_index / address_digit_index: token -> set(entity_id)
    """
    name_index: dict[str, set] = defaultdict(set)
    addr_index: dict[str, set] = defaultdict(set)
    country_by_id: dict[str, str] = {}
    record_by_id: dict[str, dict] = {}

    for row in df.itertuples(index=False):
        norm_name = normalize_name(row.business_name)
        norm_addr = normalize_address(row.business_address)
        country_by_id[row.entity_id] = row.country.strip().lower()
        record_by_id[row.entity_id] = {
            "name": norm_name,
            "address": norm_addr,
        }
        for tok in tokenize(norm_name):
            name_index[tok].add(row.entity_id)
        for tok in _digit_tokens(norm_addr):
            addr_index[tok].add(row.entity_id)

    return name_index, addr_index, country_by_id, record_by_id


def block(s1, s2, s3):
    """Return dict[s1_entity_id, list[candidate_entity_id]] from Source 2 + 3."""
    name_idx2, addr_idx2, country2, _ = _build_indexes(s2)
    name_idx3, addr_idx3, country3, _ = _build_indexes(s3)

    candidates: dict[str, list[str]] = {}
    for row in s1.itertuples(index=False):
        norm_name = normalize_name(row.business_name)
        norm_addr = normalize_address(row.business_address)
        country = row.country.strip().lower()

        found: set[str] = set()
        for tok in tokenize(norm_name):
            for cid in name_idx2.get(tok, ()):
                if country2.get(cid) == country:
                    found.add(cid)
            for cid in name_idx3.get(tok, ()):
                if country3.get(cid) == country:
                    found.add(cid)
        # address-based recall net: catches DBA/trade-name mismatches when a
        # PIN/building number lines up, regardless of name overlap
        for tok in _digit_tokens(norm_addr):
            found.update(addr_idx2.get(tok, ()))
            found.update(addr_idx3.get(tok, ()))

        candidates[row.entity_id] = sorted(found)

    return candidates


def score_pair(record_a: dict, record_b: dict) -> float:
    name_sim = fuzz.token_sort_ratio(record_a["name"], record_b["name"]) / 100
    name_set_sim = fuzz.token_set_ratio(record_a["name"], record_b["name"]) / 100
    addr_sim = fuzz.token_set_ratio(record_a["address"], record_b["address"]) / 100
    return NAME_WEIGHT * name_sim + NAME_SET_WEIGHT * name_set_sim + ADDRESS_WEIGHT * addr_sim


def score_and_match(candidates, s1, s2, s3, threshold: float):
    """Score every (s1, candidate) pair, keep those above `threshold` and
    with matching country. Return dict[s1_entity_id, list[matched_entity_id]].
    """
    _, _, country2, records2 = _build_indexes(s2)
    _, _, country3, records3 = _build_indexes(s3)
    country_by_other = {**country2, **country3}
    records_by_other = {**records2, **records3}

    s1_by_id = {
        row.entity_id: {
            "name": normalize_name(row.business_name),
            "address": normalize_address(row.business_address),
            "country": row.country.strip().lower(),
        }
        for row in s1.itertuples(index=False)
    }

    matches: dict[str, list[str]] = {}
    for s1_id, cand_ids in candidates.items():
        rec_a = s1_by_id[s1_id]
        kept = []
        for cand_id in cand_ids:
            if country_by_other.get(cand_id) != rec_a["country"]:
                continue
            score = score_pair(rec_a, records_by_other[cand_id])
            if score >= threshold:
                kept.append(cand_id)
        if kept:
            matches[s1_id] = kept

    return matches


def local_validate(dataset_root: str, thresholds: list[float], val_fraction: float = 0.2):
    """Sweep thresholds on a held-out split of train/, report macro F_0.5 for
    each so you can pick --threshold with evidence instead of a guess.
    """
    data = load_split(dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]

    _, val_ids = train_val_split(gt, val_fraction=val_fraction)
    val_ids = set(val_ids)
    s1_val = s1[s1["entity_id"].isin(val_ids)]
    truth = {k: v for k, v in ground_truth_to_dict(gt).items() if k in val_ids}

    candidates = block(s1_val, s2, s3)

    # recall ceiling: how many true matches are even reachable after blocking
    reachable = sum(
        1 for s1_id, matched in truth.items()
        if not matched or matched & set(candidates.get(s1_id, []))
    )
    print(f"Blocking recall ceiling: {reachable}/{len(truth)} entities have all/no matches reachable")

    for threshold in thresholds:
        matches = score_and_match(candidates, s1_val, s2, s3, threshold)
        predictions = {sid: set(v) for sid, v in matches.items()}
        score = macro_f_beta(predictions, truth)
        print(f"threshold={threshold:.2f}  macro F_0.5={score:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/01_rule_based_fuzzy")
    ap.add_argument("--threshold", type=float, default=0.82)
    ap.add_argument(
        "--local-validate", action="store_true",
        help="sweep thresholds on a held-out split of train/ instead of writing a submission",
    )
    args = ap.parse_args()

    if args.local_validate:
        local_validate(args.dataset_root, thresholds=[0.70, 0.75, 0.80, 0.82, 0.85, 0.90, 0.95])
        return

    data = load_split(args.dataset_root, args.split)
    s1, s2, s3 = data["source1"], data["source2"], data["source3"]
    all_s1_ids = list(s1["entity_id"])

    candidates = block(s1, s2, s3)
    matches = score_and_match(candidates, s1, s2, s3, args.threshold)

    out_dir = Path(args.output_dir)
    write_candidate_pairs(out_dir / "candidate_pairs.tsv", candidates, all_s1_ids)
    write_matching_results(out_dir / "matching_results.tsv", matches, all_s1_ids)

    n_matched = sum(1 for v in matches.values() if v)
    print(f"{n_matched}/{len(all_s1_ids)} Source-1 entities got >=1 match")
    print(f"Wrote {out_dir / 'matching_results.tsv'} and {out_dir / 'candidate_pairs.tsv'}")


if __name__ == "__main__":
    main()
