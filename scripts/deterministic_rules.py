"""Deterministic record -> Source-1 assignments that the learned scorer misses.

Indic rule: Source-2/3 names in a native script are word-by-word
transliterations of the entity's English name ("गुड इम्पेक्स प्राइवेट लिमिटेड"
= "Good Impex Private Limited"). The token dictionary is learned at run time
from the training ground truth (position-aligned pairs of equal token count),
never hand-written. A translated name is matched on the exact normalized name
within its country; ties go to the entity with the most shared address tokens.

On a validation slice (dictionary learned without it) the translated name finds
the right entity for 88% of Indic-script records at 97% precision.

Address rule (--address-rule): a record whose normalized address, house number
included, equals exactly one Source-1 entity's address in its country.

    python scripts/deterministic_rules.py --train-dir dataset/train --test-dir dataset/test \
        --out rules.tsv
"""
import argparse
import collections
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from shared.text_utils import normalize_name, normalize_address_series, normalize_name_series  # noqa: E402

NON_LATIN = re.compile(r"[^\x00-ɏ\s\W\d]")
_TOKEN_SPLIT = re.compile(r"[\s,.()\[\]&-]+")
_NUM = re.compile(r"\d+")


def _read(path):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _tokens(s):
    return [t for t in _TOKEN_SPLIT.split(s.lower()) if t]


def learn_dictionary(train_dir: Path) -> dict[str, str]:
    names = {}
    for f in ("source1", "source2", "source3"):
        df = _read(train_dir / f"train_{f}.tsv")
        names.update(zip(df["entity_id"], df["business_name"]))
    gt = _read(train_dir / "train_ground_truth.tsv")
    votes = collections.defaultdict(collections.Counter)
    for s, m in zip(gt["source1_entity_id"], gt["matched_entity_ids"]):
        english = _tokens(names.get(s, ""))
        for r in filter(None, m.split(",")):
            native = names.get(r, "")
            if not NON_LATIN.search(native):
                continue
            toks = _tokens(native)
            if len(toks) == len(english):
                for n, e in zip(toks, english):
                    if NON_LATIN.search(n):
                        votes[n][e] += 1
    return {n: c.most_common(1)[0][0] for n, c in votes.items()}


def translate(name: str, dic: dict[str, str]) -> str:
    return "".join(dic.get(p.lower(), p) if NON_LATIN.search(p) else p for p in re.split(r"(\s+)", name))


def indic_rule(s1, recs, dic):
    s1_nn = normalize_name_series(s1["business_name"])
    s1_na = normalize_address_series(s1["business_address"], s1["country"])
    idx = collections.defaultdict(list)
    for e, nn, na, c in zip(s1["entity_id"], s1_nn, s1_na, s1["country"]):
        idx[(c, nn)].append((e, na))
    ind = recs[recs["business_name"].str.contains(NON_LATIN)]
    ind_na = normalize_address_series(ind["business_address"], ind["country"])
    out = {}
    for r, n, c, na in zip(ind["entity_id"], ind["business_name"], ind["country"], ind_na):
        cands = idx.get((c, normalize_name(translate(n, dic))))
        if not cands:
            continue
        at, nums = set(na.split()), set(_NUM.findall(na))
        out[r] = max(cands, key=lambda x: (len(set(x[1].split()) & at), len(set(_NUM.findall(x[1])) & nums)))[0]
    return out


def address_rule(s1, recs):
    s1_na = normalize_address_series(s1["business_address"], s1["country"])
    idx = collections.defaultdict(list)
    for e, na, c in zip(s1["entity_id"], s1_na, s1["country"]):
        if na and _NUM.search(na):
            idx[(c, na)].append(e)
    has = recs[recs["business_address"].str.strip() != ""]
    out = {}
    for r, c, na in zip(has["entity_id"], has["country"], normalize_address_series(has["business_address"], has["country"])):
        cands = idx.get((c, na))
        if cands and len(cands) == 1:
            out[r] = cands[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--address-rule", action="store_true")
    args = ap.parse_args()
    dic = learn_dictionary(Path(args.train_dir))
    print(f"dictionary: {len(dic)} native-script tokens", flush=True)
    d = Path(args.test_dir)
    s1 = _read(d / f"{args.split}_source1.tsv")
    recs = pd.concat([_read(d / f"{args.split}_source2.tsv"), _read(d / f"{args.split}_source3.tsv")])
    rows = [(r, e, "indic") for r, e in indic_rule(s1, recs, dic).items()]
    print(f"indic rule: {len(rows)} records", flush=True)
    if args.address_rule:
        seen = {r for r, _, _ in rows}
        extra = [(r, e, "address") for r, e in address_rule(s1, recs).items() if r not in seen]
        print(f"address rule: {len(extra)} records", flush=True)
        rows += extra
    pd.DataFrame(rows, columns=["record_id", "source1_entity_id", "rule"]).to_csv(args.out, sep="\t", index=False)
    print(f"{len(rows)} rule pairs -> {args.out}")


if __name__ == "__main__":
    main()
