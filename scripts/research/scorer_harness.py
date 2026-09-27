"""Scorer experiments on the cached approach-2 validation candidates
(feature_lab_cache.pkl: 1.2M pairs, 17 base features, entity-level half split).

Each variant trains XGBoost on the is_tr half and reports macro F_0.5
(exclusive assignment, best of a threshold sweep) overall and per country,
plus the per-country-threshold variant. Candidate feature groups target the
failure categories read from sampled failing pairs:
  numfuzzy  -- house numbers damaged by noise ("1219" vs "219", "2225" vs "2223")
  rarity    -- how distinctive the shared name tokens are (name-only matches
               against empty-address records score a flat ~0.49 today)
  skeleton  -- consonant-skeleton similarity, robust to transliterated Indic
               script ("maay knstrkshns" vs "my constructions")

    python scripts/research/scorer_harness.py <feature_lab_cache.pkl>
"""
import math
import pickle
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cpdist
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared.eval import f_beta_for_entity  # noqa: E402
from shared.submission import exclusive_assignment  # noqa: E402

T0 = time.time()
NUM_RE = re.compile(r"\d+")


def log(m):
    print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)


def nums(a):
    return [n.lstrip("0") or "0" for n in NUM_RE.findall(a)]


def num_fuzzy(a, b):
    na, nb = nums(a), nums(b)
    if not na or not nb:
        return (0.5, 0.5, 0.5)
    first = Levenshtein.normalized_similarity(na[0], nb[0])
    def close(x, y):
        return x == y or (len(x) >= 2 and len(y) >= 2 and Levenshtein.distance(x, y) <= 1)
    frac = sum(any(close(x, y) for y in nb) for x in na) / len(na)
    # any number of one side fuzzily present on the other (house number moved)
    anyc = float(any(close(x, y) for x in na[:2] for y in nb))
    return (first, frac, anyc)


SK_MAP = str.maketrans({"c": "k", "q": "k", "z": "s", "v": "w", "x": "k", "j": "g"})
VOW = re.compile(r"[aeiouyh]")


def skeleton(s):
    out = []
    for t in s.split():
        t = t.replace("ph", "f").replace("sh", "s").translate(SK_MAP)
        t = t[0] + VOW.sub("", t[1:]) if t else t
        t = re.sub(r"(.)\1+", r"\1", t)
        out.append(t)
    return " ".join(out)


def main():
    C = pickle.load(open(sys.argv[1], "rb"))
    meta, X, y, is_tr, truth, recs = C["meta"], C["X"], C["y"], C["is_tr"], C["truth"], C["recs"]
    country = pickle.load(open(sys.argv[2], "rb"))["country"] if len(sys.argv) > 2 else {}
    del C
    log(f"{len(meta)} pairs loaded")
    s_ids = [s for s, _, _ in meta]
    c_ids = [c for _, c, _ in meta]
    na = [recs[s][0] for s in s_ids]; nb = [recs[c][0] for c in c_ids]
    aa = [recs[s][1] for s in s_ids]; ab = [recs[c][1] for c in c_ids]

    extra = {}
    extra["numfuzzy"] = np.array([num_fuzzy(a, b) for a, b in zip(aa, ab)], dtype=np.float32)
    log("numfuzzy")

    # token DF over the ~1M distinct candidate records (a 10% slice of the pool
    # near the validation entities: a proxy for full-pool DF)
    rec_names = [v[0] for k, v in recs.items() if not k.startswith("S1")]
    df = Counter(t for n in rec_names for t in set(n.split()))
    name_count = Counter(rec_names)
    N = len(rec_names)
    idf = lambda t: math.log((N + 1) / (df.get(t, 0) + 1))
    rar = []
    for a, b in zip(na, nb):
        ta, tb = set(a.split()), set(b.split())
        sh, un = ta & tb, ta | tb
        wu = sum(idf(t) for t in un) or 1.0
        rar.append((sum(idf(t) for t in sh) / wu, max((idf(t) for t in sh), default=0.0),
                    math.log1p(name_count.get(b, 0)), sum(idf(t) for t in ta)))
    extra["rarity"] = np.array(rar, dtype=np.float32)
    log("rarity")

    ska = {k: (skeleton(v[0]), skeleton(v[1])) for k, v in recs.items()}
    fz = lambda sc, a, b: cpdist(a, b, scorer=sc, workers=-1, dtype=np.float32) / 100
    ska_n = [ska[s][0] for s in s_ids]; skb_n = [ska[c][0] for c in c_ids]
    ska_a = [ska[s][1] for s in s_ids]; skb_a = [ska[c][1] for c in c_ids]
    extra["skeleton"] = np.column_stack([
        fz(fuzz.token_set_ratio, ska_n, skb_n), fz(fuzz.token_sort_ratio, ska_n, skb_n),
        fz(fuzz.token_set_ratio, ska_a, skb_a)])
    log("skeleton")
    del ska, ska_n, skb_n, ska_a, skb_a

    te_meta = [m for m, t in zip(meta, is_tr) if not t]
    te_ents = {m[0] for m in te_meta}
    truth_te = {s: truth.get(s, set()) for s in te_ents}
    ctry_te = {s: country.get(s, "?") for s in te_ents}
    thrs = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    def evaluate(label, Xf, weight=None, params=None):
        p = dict(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                 eval_metric="logloss", random_state=42, device="cuda", tree_method="hist")
        p.update(params or {})
        clf = XGBClassifier(**p)
        clf.fit(Xf[is_tr], y[is_tr], sample_weight=None if weight is None else weight[is_tr])
        pr = clf.predict_proba(Xf[~is_tr])[:, 1]
        scored = {}
        for (s, c, _), q in zip(te_meta, pr):
            scored.setdefault(s, []).append((c, float(q)))
        exc = exclusive_assignment(scored)
        per = {}  # thr -> {country: [f...]}
        for t in thrs:
            fs = {}
            for s in te_ents:
                P = {c for c, q in exc.get(s, []) if q >= t}
                fs.setdefault(ctry_te[s], []).append(f_beta_for_entity(P, truth_te[s]))
            per[t] = fs
        glob = {t: sum(sum(v) for v in fs.values()) / len(te_ents) for t, fs in per.items()}
        bt = max(glob, key=glob.get)
        cs = sorted(per[bt])
        by_c = {c: max((np.mean(per[t][c]), t) for t in thrs) for c in cs}
        pc = sum(max(sum(per[t][c]) for t in thrs) for c in cs) / len(te_ents)
        txt = "  ".join(f"{c} {np.mean(per[bt][c]):.4f} (own-best {by_c[c][0]:.4f}@{by_c[c][1]})" for c in cs)
        log(f"{label:34s} F0.5 {glob[bt]:.4f} @{bt}  per-country-thr {pc:.4f}  | {txt}")
        return glob[bt], pr

    base, _ = evaluate("base 17", X)
    for k, v in extra.items():
        evaluate(f"+ {k}", np.column_stack([X, v]))
    allx = np.column_stack([X] + list(extra.values()))
    evaluate("+ all three", allx)
    evaluate("+ all three, 1000 trees d8 lr.05", allx,
             params=dict(n_estimators=1000, max_depth=8, learning_rate=0.05))
    # empty-address interaction made explicit: nothing new, XGB can split on it


if __name__ == "__main__":
    main()
