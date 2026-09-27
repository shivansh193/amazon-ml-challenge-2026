"""Round 2 on the same harness: start from base 17 + numfuzzy + rarity +
skeleton (round-1 winner) and test features aimed at the false positives
(near-duplicate distractors at the same address) and at name-only pairs.

  legal     -- legal form read from the RAW name (LLC/Inc/Corp/PC/Co/LLP/
               Pvt Ltd/Ltd/Trust), which normalize_name strips: same /
               conflict / unknown. FP sample: 22% conflict vs 7% for true pairs.
  unmatched -- IDF mass of name tokens present on only one side (the
               distractor's swapped word: "Jhansi Care" vs "Jhansi Value")
  context   -- entity-level: this pair's name/address similarity minus the
               entity's best, and how many of its candidates have a near-exact
               name (earlier gap-to-best on base features was flat; retested
               with the new features present)

    python scripts/research/scorer_harness2.py <feature_lab_cache.pkl> <country pkl> <raw_names.pkl>
"""
import math
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorer_harness as h  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402
from rapidfuzz.process import cpdist  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402
from shared.eval import f_beta_for_entity  # noqa: E402
from shared.submission import exclusive_assignment  # noqa: E402

FORMS = [("llc", r"l\.?\s*l\.?\s*c\.?"), ("llp", r"l\.?\s*l\.?\s*p\.?"), ("inc", r"inc\.?|incorporated"),
         ("corp", r"corp\.?|corporation"), ("pc", r"p\.\s*c\.?|pc"), ("co", r"co\.?|company"),
         ("lp", r"l\.?\s*p\.?"), ("pvtltd", r"(?:pvt\.?|private)\s*(?:ltd\.?|limited)"),
         ("ltd", r"ltd\.?|limited"), ("trust", r"trust")]
FORM_RES = [(k, re.compile(r"(?:^|[\s\[\(,])(?:" + p + r")(?:\]|\)|,|\s|$)")) for k, p in FORMS]


def legal_form(n):
    n = n.lower()
    for k, rx in FORM_RES:
        if rx.search(n):
            return k
    return None


def main():
    C = pickle.load(open(sys.argv[1], "rb"))
    meta, X, y, is_tr, truth, recs = C["meta"], C["X"], C["y"], C["is_tr"], C["truth"], C["recs"]
    country = pickle.load(open(sys.argv[2], "rb"))["country"]
    raw = pickle.load(open(sys.argv[3], "rb"))
    del C
    s_ids = [s for s, _, _ in meta]; c_ids = [c for _, c, _ in meta]
    na = [recs[s][0] for s in s_ids]; nb = [recs[c][0] for c in c_ids]
    aa = [recs[s][1] for s in s_ids]; ab = [recs[c][1] for c in c_ids]

    num = np.array([h.num_fuzzy(a, b) for a, b in zip(aa, ab)], dtype=np.float32)
    rec_names = [v[0] for k, v in recs.items() if not k.startswith("S1")]
    df = Counter(t for n in rec_names for t in set(n.split()))
    name_count = Counter(rec_names)
    N = len(rec_names)
    idf = lambda t: math.log((N + 1) / (df.get(t, 0) + 1))
    rar, unm = [], []
    for a, b in zip(na, nb):
        ta, tb = set(a.split()), set(b.split())
        sh, un = ta & tb, ta | tb
        wu = sum(idf(t) for t in un) or 1.0
        rar.append((sum(idf(t) for t in sh) / wu, max((idf(t) for t in sh), default=0.0),
                    math.log1p(name_count.get(b, 0)), sum(idf(t) for t in ta)))
        # unmatched tokens, fuzzy-forgiven: a token counts as matched if some
        # token on the other side is >= 80 similar (typo noise)
        def unmatched(x, other):
            return sum(idf(t) for t in x if not any(fuzz.ratio(t, o) >= 80 for o in other))
        unm.append((unmatched(ta, tb), unmatched(tb, ta)))
    rar = np.array(rar, dtype=np.float32); unm = np.array(unm, dtype=np.float32)
    h.log("rarity/unmatched")
    sk = {k: (h.skeleton(v[0]), h.skeleton(v[1])) for k, v in recs.items()}
    fz = lambda sc, a, b: cpdist(a, b, scorer=sc, workers=-1, dtype=np.float32) / 100
    skel = np.column_stack([fz(fuzz.token_set_ratio, [sk[s][0] for s in s_ids], [sk[c][0] for c in c_ids]),
                            fz(fuzz.token_sort_ratio, [sk[s][0] for s in s_ids], [sk[c][0] for c in c_ids]),
                            fz(fuzz.token_set_ratio, [sk[s][1] for s in s_ids], [sk[c][1] for c in c_ids])])
    del sk
    B = np.column_stack([X, num, rar, skel])
    h.log("round-1 features")

    fa = {k: legal_form(v) for k, v in raw.items()}
    legal = np.array([(0.5 if fa.get(s) is None or fa.get(c) is None else float(fa[s] == fa[c]),
                       float(fa.get(c) is not None)) for s, c in zip(s_ids, c_ids)], dtype=np.float32)
    FN = h  # noqa
    ntsr = X[:, 1]; atsr = X[:, 5]
    d = pd.DataFrame({"s": s_ids, "n": ntsr, "a": atsr, "nx": (X[:, 2] >= 0.95).astype(float)})
    g = d.groupby("s")
    ctx = np.column_stack([(g["n"].transform("max") - d["n"]).to_numpy(),
                           (g["a"].transform("max") - d["a"]).to_numpy(),
                           g["nx"].transform("sum").to_numpy()]).astype(np.float32)
    h.log(f"legal form conflict rate: pos {np.mean(legal[y == 1, 0] == 0):.3f}  neg {np.mean(legal[y == 0, 0] == 0):.3f}")

    te_meta = [m for m, t in zip(meta, is_tr) if not t]
    te_ents = {m[0] for m in te_meta}
    truth_te = {s: truth.get(s, set()) for s in te_ents}
    ctry_te = {s: country.get(s, "?") for s in te_ents}
    thrs = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    amiss_te = X[~is_tr, 12]

    def evaluate(label, Xf):
        clf = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                            eval_metric="logloss", random_state=42, device="cuda")
        clf.fit(Xf[is_tr], y[is_tr])
        pr = clf.predict_proba(Xf[~is_tr])[:, 1]
        scored = {}
        for (s, c, _), q in zip(te_meta, pr):
            scored.setdefault(s, []).append((c, float(q)))
        exc = exclusive_assignment(scored)
        best = None
        for t in thrs:
            fs = {}
            for s in te_ents:
                P = {c for c, q in exc.get(s, []) if q >= t}
                fs.setdefault(ctry_te[s], []).append(f_beta_for_entity(P, truth_te[s]))
            tot = sum(sum(v) for v in fs.values()) / len(te_ents)
            if best is None or tot > best[0]:
                best = (tot, t, {c: np.mean(v) for c, v in fs.items()})
        yt = y[~is_tr]
        m = amiss_te == 1
        acc = (pr >= best[1])
        h.log(f"{label:30s} F0.5 {best[0]:.4f} @{best[1]}  " + "  ".join(f"{c} {v:.4f}" for c, v in sorted(best[2].items()))
              + f"  | empty-addr pairs: recall {acc[m & (yt == 1)].mean():.3f} prec {yt[m & acc].mean():.3f}")

    import os
    if not os.environ.get("ROUND3"):
        evaluate("round-1 (17+num+rar+skel)", B)
        evaluate("+ legal", np.column_stack([B, legal]))
        evaluate("+ unmatched", np.column_stack([B, unm]))
        evaluate("+ context", np.column_stack([B, ctx]))
        evaluate("+ legal+unmatched+context", np.column_stack([B, legal, unm, ctx]))
        return
    # round 3: raw-name similarity (legal suffix, honorifics, brackets kept;
    # only lowercased) on top of round-2 winners
    R = np.column_stack([B, legal, unm])
    rl = lambda i: raw.get(i, "").lower()
    ra, rb = [rl(s) for s in s_ids], [rl(c) for c in c_ids]
    rawf = np.column_stack([fz(fuzz.ratio, ra, rb), fz(fuzz.token_set_ratio, ra, rb), fz(fuzz.token_sort_ratio, ra, rb)])
    h.log("raw-name features")
    evaluate("round-2 (B+legal+unmatched)", R)
    evaluate("+ raw-name ratios", np.column_stack([R, rawf]))
    evaluate("base 17 + legal only", np.column_stack([X, legal]))
    global XGBClassifier
    _X = XGBClassifier
    XGBClassifier = lambda **k: _X(**{**k, "n_estimators": 1000, "max_depth": 8, "learning_rate": 0.05})
    evaluate("base 17 @1000/d8", X)
    evaluate("round-2 + raw @1000/d8", np.column_stack([R, rawf]))


if __name__ == "__main__":
    main()
