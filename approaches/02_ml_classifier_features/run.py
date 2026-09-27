"""Approach 2: Classical ML classifier on engineered similarity features.

Blocking uses the shared, scalable pandas pipeline in shared/blocking.py --
the real dataset is ~2.2M Source-1 / ~5M Source-2+3 records, and a naive
per-row Python inverted index (this file's first draft) chokes at that
scale and produces unbounded candidate sets. See shared/blocking.py's
docstring for why: document-frequency capping + a hard per-entity candidate
cap, both required now that candidate_pairs.tsv is explicitly scored on the
final ranking (smaller candidate sets rank higher). The diversity between
approaches lives in the *matching model*, not the blocking.

The matching model here is a trained gradient-boosted classifier
(xgboost.XGBClassifier), not a hand-tuned threshold: every blocked candidate
pair gets a fixed-order feature vector (rapidfuzz string similarities, token
Jaccard overlaps, a digit-token overlap flag, exact country match, length
diffs, and TF-IDF char n-gram cosine similarities for both name and address),
and the classifier learns to separate true matches from blocking noise using
train_ground_truth.tsv as supervision. A pair is kept as a match if the
classifier's predicted probability clears --threshold.

Run:
    python approaches/02_ml_classifier_features/run.py \
        --dataset-root dataset --output-dir output/02_ml_classifier_features

Sweep thresholds against a held-out split of train/ once the real dataset
lands (see local_validate() below):
    python approaches/02_ml_classifier_features/run.py --local-validate
"""
import argparse
from collections import Counter
import math
import re
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cpdist
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier

import joblib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.blocking import (  # noqa: E402
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_TOKEN_DF,
    DEFAULT_MAX_TOKEN_DF_RATIO,
    block_candidates,
    load_and_merge_candidates,
)
from shared import name_dictionary  # noqa: E402
from shared.data_loader import ground_truth_to_dict, load_split  # noqa: E402
from shared.eval import macro_f_beta, train_val_split  # noqa: E402
from shared.submission import exclusive_assignment, write_candidate_pairs, write_matching_results  # noqa: E402
from shared.text_utils import legal_form, normalize_address, normalize_name, tokenize, translate_name  # noqa: E402

# TF-IDF IDF stats from a random sample; fitting char n-grams on all ~12M
# records needs far more RAM than a 16GB machine has, for no real gain.
TFIDF_FIT_SAMPLE = 200_000

_T0 = time.time()


USE_NAME_DICTIONARY = False  # set by --name-dictionary


def _log(msg: str) -> None:
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


FEATURE_NAMES = [
    "name_token_sort_ratio",
    "name_token_set_ratio",
    "name_ratio",
    "name_jaccard",
    "address_jaccard",
    "address_token_set_ratio",
    "digit_overlap",
    "country_match",
    "name_len_diff",
    "address_len_diff",
    "name_tfidf_cosine",
    "address_tfidf_cosine",
    "address_missing",
    "house_number_match",
    "number_jaccard",
    "name_partial_ratio",
    "address_ratio",
    # scripts/research harness (docs/RESEARCH_REMAINING_GAP.md): +0.031 F_0.5
    # together on char-retrieved validation candidates, India +0.04
    "house_num_similarity", "numbers_fuzzy_frac", "house_num_any_close",
    "shared_name_idf_frac", "shared_name_max_idf", "candidate_name_log_count", "s1_name_idf_mass",
    "unmatched_idf_s1", "unmatched_idf_candidate",
    "skeleton_name_token_set", "skeleton_name_token_sort", "skeleton_address_token_set",
    "legal_form_match", "candidate_has_legal_form",
    "raw_name_ratio", "raw_name_token_set", "raw_name_token_sort",
]


def _digit_tokens(address: str) -> list[str]:
    """Numeric tokens (PIN codes, building/house numbers) length >= 4 --
    strong signal when present, absent when the address lacks them."""
    return [tok for tok in address.split() if tok.isdigit() and len(tok) >= 4]


_NUMBER_RE = re.compile(r"\d+")


def _number_features(addr_a: str, addr_b: str) -> tuple[float, float]:
    """House-number match and all-number Jaccard, any length. digit_overlap
    above only counts 4+ digit tokens, so house numbers like 260/480/811 --
    the address part that survives this dataset's noise best -- were
    invisible: a validation pair with an identical "260 Forest Trail" scored
    0.31. 0.5 means unknown (a side has no number, e.g. an empty address)."""
    na = [n.lstrip("0") or "0" for n in _NUMBER_RE.findall(addr_a)]
    nb = [n.lstrip("0") or "0" for n in _NUMBER_RE.findall(addr_b)]
    if not na or not nb:
        return 0.5, 0.5
    sa, sb = set(na), set(nb)
    return float(na[0] == nb[0]), len(sa & sb) / len(sa | sb)


def _numbers(addr: str) -> list[str]:
    return [n.lstrip("0") or "0" for n in _NUMBER_RE.findall(addr)]


def _fuzzy_number_features(addr_a: str, addr_b: str) -> tuple[float, float, float]:
    """Noise damages house numbers ("1219" for "219"): first-number edit
    similarity, share of one side's numbers within one edit on the other, and
    whether a leading number is close to any number on the other side."""
    na, nb = _numbers(addr_a), _numbers(addr_b)
    if not na or not nb:
        return 0.5, 0.5, 0.5

    def close(x, y):
        return x == y or (len(x) >= 2 and len(y) >= 2 and Levenshtein.distance(x, y) <= 1)

    first = Levenshtein.normalized_similarity(na[0], nb[0])
    frac = sum(any(close(x, y) for y in nb) for x in na) / len(na)
    return first, frac, float(any(close(x, y) for x in na[:2] for y in nb))


_SKELETON_MAP = str.maketrans({"c": "k", "q": "k", "z": "s", "v": "w", "x": "k", "j": "g"})
_VOWELS_RE = re.compile(r"[aeiouyh]")


def _skeleton(text: str) -> str:
    """Consonant skeleton per token: transliterations of the same Indic name
    ("Laxmi"/"Lakshmi") differ mostly in vowels and a few consonant spellings."""
    out = []
    for t in text.split():
        t = t.replace("ph", "f").replace("sh", "s").translate(_SKELETON_MAP)
        t = t[0] + _VOWELS_RE.sub("", t[1:]) if t else t
        out.append(re.sub(r"(.)\1+", r"\1", t))
    return " ".join(out)


def _cached(record: dict, key: str, fn):
    # per-record derived values, computed once and reused across its pairs
    if key not in record:
        record[key] = fn()
    return record[key]


def _normalize_record(row) -> dict:
    country = row.country.strip().lower()
    norm_name = normalize_name(row.business_name)
    norm_addr = normalize_address(row.business_address, country)
    return {
        "entity_id": row.entity_id,
        "name": norm_name,
        "address": norm_addr,
        "country": country,
        "raw_name": translate_name(row.business_name),
    }


def _records_by_id(df, ids=None) -> dict[str, dict]:
    """Normalized record dicts, optionally only for `ids` -- building these for
    the full ~10M-row pool costs >10GB, so callers pass just what they use."""
    if ids is not None:
        df = df[df["entity_id"].isin(ids)]
    return {row.entity_id: _normalize_record(row) for row in df.itertuples(index=False)}


# re-exported for test_run.py / anyone importing this module's `block`
block = block_candidates


class Featurizer:
    """Fits TF-IDF (char n-gram) vectorizers over a text corpus, then turns
    (record_a, record_b) pairs into a fixed-order feature vector.

    Fit once on the available corpus (train's combined source1+source2+
    source3 text) and reuse the fitted vectorizers for inference -- never
    refit on test.
    """

    def __init__(self):
        self.name_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.address_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self._fitted = False
        self.name_df: dict[str, Counter] = {}
        self.name_n: dict[str, int] = {}
        self.name_count: dict[str, Counter] = {}

    def set_pool(self, records):
        """Name-token document frequencies and exact-name counts, per country,
        over the records being matched (training candidates when training,
        the test pool's candidates at inference). Per country and taken from
        the pool itself, so a country absent from train (France) gets its own
        statistics with no country-specific code."""
        self.name_df, self.name_n, self.name_count = {}, {}, {}
        for r in records:
            c = r["country"]
            self.name_df.setdefault(c, Counter()).update(set(r["name"].split()))
            self.name_count.setdefault(c, Counter())[r["name"]] += 1
            self.name_n[c] = self.name_n.get(c, 0) + 1
        return self

    def _idf(self, country: str, token: str) -> float:
        n = self.name_n.get(country, 0)
        return math.log((n + 1) / (self.name_df.get(country, {}).get(token, 0) + 1))

    def _name_pool_features(self, rec_a: dict, rec_b: dict) -> list[float]:
        c = rec_b["country"]
        ta, tb = set(rec_a["name"].split()), set(rec_b["name"].split())
        shared, union = ta & tb, ta | tb
        idf = {t: self._idf(c, t) for t in union}
        weight = sum(idf.values()) or 1.0

        def unmatched(x, other):  # a typo'd token still counts as matched
            return sum(idf[t] for t in x if not any(fuzz.ratio(t, o) >= 80 for o in other))

        count = self.name_count.get(c, {}).get(rec_b["name"], 0)
        return [
            sum(idf[t] for t in shared) / weight, max((idf[t] for t in shared), default=0.0),
            math.log1p(count), sum(idf[t] for t in ta),
            unmatched(ta, tb), unmatched(tb, ta),
        ]

    def fit(self, records: list[dict]):
        names = [r["name"] for r in records] or [""]
        addresses = [r["address"] for r in records] or [""]
        self.name_vectorizer.fit(names)
        self.address_vectorizer.fit(addresses)
        self.set_pool([r for r in records if not r["entity_id"].startswith("S1")])
        self._fitted = True
        return self

    @staticmethod
    def _tfidf_cosine(vectorizer, texts_a: list[str], texts_b: list[str]) -> np.ndarray:
        # rows are L2-normalized by TfidfVectorizer, so cosine = row-wise dot
        a, b = vectorizer.transform(texts_a), vectorizer.transform(texts_b)
        return np.asarray(a.multiply(b).sum(axis=1)).ravel()

    def featurize_pair(self, record_a: dict, record_b: dict) -> list[float]:
        return self.build_features([(record_a, record_b)])[0].tolist()

    def _base_features(self, record_a: dict, record_b: dict) -> list[float]:
        name_a, name_b = record_a["name"], record_b["name"]
        addr_a, addr_b = record_a["address"], record_b["address"]

        # token sets built per pair, not stored per record: storing them for
        # millions of candidate records pushed peak memory past 20GB
        name_tokens_a, name_tokens_b = set(tokenize(name_a)), set(tokenize(name_b))
        addr_tokens_a, addr_tokens_b = set(tokenize(addr_a)), set(tokenize(addr_b))

        name_union = name_tokens_a | name_tokens_b
        name_jaccard = len(name_tokens_a & name_tokens_b) / len(name_union) if name_union else 1.0

        addr_union = addr_tokens_a | addr_tokens_b
        address_jaccard = len(addr_tokens_a & addr_tokens_b) / len(addr_union) if addr_union else 1.0

        digit_overlap = 1.0 if set(_digit_tokens(addr_a)) & set(_digit_tokens(addr_b)) else 0.0
        country_match = 1.0 if record_a["country"] == record_b["country"] else 0.0

        max_name_len = max(len(name_a), len(name_b), 1)
        name_len_diff = abs(len(name_a) - len(name_b)) / max_name_len
        max_addr_len = max(len(addr_a), len(addr_b), 1)
        address_len_diff = abs(len(addr_a) - len(addr_b)) / max_addr_len

        return [name_jaccard, address_jaccard, digit_overlap, country_match, name_len_diff, address_len_diff]

    def build_features(self, pairs: list[tuple[dict, dict]]) -> np.ndarray:
        if not pairs:
            return np.zeros((0, len(FEATURE_NAMES)))
        names_a, names_b = [a["name"] for a, _ in pairs], [b["name"] for _, b in pairs]
        addrs_a, addrs_b = [a["address"] for a, _ in pairs], [b["address"] for _, b in pairs]

        def fz(scorer, xa, xb):  # element-wise pairs, multi-threaded in C++
            return cpdist(xa, xb, scorer=scorer, workers=-1, dtype=np.float64) / 100

        base = np.array([self._base_features(a, b) for a, b in pairs])
        return np.column_stack([
            fz(fuzz.token_sort_ratio, names_a, names_b),
            fz(fuzz.token_set_ratio, names_a, names_b),
            fz(fuzz.ratio, names_a, names_b),
            base[:, 0], base[:, 1],
            fz(fuzz.token_set_ratio, addrs_a, addrs_b),
            base[:, 2:],
            self._tfidf_cosine(self.name_vectorizer, names_a, names_b),
            self._tfidf_cosine(self.address_vectorizer, addrs_a, addrs_b),
            # 3.3% of S2 records have an empty address; without this flag the
            # model reads "missing" as "total mismatch" and a perfect name
            # match scores 0.54 (seen on real validation pairs)
            np.array([float(not a or not b) for a, b in zip(addrs_a, addrs_b)]),
            np.array([_number_features(a, b) for a, b in zip(addrs_a, addrs_b)]).reshape(-1, 2),
            fz(fuzz.partial_ratio, names_a, names_b),
            fz(fuzz.ratio, addrs_a, addrs_b),
            *self._research_features(pairs),
        ])

    def _research_features(self, pairs):
        nums = np.array([_fuzzy_number_features(a["address"], b["address"]) for a, b in pairs]).reshape(-1, 3)
        pool = np.array([self._name_pool_features(a, b) for a, b in pairs]).reshape(-1, 6)
        skel = [(_cached(a, "_skel", lambda a=a: (_skeleton(a["name"]), _skeleton(a["address"]))),
                 _cached(b, "_skel", lambda b=b: (_skeleton(b["name"]), _skeleton(b["address"])))) for a, b in pairs]

        def fz(scorer, xa, xb):
            return cpdist(xa, xb, scorer=scorer, workers=-1, dtype=np.float64) / 100

        sna, snb = [x[0][0] for x in skel], [x[1][0] for x in skel]
        forms = [(_cached(a, "_legal", lambda a=a: legal_form(a.get("raw_name", ""))),
                  _cached(b, "_legal", lambda b=b: legal_form(b.get("raw_name", "")))) for a, b in pairs]
        legal = np.array([(0.5 if fa is None or fb is None else float(fa == fb), float(fb is not None))
                          for fa, fb in forms]).reshape(-1, 2)
        ra = [a.get("raw_name", "").lower() for a, _ in pairs]
        rb = [b.get("raw_name", "").lower() for _, b in pairs]
        return [
            nums, pool,
            fz(fuzz.token_set_ratio, sna, snb), fz(fuzz.token_sort_ratio, sna, snb),
            fz(fuzz.token_set_ratio, [x[0][1] for x in skel], [x[1][1] for x in skel]),
            legal,
            fz(fuzz.ratio, ra, rb), fz(fuzz.token_set_ratio, ra, rb), fz(fuzz.token_sort_ratio, ra, rb),
        ]


def build_pairs_labeled(
    candidates: dict[str, list[str]],
    truth: dict[str, set[str]],
    s1_records: dict[str, dict],
    other_records: dict[str, dict],
    max_negatives_per_entity: int = 5,
    seed: int = 42,
):
    """Build labeled training pairs.

    Positives: every (s1_id, matched_id) in `truth`, regardless of whether
    blocking would have found it -- train on the true relationship, not just
    blocking's output. Negatives: sampled from that entity's blocked
    candidates that are NOT true matches, capped at `max_negatives_per_entity`
    with a fixed random seed for reproducibility.

    Returns (pairs, labels) where pairs is a list of (record_a, record_b)
    dicts and labels is a parallel list of 0/1 ints.
    """
    rng = random.Random(seed)
    pairs: list[tuple[dict, dict]] = []
    labels: list[int] = []

    for s1_id, matched_ids in truth.items():
        rec_a = s1_records.get(s1_id)
        if rec_a is None:
            continue

        for mid in matched_ids:
            rec_b = other_records.get(mid)
            if rec_b is None:
                continue
            pairs.append((rec_a, rec_b))
            labels.append(1)

        # block_candidates() already returns candidates sorted by blocking
        # relevance (highest IDF-weighted score first) -- the top-ranked
        # NON-matches are the hard negatives: records that share enough
        # signal with the true match to rank highly, but are a different
        # business. Shuffling before sampling throws that ordering away and
        # dilutes training with mostly-easy negatives instead of the sharp
        # precision boundary F_0.5 actually needs. Keep most of the budget
        # on the hardest (highest-ranked) non-matches; fill the remainder
        # with a random sample of the rest for diversity.
        cand_ids = candidates.get(s1_id, [])
        negative_pool = [cid for cid in cand_ids if cid not in matched_ids]
        n_hard = max(1, (max_negatives_per_entity * 3) // 5) if negative_pool else 0
        hard_negatives = negative_pool[:n_hard]
        rest = negative_pool[n_hard:]
        rng.shuffle(rest)
        selected = hard_negatives + rest[:max(0, max_negatives_per_entity - len(hard_negatives))]
        for cid in selected:
            rec_b = other_records.get(cid)
            if rec_b is None:
                continue
            pairs.append((rec_a, rec_b))
            labels.append(0)

    return pairs, labels


class _ConstantClassifier:
    """Fallback used when a training set is degenerate (only one label class
    present -- e.g. an unlucky tiny local-validate split, or a blocking pass
    that surfaces no negatives). Avoids a hard crash; just predicts the
    observed class's probability for everything."""

    def __init__(self, constant_label: int):
        self.constant_label = constant_label

    def predict_proba(self, X):
        n = len(X)
        p = 1.0 if self.constant_label == 1 else 0.0
        return np.column_stack([np.full(n, 1 - p), np.full(n, p)])


_MODEL_VERSION = 1


def save_model(path: str | Path, clf, featurizer: "Featurizer") -> None:
    """Persist a trained (clf, featurizer) so you can skip the (expensive)
    training pass on subsequent submissions -- train once, reuse. Includes the
    fitted TF-IDF vectorizers (the Featurizer's only learned state) and the
    feature-order contract, version-tagged so a stale save isn't silently
    misread as a different feature layout.
    """
    joblib.dump(
        {"version": _MODEL_VERSION, "feature_names": FEATURE_NAMES,
         "clf": clf, "featurizer": featurizer},
        path,
    )


def load_model(path: str | Path):
    """Inverse of save_model() -> (clf, featurizer)."""
    data = joblib.load(path)
    if data.get("version") != _MODEL_VERSION:
        raise ValueError(
            f"{path}: model version {data.get('version')} != current {_MODEL_VERSION} "
            "(retrain, the feature layout may have changed)."
        )
    if data.get("feature_names") != FEATURE_NAMES:
        raise ValueError(
            f"{path}: saved feature order {data.get('feature_names')} != current "
            "{FEATURE_NAMES} (the classifier's columns would be misaligned)."
        )
    return data["clf"], data["featurizer"]


def train_classifier(
    dataset_root: str,
    max_negatives_per_entity: int = 5,
    seed: int = 42,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_token_df: int = DEFAULT_MAX_TOKEN_DF,
    max_token_df_ratio: float = DEFAULT_MAX_TOKEN_DF_RATIO,
    use_phonetic: bool = True,
    extra_candidates: list[str] | None = None,
    max_train_entities: int = 200_000,
):
    """Build training pairs from train_ground_truth.tsv, engineer features,
    fit an XGBClassifier. Returns (clf, featurizer)."""
    data = load_split(dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]
    if USE_NAME_DICTIONARY:
        _log(f"name dictionary: {name_dictionary.install([s1, s2, s3], gt)} native-script tokens")
    return _train_classifier_on(
        s1, s2, s3, gt, max_negatives_per_entity, seed, max_candidates, max_token_df,
        max_token_df_ratio, use_phonetic, extra_candidates, max_train_entities=max_train_entities,
    )


def _train_classifier_on(
    s1, s2, s3, gt, max_negatives_per_entity: int, seed: int,
    max_candidates: int = DEFAULT_MAX_CANDIDATES, max_token_df: int = DEFAULT_MAX_TOKEN_DF,
    max_token_df_ratio: float = DEFAULT_MAX_TOKEN_DF_RATIO, use_phonetic: bool = True,
    extra_candidates: list[str] | None = None,
    max_train_entities: int = 200_000,
    candidates: dict[str, list[str]] | None = None,
):
    # ponytail: fixed entity sample keeps training to minutes on a 16GB box;
    # raise max_train_entities if a bigger machine wants more training data.
    if len(gt) > max_train_entities:
        gt = gt.sample(n=max_train_entities, random_state=seed)
        s1 = s1[s1["entity_id"].isin(set(gt["source1_entity_id"]))]
    truth = ground_truth_to_dict(gt)

    if candidates is None:
        candidates = block(
            s1, s2, s3, max_candidates=max_candidates,
            max_token_df=max_token_df, max_token_df_ratio=max_token_df_ratio,
            use_phonetic=use_phonetic,
        )
        candidates = load_and_merge_candidates(candidates, extra_candidates, max_candidates)
    candidates = {k: v for k, v in candidates.items() if k in truth}

    needed = {cid for ids in candidates.values() for cid in ids} | {m for ids in truth.values() for m in ids}
    s1_records = _records_by_id(s1)
    other_records = {**_records_by_id(s2, needed), **_records_by_id(s3, needed)}

    featurizer = Featurizer()
    all_records = list(s1_records.values()) + list(other_records.values())
    if len(all_records) > TFIDF_FIT_SAMPLE:
        all_records = random.Random(seed).sample(all_records, TFIDF_FIT_SAMPLE)
    featurizer.fit(all_records)
    featurizer.set_pool(other_records.values())

    pairs, labels = build_pairs_labeled(
        candidates, truth, s1_records, other_records,
        max_negatives_per_entity=max_negatives_per_entity, seed=seed,
    )

    _log(f"training on {len(pairs)} pairs")
    X = featurizer.build_features(pairs)
    y = np.array(labels)

    if len(set(labels)) < 2:
        # degenerate edge case (e.g. an unlucky tiny split, or blocking
        # surfaced no negatives for any entity) -- xgboost requires both
        # classes present, so fall back rather than crash.
        constant_label = labels[0] if labels else 0
        return _ConstantClassifier(constant_label), featurizer

    clf = XGBClassifier(
        # 1000 trees at depth 8 measured +0.006 F_0.5 over 200 at depth 4 on
        # char-retrieved validation candidates (0.8853 vs 0.8796)
        n_estimators=1000, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=seed,
        device="cuda" if shutil.which("nvidia-smi") else "cpu",
    )
    clf.fit(X, y)

    return clf, featurizer


def predict_probs(clf, featurizer: Featurizer, candidates, s1, s2, s3, batch_size: int = 500_000):
    """Score every blocked candidate pair once.

    Return dict[s1_entity_id, list[(candidate_id, probability)]].
    """
    needed = {cid for ids in candidates.values() for cid in ids}
    s1_records = _records_by_id(s1, set(candidates))
    other_records = {**_records_by_id(s2, needed), **_records_by_id(s3, needed)}
    featurizer.set_pool(other_records.values())

    scored: dict[str, list[tuple[str, float]]] = {}
    keys, pairs = [], []

    def flush():
        probs = clf.predict_proba(featurizer.build_features(pairs))[:, 1]
        for (s1_id, cid), p in zip(keys, probs):
            scored.setdefault(s1_id, []).append((cid, float(p)))
        keys.clear()
        pairs.clear()

    for s1_id, cand_ids in candidates.items():
        rec_a = s1_records.get(s1_id)
        if rec_a is None:
            continue
        for cid in cand_ids:
            rec_b = other_records.get(cid)
            if rec_b is not None:
                keys.append((s1_id, cid))
                pairs.append((rec_a, rec_b))
        if len(pairs) >= batch_size:
            flush()
    if pairs:
        flush()
    return scored


def apply_threshold(scored: dict[str, list[tuple[str, float]]], threshold: float) -> dict[str, list[str]]:
    matches: dict[str, list[str]] = {}
    for s1_id, pair_scores in scored.items():
        kept = [cid for cid, p in pair_scores if p >= threshold]
        if kept:
            matches[s1_id] = kept
    return matches


def predict_matches(clf, featurizer: Featurizer, candidates, s1, s2, s3, threshold: float):
    """Keep blocked candidates with predicted probability >= threshold.

    Return dict[s1_entity_id, list[matched_entity_id]].
    """
    return apply_threshold(predict_probs(clf, featurizer, candidates, s1, s2, s3), threshold)


def local_validate(
    dataset_root: str,
    thresholds: list[float],
    val_fraction: float = 0.2,
    seed: int = 42,
    max_negatives_per_entity: int = 5,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_token_df: int = DEFAULT_MAX_TOKEN_DF,
    max_token_df_ratio: float = DEFAULT_MAX_TOKEN_DF_RATIO,
    use_phonetic: bool = True,
    extra_candidates: list[str] | None = None,
    max_train_entities: int = 200_000,
):
    """Split train_ground_truth.tsv's source1 ids into train/val, train the
    classifier ONLY on the train portion, block+predict on the val portion's
    source1 entities, and for each threshold in the sweep print the macro
    F_0.5 plus the blocking recall ceiling.
    """
    data = load_split(dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]

    train_ids, val_ids = train_val_split(gt, val_fraction=val_fraction, seed=seed)
    train_ids, val_ids = set(train_ids), set(val_ids)
    if USE_NAME_DICTIONARY:  # learned from the train portion only
        n = name_dictionary.install([s1, s2, s3], gt[gt["source1_entity_id"].isin(train_ids)])
        _log(f"name dictionary: {n} native-script tokens")

    gt_train = gt[gt["source1_entity_id"].isin(train_ids)]
    if len(gt_train) > max_train_entities:
        gt_train = gt_train.sample(n=max_train_entities, random_state=seed)
    train_ids = set(gt_train["source1_entity_id"])
    s1_train = s1[s1["entity_id"].isin(train_ids)]
    s1_val = s1[s1["entity_id"].isin(val_ids)]

    truth_all = ground_truth_to_dict(gt)
    truth_val = {k: v for k, v in truth_all.items() if k in val_ids}

    # one blocking pass over train-sample + val S1: normalizing/exploding the
    # ~10M-row pool is the expensive part, so don't do it twice
    _log(f"blocking {len(s1_train)} train + {len(s1_val)} val entities")
    all_candidates = block(
        pd.concat([s1_train, s1_val], ignore_index=True), s2, s3, max_candidates=max_candidates,
        max_token_df=max_token_df, max_token_df_ratio=max_token_df_ratio,
        use_phonetic=use_phonetic,
    )
    all_candidates = load_and_merge_candidates(all_candidates, extra_candidates, max_candidates)
    candidates = {k: all_candidates[k] for k in s1_val["entity_id"]}

    _log("training")
    clf, featurizer = _train_classifier_on(
        s1_train, s2, s3, gt_train, max_negatives_per_entity, seed,
        max_candidates, max_token_df, max_token_df_ratio, use_phonetic, extra_candidates,
        max_train_entities=max_train_entities, candidates=all_candidates,
    )
    del all_candidates

    # recall ceiling: how many val entities have all-or-no true matches
    # reachable within their blocked candidates
    candidate_sizes = [len(v) for v in candidates.values()]
    avg_candidates = sum(candidate_sizes) / len(candidate_sizes) if candidate_sizes else 0.0
    reachable = sum(
        1 for s1_id, matched in truth_val.items()
        if not matched or matched & set(candidates.get(s1_id, []))
    )
    print(f"Blocking recall ceiling: {reachable}/{len(truth_val)} entities have all/no matches reachable")
    print(f"Avg candidates per Source-1 entity: {avg_candidates:.1f} (cap={max_candidates})")

    _log("scoring val candidates")
    scored = predict_probs(clf, featurizer, candidates, s1_val, s2, s3)
    exclusive = exclusive_assignment(scored)
    for threshold in thresholds:
        score = macro_f_beta({sid: set(v) for sid, v in apply_threshold(scored, threshold).items()}, truth_val)
        score_x = macro_f_beta({sid: set(v) for sid, v in apply_threshold(exclusive, threshold).items()}, truth_val)
        print(f"threshold={threshold:.2f}  macro F_0.5={score:.4f}  exclusive={score_x:.4f}")


def main():
    global block
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/02_ml_classifier_features")
    ap.add_argument(
        "--threshold", type=float, nargs="+", default=[0.85],
        help="first value -> matching_results.tsv; extra values also written as "
        "matching_results_<t>.tsv from the same scoring pass (0.85 best on local val)",
    )
    ap.add_argument("--max-negatives-per-entity", type=int, default=5,
        help="cap on sampled negative candidates per source1 entity during training")
    ap.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES)
    ap.add_argument("--max-token-df", type=int, default=DEFAULT_MAX_TOKEN_DF)
    ap.add_argument(
        "--max-token-df-ratio", type=float, default=DEFAULT_MAX_TOKEN_DF_RATIO,
        help="effective token-drop cutoff is max(--max-token-df, this fraction * other-pool size)",
    )
    ap.add_argument(
        "--no-phonetic", action="store_true",
        help="disable the Soundex blocking pass (recall net for transliterated names)",
    )
    ap.add_argument(
        "--save-model", default=None,
        help="path to joblib-dump the trained (clf, featurizer) so later runs skip training",
    )
    ap.add_argument(
        "--load-model", default=None,
        help="skip training and load a previously --save-model'd joblib file",
    )
    ap.add_argument(
        "--extra-candidates", nargs="*", default=None,
        help="union one or more external candidate_pairs.tsv files (e.g. from "
        "approach 03's embedding retrieval) into this approach's blocked candidates",
    )
    ap.add_argument(
        "--max-train-entities", type=int, default=200_000,
        help="S1 entities sampled for training (raise on a big-RAM box, e.g. Kaggle)",
    )
    ap.add_argument(
        "--no-exclusive", action="store_true",
        help="don't restrict each S2/S3 record to its single best-scoring S1 entity",
    )
    ap.add_argument(
        "--local-validate", action="store_true",
        help="sweep thresholds on a held-out split of train/ instead of writing a submission",
    )
    ap.add_argument("--dump-scores", default=None, help="pickle the raw per-pair test scores here")
    ap.add_argument("--shard", default=None, help="i/n: only Source-1 entities with crc32(id) %% n == i")
    ap.add_argument(
        "--retrieval", choices=["token", "char"], default="token",
        help="candidate retrieval: word-token blocking, or char-trigram TF-IDF "
        "(shared/char_blocking.py, robust to the typo noise that token blocking misses)",
    )
    ap.add_argument("--candidates-file", nargs="+", default=None,
                    help="score these candidate_pairs.tsv files instead of running retrieval")
    ap.add_argument("--name-dictionary", action="store_true",
                    help="translate native-script names with a dictionary learned from the training ground truth "
                    "(shared/name_dictionary.py)")
    args = ap.parse_args()
    global USE_NAME_DICTIONARY
    USE_NAME_DICTIONARY = args.name_dictionary
    if args.retrieval == "char":
        from shared.char_blocking import char_block_candidates
        block = char_block_candidates

    use_phonetic = not args.no_phonetic

    if args.local_validate:
        local_validate(
            args.dataset_root,
            thresholds=[0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95, 0.97, 0.99],
            max_negatives_per_entity=args.max_negatives_per_entity,
            max_candidates=args.max_candidates, max_token_df=args.max_token_df,
            max_token_df_ratio=args.max_token_df_ratio, use_phonetic=use_phonetic,
            extra_candidates=args.extra_candidates,
            max_train_entities=args.max_train_entities,
        )
        return

    if args.load_model:
        clf, featurizer = load_model(args.load_model)
    else:
        clf, featurizer = train_classifier(
            args.dataset_root, max_negatives_per_entity=args.max_negatives_per_entity,
            max_candidates=args.max_candidates, max_token_df=args.max_token_df,
            max_token_df_ratio=args.max_token_df_ratio, use_phonetic=use_phonetic,
            extra_candidates=args.extra_candidates,
            max_train_entities=args.max_train_entities,
        )
        if args.save_model:
            save_model(args.save_model, clf, featurizer)

    data = load_split(args.dataset_root, args.split)
    s1, s2, s3 = data["source1"], data["source2"], data["source3"]
    if args.shard:
        # score only this shard's Source-1 entities; merge shards with
        # scripts/merge_shards.py, which applies exclusive assignment globally
        import zlib
        i, n = map(int, args.shard.split("/"))
        s1 = s1[s1["entity_id"].map(lambda e: zlib.crc32(e.encode()) % n == i)]
        print(f"shard {i}/{n}: {len(s1)} Source-1 entities", flush=True)
    all_s1_ids = list(s1["entity_id"])

    if args.candidates_file:
        # score given pairs only (e.g. scripts/key_candidates.py's supplementary pass)
        from shared.submission import read_id_map
        keep = set(all_s1_ids)
        candidates = {}
        for path in args.candidates_file:
            for sid, ids in read_id_map(path).items():
                if sid in keep and ids:
                    candidates.setdefault(sid, []).extend(i for i in ids if i not in candidates.get(sid, []))
        print(f"candidates file(s): {len(candidates)} entities, {sum(map(len, candidates.values()))} pairs", flush=True)
    else:
        candidates = block(
            s1, s2, s3, max_candidates=args.max_candidates,
            max_token_df=args.max_token_df, max_token_df_ratio=args.max_token_df_ratio,
            use_phonetic=use_phonetic,
        )
        candidates = load_and_merge_candidates(candidates, args.extra_candidates, args.max_candidates)
    scored = predict_probs(clf, featurizer, candidates, s1, s2, s3)
    if args.dump_scores:
        # raw per-pair scores, for averaging with approach 4 later
        import pickle
        try:
            with open(args.dump_scores, "wb") as f:
                pickle.dump(scored, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:  # never lose the submission over the optional dump
            print(f"WARNING: could not dump scores ({e})")
    if not args.no_exclusive:
        scored = exclusive_assignment(scored)

    out_dir = Path(args.output_dir)
    write_candidate_pairs(out_dir / "candidate_pairs.tsv", candidates, all_s1_ids)
    for i, threshold in enumerate(args.threshold):
        matches = apply_threshold(scored, threshold)
        name = "matching_results.tsv" if i == 0 else f"matching_results_{threshold}.tsv"
        write_matching_results(out_dir / name, matches, all_s1_ids)
        n_matched = sum(1 for v in matches.values() if v)
        print(f"threshold={threshold}: {n_matched}/{len(all_s1_ids)} Source-1 entities got >=1 match -> {out_dir / name}")
    print(f"Wrote {out_dir / 'candidate_pairs.tsv'}")


if __name__ == "__main__":
    main()
