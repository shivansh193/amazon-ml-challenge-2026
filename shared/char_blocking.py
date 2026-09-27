"""Character-trigram TF-IDF candidate retrieval: a drop-in alternative to
shared.blocking.block_candidates (same inputs, same output shape).

Why: R0 (scripts/decoding_lab.py) put ~97% of our lost F_0.5 on recall, and
real train pairs show the noise is character-level -- "Cfusotm Express" for
"Custom Express", "5OFTAWRE" for "SOFTWARE", "004789" for "4789". One typo
removes a whole word from word-token blocking; what's left in common (city,
state, "private limited") is too common to survive its frequency cutoff. A
typo only removes 2-3 of a word's ~10 trigrams, so the pair stays close in
trigram space.

Per country, S2+S3 records are vectorized on char_wb 3-grams (sublinear TF,
trigrams in more than `max_df` of the pool dropped as stopword-like and to
bound the sparse product), and each S1 entity keeps its top `max_candidates`
records by cosine, best first -- the order hard-negative mining relies on.
"""
import os
import re

import numpy as np
import pandas as pd

from shared.blocking import DEFAULT_MAX_CANDIDATES, normalize_records

# 0.03 measured far better than 0.01 on a 50k validation sample (top-20
# pair recall 0.930 vs 0.858, oracle F_0.5 0.973 vs 0.937): 0.01 kept only
# ~6-11 trigrams per record, dropping useful ones along with stopwords
DEFAULT_MAX_DF = 0.03


def _topn_scipy(Q, PT, k, chunk=500):
    out = []
    for st in range(0, Q.shape[0], chunk):
        C = (Q[st:st + chunk] @ PT).tocsr()
        for i in range(C.shape[0]):
            s, e = C.indptr[i], C.indptr[i + 1]
            d, ix = C.data[s:e], C.indices[s:e]
            if e - s > k:
                sel = np.argpartition(-d, k)[:k]
                d, ix = d[sel], ix[sel]
            out.append(ix[np.argsort(-d)])
    return out


def topn(Q, PT, k):
    """Per query row: pool column indices of its top-k cosine scores, best first."""
    try:
        from sparse_dot_topn import sp_matmul_topn
    except ImportError:
        return _topn_scipy(Q, PT, k)
    C = sp_matmul_topn(Q, PT, top_n=k, sort=True, n_threads=os.cpu_count() or 1).tocsr()
    return [C.indices[C.indptr[i]:C.indptr[i + 1]] for i in range(C.shape[0])]


def record_text(records: pd.DataFrame, fields: str = "name+address") -> pd.Series:
    name = records["name"].fillna("")
    if fields == "name":
        return name
    return name + " " + records["address"].fillna("")


_SKELETON_MAP = str.maketrans({"c": "k", "q": "k", "z": "s", "v": "w", "x": "k", "j": "g"})
_VOWELS_RE = re.compile(r"[aeiouyh]")


def skeleton(text: str) -> str:
    """Consonant skeleton per token. A transliterated Indic name ("klasik
    kansaltents" from "क्लासिक कंसल्टेंट्स") and its English form ("classic
    consultants") share few trigrams but the same skeleton ("klsk knsltnts")."""
    out = []
    for t in text.split():
        t = t.replace("ph", "f").replace("sh", "s").translate(_SKELETON_MAP)
        t = t[0] + _VOWELS_RE.sub("", t[1:]) if t else t
        out.append(re.sub(r"(.)\1+", r"\1", t))
    return " ".join(out)


_INDIC_SCRIPT_RE = r"[ऀ-ൿ]"


def _reverse_additions(P, Q, p_ids, k, cap):
    """Each pool record's own top-k queries (S1 entities), grouped per query and
    capped at `cap` by score. S1 is deduplicated, so from a record's side its
    true entity competes with few look-alikes -- while from the entity's side
    every look-alike business brings its own ~4 near-identical records."""
    from sparse_dot_topn import sp_matmul_topn

    C = sp_matmul_topn(P, Q.T.tocsr(), top_n=k, sort=True, n_threads=os.cpu_count() or 1).tocoo()
    by_query: dict[int, list[tuple[float, str]]] = {}
    for row, col, val in zip(C.row, C.col, C.data):
        by_query.setdefault(col, []).append((val, p_ids[row]))
    return {j: [pid for _, pid in sorted(v, reverse=True)[:cap]] for j, v in by_query.items()}


def _prune_rows(M, keep: int):
    """Keep each row's `keep` highest-weight entries (its rarest n-grams).
    Retrieval cost is dominated by common n-grams with very long postings,
    which barely move the ranking; dropping them from the QUERY side only
    makes a higher max_df affordable at test scale."""
    if keep <= 0:
        return M
    M = M.tocsr(copy=True)
    for i in range(M.shape[0]):
        s, e = M.indptr[i], M.indptr[i + 1]
        if e - s > keep:
            row = M.data[s:e]
            row[np.argsort(row)[: e - s - keep]] = 0
    M.eliminate_zeros()
    return M


def _char_topk(q_texts, p_texts, p_ids, k, max_df, ngram_range=(3, 3), reverse_k=0, reverse_cap=10, query_keep=0):
    """Fit char n-gram TF-IDF on the pool, return each query's top-k pool ids
    (plus reverse additions when reverse_k > 0)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    # max_df gets an absolute floor so small pools (tests, slices, the
    # targeted sub-pools below) keep their trigrams; min_df stays 1 because a
    # trigram seen in only one record (a typo variant, a single-record
    # entity) is its most distinctive feature
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, min_df=1,
                          max_df=max(int(max_df * len(p_texts)), 50), sublinear_tf=True,
                          dtype=np.float32)
    try:
        P = vec.fit_transform(p_texts)
    except ValueError:  # empty pool, or every text empty: nothing to retrieve
        return [[] for _ in range(len(q_texts))]
    Q = vec.transform(q_texts)
    found = [list(p_ids[cols]) for cols in topn(_prune_rows(Q, query_keep), P.T.tocsr(), k)]
    if reverse_k > 0:
        for j, extra in _reverse_additions(_prune_rows(P, query_keep), Q, p_ids, reverse_k, reverse_cap).items():
            found[j] = list(dict.fromkeys(found[j] + extra))
    return found


def char_block_candidates(
    s1: pd.DataFrame,
    s2: pd.DataFrame,
    s3: pd.DataFrame,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_df: float = DEFAULT_MAX_DF,
    fields: str = "name+address",
    extra_k: int = 3,
    ngram_range: tuple[int, int] = (3, 3),
    reverse_k: int = 0,
    query_keep: int = 0,
    skeleton_pass: bool = False,
    **_token_blocking_kwargs,
) -> dict[str, list[str]]:
    """Return dict[s1_entity_id, list[candidate_entity_id]] like block_candidates.

    Token-blocking keyword arguments (max_token_df, use_phonetic, ...) are
    accepted and ignored, so approaches can swap this in for block() as is.

    `extra_k` > 0 appends two targeted passes, found by reading validation
    pairs the main pass missed: a name-only pass against records with an empty
    address (3.3% of S2; their text is name-only, so name+address cosine
    against a full S1 record is diluted), and an address-only pass against
    records whose name is in an Indic script (the name carries no Latin
    signal, e.g. "बॉम्बे इन्वेस्टमेंट प्रा. लि." at "E-287, New Delhi").
    """
    s1_rec = normalize_records(s1)
    pool = pd.concat([normalize_records(s2), normalize_records(s3)], ignore_index=True)
    raw_names = pd.concat([s2["business_name"], s3["business_name"]], ignore_index=True)
    pool["_no_address"] = pool["address"].fillna("").str.strip() == ""
    pool["_indic_name"] = raw_names.fillna("").str.contains(_INDIC_SCRIPT_RE, regex=True).to_numpy()
    candidates: dict[str, list[str]] = {eid: [] for eid in s1_rec["entity_id"]}

    for country in s1_rec["country"].dropna().unique():
        q = s1_rec[s1_rec["country"] == country]
        p = pool[pool["country"] == country]
        if q.empty or p.empty:
            continue
        found = _char_topk(record_text(q, fields), record_text(p, fields),
                           p["entity_id"].to_numpy(), max_candidates, max_df, ngram_range, reverse_k,
                           query_keep=query_keep)
        if extra_k > 0:
            indic = p[p["_indic_name"]]
            passes = [
                (p[p["_no_address"]], record_text(q, "name"), lambda d: record_text(d, "name")),
                (indic, q["address"].fillna(""), lambda d: d["address"].fillna("")),
                # skeleton of the (transliterated) name + address: native-script
                # names with cut-down addresses were the largest group of
                # never-retrieved validation records
                (indic, record_text(q, "name").map(skeleton) + " " + q["address"].fillna(""),
                 lambda d: record_text(d, "name").map(skeleton) + " " + d["address"].fillna("")),
            ][: 3 if skeleton_pass else 2]
            for sub, q_text, p_text in passes:
                if sub.empty:
                    continue
                extra = _char_topk(q_text, p_text(sub), sub["entity_id"].to_numpy(), extra_k, max_df, ngram_range)
                found = [list(dict.fromkeys(a + b)) for a, b in zip(found, extra)]
        for s1_id, ids in zip(q["entity_id"], found):
            candidates[s1_id] = ids
    return candidates
