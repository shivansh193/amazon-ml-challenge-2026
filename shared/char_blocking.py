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

import numpy as np
import pandas as pd

from shared.blocking import DEFAULT_MAX_CANDIDATES, normalize_records

DEFAULT_MAX_DF = 0.01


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


def char_block_candidates(
    s1: pd.DataFrame,
    s2: pd.DataFrame,
    s3: pd.DataFrame,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_df: float = DEFAULT_MAX_DF,
    fields: str = "name+address",
    **_token_blocking_kwargs,
) -> dict[str, list[str]]:
    """Return dict[s1_entity_id, list[candidate_entity_id]] like block_candidates.

    Token-blocking keyword arguments (max_token_df, use_phonetic, ...) are
    accepted and ignored, so approaches can swap this in for block() as is.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    s1_rec = normalize_records(s1)
    pool = pd.concat([normalize_records(s2), normalize_records(s3)], ignore_index=True)
    candidates: dict[str, list[str]] = {eid: [] for eid in s1_rec["entity_id"]}

    for country in s1_rec["country"].dropna().unique():
        q = s1_rec[s1_rec["country"] == country]
        p = pool[pool["country"] == country]
        if q.empty or p.empty:
            continue
        # max_df gets an absolute floor so small pools (tests, slices) keep
        # their trigrams; min_df stays 1 because a trigram seen in only one
        # record (a typo variant, a single-record entity) is its most
        # distinctive feature
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=1,
                              max_df=max(int(max_df * len(p)), 50), sublinear_tf=True,
                              dtype=np.float32)
        P = vec.fit_transform(record_text(p, fields))
        Q = vec.transform(record_text(q, fields))
        p_ids = p["entity_id"].to_numpy()
        for s1_id, cols in zip(q["entity_id"], topn(Q, P.T.tocsr(), max_candidates)):
            candidates[s1_id] = list(p_ids[cols])
        del P, Q
    return candidates
