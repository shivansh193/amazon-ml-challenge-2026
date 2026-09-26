"""Vectorized, document-frequency-capped candidate blocking, shared by any
approach that wants a recall-favoring candidate set without choking at real
scale.

SCALE NOTE: the real dataset is ~2.2M Source-1 / ~5M Source-2+3 records in
train alone. A naive Python inverted index that unions every entity sharing
any name token blows up on common tokens -- a token shared by tens of
thousands of businesses would explode both the candidate set and the
runtime. Amazon's guidance is explicit about this: blocking has to scale,
and candidate_pairs.tsv is scored on the final ranking (a smaller candidate
set per Source-1 entity ranks higher, independent of leaderboard score). So
this is a vectorized pandas pipeline, not a per-row Python loop:

  1. Normalize name/address for the whole DataFrame at once
     (shared.text_utils's *_series functions), not row by row.
  2. Explode names into (entity_id, token, country) rows.
  3. Compute each token's document frequency on the "other" side and DROP
     tokens above max_token_df entirely before joining -- an overly-common
     token is not discriminative and would otherwise turn a single pandas
     merge into a combinatorial explosion.
  4. Join Source-1 tokens to "other" tokens on (token, country), score each
     (s1, other) pair by summed inverse-document-frequency of shared
     tokens, and keep only the top max_candidates per Source-1 entity.
  5. Union in a second, separately-capped pass over numeric address tokens
     (PIN codes / building numbers) for DBA/trade-name recall.
  6. Union in a third, separately-capped pass over Soundex keys of name
     tokens (shared.text_utils.soundex) for transliteration/typo variants
     that share no exact token with the true match -- the dominant measured
     cause of the token-only recall ceiling.

Every approach doing its own matching model on top of this still gets to be
a genuinely different approach -- the diversity is meant to live in the
matching model (rule-based threshold vs. trained classifier vs. embeddings
vs. cross-encoder), not in re-deriving the same blocking primitive four ways.
"""
import gc

import pandas as pd
import numpy as np

from shared.submission import read_id_map
from shared.text_utils import (
    STOPWORD_TOKENS,
    deleetify_variants,
    normalize_address_series,
    normalize_name_series,
    soundex,
)

DEFAULT_MAX_CANDIDATES = 20
DEFAULT_MAX_TOKEN_DF = 200
# The absolute cap above was calibrated on 400K-3M-record benchmark slices.
# At the real corpus size (~10.3M "other" records), plenty of genuinely
# discriminative tokens (a specific surname, a specific trade word) exceed a
# fixed count of 200 purely from sheer volume, even at well under 0.1% of
# the corpus -- measured on real data, this dropped tokens like "robinson"
# and "brothers" entirely, leaving some entities with ZERO candidates and
# capping blocking recall at ~29%. The effective cutoff is
# max(max_token_df, max_token_df_ratio * other_pool_size), so the absolute
# floor still applies to small pools (tests, quick samples) while large
# pools get a cutoff that actually scales with corpus size.
#
# 0.002 (~20.6K cutoff at 10.3M) made the token join ~8B rows on the val split
# alone -- 0.0005 (~5K) is ~5x less join work; override with
# --max-token-df-ratio if you have the time/RAM for more recall.
DEFAULT_MAX_TOKEN_DF_RATIO = 0.0005
# Max (s1, other) pair rows expanded at once inside _capped_join (~1-2GB peak).
DEFAULT_MAX_JOIN_ROWS = 20_000_000
MIN_TOKEN_LEN = 3
MIN_DIGIT_TOKEN_LEN = 4
# Plot/door/survey/building numbers are very often 1-3 digits ("Plot No. 32",
# "H.No 32") and today fall into neither the word pool (MIN_TOKEN_LEN=3 plus
# an explicit digit exclusion) nor the digit pool (MIN_DIGIT_TOKEN_LEN=4) --
# silently dropped (docs/DATA_PATTERNS_REPORT.md #9, ~31% of pairs affected).
# Joined into the joint name+address word pool below (not a bare digit pass)
# because a short number alone is too common to be discriminative on its own
# -- exactly like "robinson" alone -- so it needs the same word co-occurrence
# tiebreak _explode_address_word_tokens already gives common name words.
MIN_SHORT_DIGIT_TOKEN_LEN = 2


def normalize_records(df: pd.DataFrame) -> pd.DataFrame:
    """entity_id, business_name, business_address, country -> entity_id, name, address, country (all normalized, vectorized)."""
    out = df[["entity_id"]].copy()
    out["country"] = df["country"].str.strip().str.lower()
    out["name"] = normalize_name_series(df["business_name"])
    out["address"] = normalize_address_series(df["business_address"], out["country"])
    return out


def records_lookup(records: pd.DataFrame) -> dict[str, dict]:
    """normalize_records() output -> dict[entity_id, {name, address, country}]."""
    return {
        eid: {"name": name, "address": address, "country": country}
        for eid, name, address, country in zip(
            records["entity_id"], records["name"], records["address"], records["country"]
        )
    }


def _add_deleetified_variants(tmp: pd.DataFrame) -> pd.DataFrame:
    """Add extra token rows for de-leetified variants (docs/DATA_PATTERNS_
    REPORT.md #5, e.g. "c1ear" -> "clear") alongside the originals -- computed
    over unique tokens only, same performance discipline as soundex() below.
    """
    uniq = tmp["token"].unique()
    variant_map = {tok: variants for tok in uniq if (variants := deleetify_variants(tok))}
    if not variant_map:
        return tmp
    hits = tmp[tmp["token"].isin(variant_map)].copy()
    hits["token"] = hits["token"].map(variant_map)
    extra = hits.explode("token")
    return pd.concat([tmp, extra], ignore_index=True)


def _explode_name_tokens(records: pd.DataFrame) -> pd.DataFrame:
    tmp = records[["entity_id", "country"]].copy()
    tmp["token"] = records["name"].str.split()
    tmp = tmp.explode("token").dropna(subset=["token"])
    tmp = tmp[tmp["token"].str.len() >= MIN_TOKEN_LEN]
    tmp = tmp[~tmp["token"].isin(STOPWORD_TOKENS)]
    return _add_deleetified_variants(tmp)


def _explode_address_word_tokens(records: pd.DataFrame) -> pd.DataFrame:
    """Same idea as _explode_name_tokens but over address words (street/area
    names etc, not the digit tokens handled separately below).

    Combining these into the same pool as name tokens for scoring matters a
    lot in practice: a name made of two individually-common words (e.g.
    "Robinson Group" -- "robinson" alone is shared by ~6.6K records, well
    under the document-frequency cutoff but still far above max_candidates)
    has nothing to break the tie among thousands of same-name-token
    candidates on name alone. Address overlap ("hartford", "square") gives
    the joint IDF-weighted score enough signal to correctly rank the true
    match above same-surname noise instead of losing a coin flip on merge
    order. Measured on the real data: this is what actually recovers the
    "Robinson Group" case that surviving the document-frequency cutoff alone
    did not fix.
    """
    tmp = records[["entity_id", "country"]].copy()
    tmp["token"] = records["address"].str.split()
    tmp = tmp.explode("token").dropna(subset=["token"])
    is_digit = tmp["token"].str.isdigit()
    tok_len = tmp["token"].str.len()
    # Long digit tokens (PIN/building numbers, >= MIN_DIGIT_TOKEN_LEN) stay
    # excluded here -- handled by _explode_digit_tokens' own separately-capped
    # pass. Short (1-3 digit) tokens are kept here rather than dropped
    # entirely, see MIN_SHORT_DIGIT_TOKEN_LEN's comment above.
    keep_word = (~is_digit) & (tok_len >= MIN_TOKEN_LEN)
    keep_short_digit = is_digit & tok_len.between(MIN_SHORT_DIGIT_TOKEN_LEN, MIN_DIGIT_TOKEN_LEN - 1)
    tmp = tmp[keep_word | keep_short_digit]
    tmp = tmp[~tmp["token"].isin(STOPWORD_TOKENS)]
    return tmp


def _explode_digit_tokens(records: pd.DataFrame) -> pd.DataFrame:
    tmp = records[["entity_id", "country"]].copy()
    tmp["token"] = records["address"].str.split()
    tmp = tmp.explode("token").dropna(subset=["token"])
    tmp = tmp[tmp["token"].str.isdigit() & (tmp["token"].str.len() >= MIN_DIGIT_TOKEN_LEN)]
    return tmp


def _explode_phonetic_tokens(records: pd.DataFrame) -> pd.DataFrame:
    """Soundex keys of name tokens, for transliteration/typo variants that
    share NO exact token with the true match ("krishna"/"krisna") -- the
    measured dominant cause of the token-only recall ceiling.

    The soundex mapping is computed over UNIQUE tokens and then mapped back,
    because a per-row Python callable over the full exploded frame (tens of
    millions of rows) is exactly the slowness the *_series normalization
    exists to avoid; the vocabulary is orders of magnitude smaller.
    """
    tmp = records[["entity_id", "country"]].copy()
    tmp["token"] = records["name"].str.split()
    tmp = tmp.explode("token").dropna(subset=["token"])
    tmp = tmp[tmp["token"].str.len() >= MIN_TOKEN_LEN]
    tmp = tmp[~tmp["token"].isin(STOPWORD_TOKENS)]
    tmp = tmp[~tmp["token"].str.isdigit()]
    tmp = _add_deleetified_variants(tmp)
    mapping = {tok: soundex(tok) for tok in tmp["token"].unique()}
    tmp["token"] = tmp["token"].map(mapping)
    tmp = tmp[tmp["token"] != ""]
    return tmp


def _capped_join(
    s1_tokens: pd.DataFrame,
    other_tokens: pd.DataFrame,
    max_token_df: int,
    max_candidates: int,
    max_token_df_ratio: float = DEFAULT_MAX_TOKEN_DF_RATIO,
    max_join_rows: int = DEFAULT_MAX_JOIN_ROWS,
) -> pd.DataFrame:
    """Join on (token, country), dropping tokens too common to be useful and
    capping the kept candidates per Source-1 entity by summed IDF.

    The document-frequency cutoff is max(max_token_df, max_token_df_ratio *
    other_pool_size) -- an absolute floor for small pools, a corpus-relative
    cutoff for large ones. See DEFAULT_MAX_TOKEN_DF_RATIO's comment for why
    a fixed absolute cap alone doesn't scale.

    Returns DataFrame[entity_id_s1, entity_id_other].
    """
    empty = pd.DataFrame(columns=["entity_id_s1", "entity_id_other"])
    if s1_tokens.empty or other_tokens.empty:
        return empty

    doc_freq = other_tokens.groupby("token")["entity_id"].nunique()
    n_other = max(other_tokens["entity_id"].nunique(), 1)
    effective_max_token_df = max(max_token_df, int(n_other * max_token_df_ratio))

    good_tokens = doc_freq[doc_freq <= effective_max_token_df].index
    if len(good_tokens) == 0:
        return empty

    idf = np.log(n_other / doc_freq.loc[good_tokens].clip(lower=1))

    s1_f = s1_tokens[s1_tokens["token"].isin(good_tokens)]
    other_f = other_tokens[other_tokens["token"].isin(good_tokens)]
    if s1_f.empty or other_f.empty:
        return empty

    # Integer-code everything and expand the join with numpy, one chunk of
    # Source-1 entities at a time. A single pandas merge here is what OOM'd:
    # at the ratio cutoff, common-but-kept tokens make the full join billions
    # of rows (measured 6.2B on the 441K-entity val split). Each entity lives
    # in exactly one chunk, so its top-k is exact.
    countries = pd.Index(pd.unique(pd.concat([s1_f["country"], other_f["country"]])))
    token_index = pd.Index(good_tokens)

    def join_key(df):
        return token_index.get_indexer(df["token"]).astype(np.int64) * len(countries) + countries.get_indexer(df["country"])

    s1_codes, s1_ids = pd.factorize(s1_f["entity_id"])
    other_codes, other_ids = pd.factorize(other_f["entity_id"])

    b_key = join_key(other_f)
    order = np.argsort(b_key, kind="stable")
    b_key, b_other = b_key[order], other_codes[order]
    a_key = join_key(s1_f)
    order = np.argsort(s1_codes, kind="stable")
    a_s1, a_key = s1_codes[order], a_key[order]
    a_weight = idf.to_numpy(dtype=np.float64)[a_key // len(countries)]

    lo = np.searchsorted(b_key, a_key, "left")
    n = np.searchsorted(b_key, a_key, "right") - lo
    per_entity = np.bincount(a_s1, weights=n, minlength=len(s1_ids))
    row_chunk = (np.cumsum(per_entity) // max(max_join_rows, 1)).astype(np.int64)[a_s1]
    bounds = np.flatnonzero(np.diff(row_chunk)) + 1
    n_other_ids = len(other_ids)

    kept_s1, kept_other = [], []
    for st, en in zip(np.r_[0, bounds], np.r_[bounds, len(a_s1)]):
        cn = n[st:en]
        total = int(cn.sum())
        if total == 0:
            continue
        pos = np.repeat(lo[st:en] - (np.cumsum(cn) - cn), cn) + np.arange(total)
        pair = np.repeat(a_s1[st:en].astype(np.int64), cn) * n_other_ids + b_other[pos]
        summed = pd.Series(np.repeat(a_weight[st:en], cn)).groupby(pair).sum()
        del pos, pair
        gs, go = np.divmod(summed.index.to_numpy(), n_other_ids)
        order = np.lexsort((go, -summed.to_numpy(), gs))  # ties broken by other-id order
        gs, go = gs[order], go[order]
        starts = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
        rank = np.arange(len(gs)) - np.repeat(starts, np.diff(np.r_[starts, len(gs)]))
        keep = rank < max_candidates
        kept_s1.append(gs[keep])
        kept_other.append(go[keep])

    if not kept_s1:
        return empty
    return pd.DataFrame({
        "entity_id_s1": np.asarray(s1_ids)[np.concatenate(kept_s1)],
        "entity_id_other": np.asarray(other_ids)[np.concatenate(kept_other)],
    })


def block_candidates(
    s1: pd.DataFrame,
    s2: pd.DataFrame,
    s3: pd.DataFrame,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_token_df: int = DEFAULT_MAX_TOKEN_DF,
    max_token_df_ratio: float = DEFAULT_MAX_TOKEN_DF_RATIO,
    use_phonetic: bool = True,
    reverse_top_k: int = 0,
) -> dict[str, list[str]]:
    """Return dict[s1_entity_id, list[candidate_entity_id]] from Source 2 + 3.

    Every Source-1 id gets an entry (possibly empty). Candidate lists are
    capped at `max_candidates` -- required for scalability and now also
    scored directly (smaller candidate sets rank higher).

    `use_phonetic` adds a third, separately-capped Soundex pass over name
    tokens -- the recall net for transliteration/typo variants that share no
    exact token with the true match. Disable it only if the extra explode+join
    pass does not fit in memory on your machine.

    `reverse_top_k` > 0 adds a record-side pass: each S2/S3 record keeps its
    own top-k S1 entities, and those go to the front of the S1 entity's list.
    The forward cap is per S1 entity, so an entity made of common tokens gets
    its true records crowded out by same-token noise; ranked from the
    record's side the S1 pool is deduplicated and ~5x smaller, and each
    record belongs to at most one S1 entity. Only meaningful when `s1` is the
    full Source-1 pool (as at test time), not a validation subset.
    """
    s1_records = normalize_records(s1)
    other_records = pd.concat([normalize_records(s2), normalize_records(s3)], ignore_index=True)

    # Name words AND address words share one joint IDF-weighted pool, not two
    # independent joins. This matters: a name made of two individually-common
    # words ("Robinson Group" -- "robinson" alone is shared by ~6.6K records,
    # under the doc-frequency cutoff but far above max_candidates) has
    # nothing to break the tie among thousands of same-name-token candidates
    # on name alone. Address overlap ("hartford", "square") gives the joint
    # score enough signal to rank the true match above same-surname noise
    # instead of losing a coin flip on merge order.
    s1_text_tokens = pd.concat(
        [_explode_name_tokens(s1_records), _explode_address_word_tokens(s1_records)], ignore_index=True
    ).drop_duplicates(subset=["entity_id", "token"])
    other_text_tokens = pd.concat(
        [_explode_name_tokens(other_records), _explode_address_word_tokens(other_records)], ignore_index=True
    ).drop_duplicates(subset=["entity_id", "token"])

    text_matches = _capped_join(
        s1_text_tokens, other_text_tokens, max_token_df, max_candidates, max_token_df_ratio,
    )
    reverse_matches = None
    if reverse_top_k > 0:
        reverse_matches = _capped_join(
            other_text_tokens, s1_text_tokens, max_token_df, reverse_top_k, max_token_df_ratio,
        ).rename(columns={"entity_id_s1": "entity_id_other", "entity_id_other": "entity_id_s1"})
    # Free these before building the (separately large) digit-token frames --
    # on a memory-constrained machine, letting a ~10M-row-derived exploded
    # frame sit alive while building another one on top of it is how a join
    # that works fine in isolation turns into an OS-level OOM kill. Measured:
    # this was the actual cause of a crash on a 15.7GB machine, not digit
    # token volume itself (which is unchanged from before this file's
    # text-token join existed).
    del s1_text_tokens, other_text_tokens
    gc.collect()

    # DBA/trade-name recall net: shared PIN/building number even when NEITHER
    # name nor address words overlap at all. Capped separately (smaller
    # max_token_df -- a shared digit token is a stronger, rarer signal).
    digit_matches = _capped_join(
        _explode_digit_tokens(s1_records), _explode_digit_tokens(other_records),
        max(max_token_df // 4, 5), max_candidates, max_token_df_ratio,
    )

    phon_matches = None
    if use_phonetic:
        # Soundex keys are coarser than raw tokens (many variants collapse to
        # one key), so document frequencies run higher -- the ratio-scaled
        # cutoff inside _capped_join is what keeps this from exploding on the
        # full pool. Same memory discipline as above: build, join, free.
        phon_matches = _capped_join(
            _explode_phonetic_tokens(s1_records), _explode_phonetic_tokens(other_records),
            max_token_df, max_candidates, max_token_df_ratio,
        )
        gc.collect()

    candidates: dict[str, list[str]] = {eid: [] for eid in s1_records["entity_id"]}
    for eid, group in text_matches.groupby("entity_id_s1")["entity_id_other"]:
        candidates[eid] = list(group)
    if reverse_matches is not None:
        for eid, group in reverse_matches.groupby("entity_id_s1")["entity_id_other"]:
            candidates[eid] = list(dict.fromkeys(list(group) + candidates[eid]))[:max_candidates]
    for eid, group in digit_matches.groupby("entity_id_s1")["entity_id_other"]:
        merged_ids = list(dict.fromkeys(candidates.get(eid, []) + list(group)))[:max_candidates]
        candidates[eid] = merged_ids
    if phon_matches is not None:
        for eid, group in phon_matches.groupby("entity_id_s1")["entity_id_other"]:
            merged_ids = list(dict.fromkeys(candidates.get(eid, []) + list(group)))[:max_candidates]
            candidates[eid] = merged_ids

    return candidates


def merge_candidates(
    base: dict[str, list[str]],
    extras: dict[str, list[str]],
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> dict[str, list[str]]:
    """Union a second candidate source into `base`, preserving base ordering
    and capping per entity.

    Base candidates are kept first (they carry the strongest IDF/ranking signal
    from the primary blocking pass); extras are appended in order and deduped.
    The union is then truncated to `max_candidates` -- the cap that
    candidate_pairs.tsv is now scored on directly (smaller per-entity sets
    rank higher), so we do not relax it when merging recall-heavy external
    candidates (e.g. approach 3's embedding retrieval, which is the only one of
    the four approaches that escapes the token-overlap recall ceiling).
    """
    merged = {eid: list(refs) for eid, refs in base.items()}
    for eid, refs in extras.items():
        slot = merged.setdefault(eid, [])
        seen = set(slot)
        for r in refs:
            if r not in seen:
                seen.add(r)
                slot.append(r)
        merged[eid] = merged[eid][:max_candidates]
    return merged


def load_and_merge_candidates(
    candidates: dict[str, list[str]],
    extra_paths: list[str],
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> dict[str, list[str]]:
    """Union one or more external candidate_pairs.tsv files into `candidates`.

    Used to let approaches 1/2/4 (whose token-phonetic blocking has the
    measured recall ceiling) inherit approach 3's embedding-retrieved
    candidates, the only approach that escapes that ceiling. Each file is read
    with shared.submission.read_id_map and merged via merge_candidates (base
    ordering preserved, deduped, capped). Missing files are skipped with a
    printed note rather than crashing the run.
    """
    if not extra_paths:
        return candidates
    merged = candidates
    for path in extra_paths:
        try:
            extras = read_id_map(path)
        except FileNotFoundError:
            print(f"  [extra-candidates] not found, skipped: {path}")
            continue
        merged = merge_candidates(merged, extras, max_candidates)
    return merged
