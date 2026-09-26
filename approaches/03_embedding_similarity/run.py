"""Approach 3: Embedding / bi-encoder similarity matching.

Unlike approaches 1/2/4, this approach does NOT use shared.blocking's
token-overlap pipeline -- the whole point of embeddings here is to catch
matches that token-overlap blocking misses entirely (measured on the real
training data at a 29% recall ceiling: 71% of non-singleton entities have no
true match reachable because the records share no name tokens -- DBA/trade
names, transliteration, heavy rewording, reordering). So blocking AND scoring
are both embedding-based in this file: nearest-neighbor cosine similarity
over a small pretrained sentence embedding model IS the candidate generator,
and thresholding that same similarity IS the match decision.

Model constraint: MIT/Apache-2.0 license, <=8B params. Default is
sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0, ~22M params, well under
the cap) -- swappable via --model-name, e.g.
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0,
multilingual, worth trying given India/France transliteration + accents).
Verify the exact license + param count of whatever checkpoint you swap in --
the license/size constraint is a hard submission requirement.

Pipeline:
  1. build_text() -> "{normalized_name} ; {normalized_address} ; {country}"
     (shared.text_utils normalization, reused from approach 1/2).
  2. Encode source1 and source2+3 in large batches via the model's own
     .encode(texts, batch_size=..., show_progress_bar=False) -- never loop
     row-by-row through the model, that's the whole performance risk here.
  3. Build a nearest-neighbor index over the combined source2+3 embeddings:
     faiss.IndexFlatIP if faiss is importable, else a batched numpy
     cosine-similarity top-k fallback (both paths implemented and tested --
     don't hard-fail just because faiss isn't installed in some environment).
  4. For each source1 entity, top --top-k nearest neighbors BY COSINE
     SIMILARITY are the candidates -- this list IS candidate_pairs.tsv (keep
     top-k small: candidate_pairs.tsv is now scored on final ranking, and a
     smaller candidate set per Source-1 entity ranks higher).
  5. Threshold on cosine similarity (--threshold) decides which of the
     top-k are kept as real matches in matching_results.tsv.

SCALE NOTE: IndexFlatIP is exact but O(n) per query. That's fine for
correctness at the small/synthetic scale this session validates against; a
real run over the full ~5M-record source2+3 pool should swap in an
approximate index (faiss IVF/HNSW) for speed, but that's a later, GPU-backed
session's job, not this one's.

Run:
    python approaches/03_embedding_similarity/run.py \
        --dataset-root dataset --output-dir output/03_embedding_similarity

Tune --top-k / --threshold against your own held-out F_0.5 before spending a
submission on it:
    python approaches/03_embedding_similarity/run.py --local-validate
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# pip faiss and torch each bundle their own libomp on macOS; the second one to
# initialize aborts the process ("OMP: Error #15"). Allowing the duplicate is
# the standard workaround -- test_numpy_fallback_matches_faiss_result guards
# against it silently changing results.
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
try:
    import faiss as _faiss
except ImportError:
    _faiss = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.data_loader import ground_truth_to_dict, load_split  # noqa: E402
from shared.eval import macro_f_beta, train_val_split  # noqa: E402
from shared.submission import write_candidate_pairs, write_matching_results  # noqa: E402
from shared.text_utils import (  # noqa: E402
    normalize_address,
    normalize_address_series,
    normalize_name,
    normalize_name_series,
)

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOP_K = 20
DEFAULT_BATCH_SIZE = 256


def build_text(business_name: str, business_address: str, country: str) -> str:
    """Row-level embedding input text: normalized name + address + country."""
    country = country.strip().lower()
    name = normalize_name(business_name)
    address = normalize_address(business_address, country)
    return f"{name} ; {address} ; {country}"


def build_texts_for_df(df: pd.DataFrame) -> list[str]:
    """Vectorized equivalent of build_text() for a whole DataFrame -- used for
    the real encode path so normalization doesn't become a per-row Python
    loop at millions-of-rows scale (see shared/text_utils.py's *_series note).
    """
    if df.empty:
        return []
    countries = df["country"].str.strip().str.lower()
    names = normalize_name_series(df["business_name"])
    addresses = normalize_address_series(df["business_address"], countries)
    return (names + " ; " + addresses + " ; " + countries).tolist()


def make_sentence_transformer_embed_fn(model_name: str, batch_size: int = DEFAULT_BATCH_SIZE):
    """Build a real embed_fn(texts) -> np.ndarray backed by sentence-transformers.

    Kept as a factory (rather than importing/loading at module scope) so
    tests can inject a fake embed_fn instead and never need network access or
    GPU time just to exercise the nearest-neighbor/threshold logic.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    print(f"[embed] model device: {model.device}", flush=True)

    def embed_fn(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, model.get_sentence_embedding_dimension()), dtype=np.float32)
        # show_progress_bar=True: at millions-of-records scale this is the
        # only visibility into whether encoding is progressing or stalled --
        # a silent single blocking call here previously made a stalled/
        # CPU-fallback run indistinguishable from a slow-but-healthy one.
        return np.asarray(
            model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True),
            dtype=np.float32,
        )

    return embed_fn


def embed_records(df: pd.DataFrame, embed_fn, batch_size: int = DEFAULT_BATCH_SIZE):
    """entity_id list + L2-normalized embedding matrix for df's rows.

    `embed_fn` is injectable (real model factory above, or a fake/stub in
    tests) and is always called once over the full batch of texts, never
    row-by-row. Embeddings are L2-normalized so a plain dot product equals
    cosine similarity downstream (needed for faiss.IndexFlatIP and for the
    numpy fallback alike).

    Returns (entity_ids: list[str], embeddings: np.ndarray[n, dim]).
    """
    if df.empty:
        return [], np.zeros((0, 0), dtype=np.float32)

    entity_ids = df["entity_id"].tolist()
    texts = build_texts_for_df(df)
    embeddings = np.asarray(embed_fn(texts), dtype=np.float32)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = embeddings / norms
    return entity_ids, embeddings


def _try_import_faiss():
    return _faiss


DEFAULT_NLIST = 4096
DEFAULT_HNSW_M = 32
DEFAULT_HNSW_EF = 200
DEFAULT_MAX_BYTES = 1 << 30  # 1 GiB budget for the numpy fallback's per-chunk similarity matrix


def build_index(
    embeddings: np.ndarray,
    use_faiss: bool = True,
    index_kind: str = "auto",
    nlist: int = DEFAULT_NLIST,
    hnsw_m: int = DEFAULT_HNSW_M,
    hnsw_ef: int = DEFAULT_HNSW_EF,
    train_sample: int = 200_000,
):
    """Nearest-neighbor index over L2-normalized embeddings (inner product ==
    cosine similarity). Returns (kind, backing_object).

    index_kind:
      - "flat"  : exact, O(n) per query (faiss.IndexFlatIP). Fine for tests and
                  small pools, infeasible at the real ~10M scale.
      - "ivf"   : inverted file (IndexIVFFlat) -- trained on up to `train_sample`
                  rows, sublinear scan. Best memory/quality trade-off for big pools.
      - "hnsw"  : graph (IndexHNSWFlat), no training pass, best recall/speed at
                  very large n but higher index memory.
      - "auto"  : flat for n <= 100k, ivf up to ~2M, hnsw above that.

    Embedding inner-product == cosine only because callers L2-normalize first
    (see embed_records); that is enforced here by using METRIC_INNER_PRODUCT.

    `use_faiss=False` forces the ("numpy", matrix) fallback -- exposed so tests
    can exercise the numpy path even when faiss IS installed.
    """
    n = embeddings.shape[0]
    if n == 0:
        return ("empty", None)
    embs = embeddings.astype(np.float32)

    if not use_faiss:
        return ("numpy", embs)

    faiss = _try_import_faiss()
    if faiss is None:
        return ("numpy", embs)

    dim = embs.shape[1]
    kind = index_kind
    if kind == "auto":
        if n <= 100_000:
            kind = "flat"
        elif n <= 2_000_000:
            kind = "ivf"
        else:
            kind = "hnsw"

    if kind == "flat":
        index = faiss.IndexFlatIP(dim)
        index.add(embs)
        return ("faiss-flat", index)

    if kind == "ivf":
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        sample = embs if n <= train_sample else embs[np.linspace(0, n - 1, train_sample).astype(int)]
        index.train(sample)
        index.add(embs)
        index.nprobe = max(nlist // 64, 8)
        return ("faiss-ivf", index)

    # hnsw
    index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    index.add(embs)
    index.hnsw.ef = hnsw_ef
    return ("faiss-hnsw", index)


DEFAULT_INDEX_CHUNK_ROWS = 200_000


def embed_and_index_streaming(
    df: pd.DataFrame,
    embed_fn,
    batch_size: int = DEFAULT_BATCH_SIZE,
    use_faiss: bool = True,
    index_kind: str = "auto",
    nlist: int = DEFAULT_NLIST,
    hnsw_m: int = DEFAULT_HNSW_M,
    hnsw_ef: int = DEFAULT_HNSW_EF,
    train_sample: int = 200_000,
    chunk_rows: int = DEFAULT_INDEX_CHUNK_ROWS,
):
    """Embed df's rows and build the index incrementally, chunk_rows at a time,
    instead of embedding the entire pool into one array first.

    A single embed_records() call over the full ~10.3M-record "other" pool
    accumulates every resulting embedding before returning -- ~19GB for just
    the final float32 array (10.3M x 384 x 4 bytes), likely more transiently
    during accumulation. Measured: this OOM-killed (exit -9) a real GPU run
    even with CUDA confirmed working, so it isn't a device problem -- it's
    that nothing was ever chunked on the memory axis, only on the compute
    axis (sentence-transformers batches internally by `batch_size`, but still
    returns one array for the whole input list). Here, each chunk is embedded
    and added to the index immediately, then discarded -- peak memory is one
    chunk's embeddings (chunk_rows x dim x 4 bytes, a few hundred MB) plus
    whatever the index itself must eventually hold, not both a standalone
    full-pool array AND the index's copy simultaneously.

    IVF needs a coherent sample before any add() calls; the first chunk (up
    to train_sample rows) is used for that. HNSW/flat need no training pass
    and stream cleanly. The no-faiss numpy fallback can't add incrementally
    (a plain matrix has no "index" to grow), so it still accumulates -- that
    path is for small/test-scale pools where this isn't a real concern.

    Returns (entity_ids: list[str], index) -- the (kind, backing_object) pair
    search_index() expects. Raw embeddings are not returned/retained.
    """
    n_total = len(df)
    if n_total == 0:
        return [], ("empty", None)

    faiss = _try_import_faiss() if use_faiss else None
    if faiss is None:
        # No incremental "index" to stream into -- fall back to the
        # accumulate-then-build path (fine at small/test scale).
        entity_ids, embeddings = embed_records(df, embed_fn, batch_size=batch_size)
        return entity_ids, build_index(
            embeddings, use_faiss=use_faiss, index_kind=index_kind, nlist=nlist,
            hnsw_m=hnsw_m, hnsw_ef=hnsw_ef, train_sample=train_sample,
        )

    kind = index_kind
    if kind == "auto":
        if n_total <= 100_000:
            kind = "flat"
        elif n_total <= 2_000_000:
            kind = "ivf"
        else:
            kind = "hnsw"

    entity_ids: list[str] = []
    index = None
    dim = None

    def embed_chunk(chunk_df):
        texts = build_texts_for_df(chunk_df)
        emb = np.asarray(embed_fn(texts), dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return emb / norms

    for start in range(0, n_total, chunk_rows):
        chunk_df = df.iloc[start:start + chunk_rows]
        emb = embed_chunk(chunk_df)

        if index is None:
            dim = emb.shape[1]
            if kind == "flat":
                index = faiss.IndexFlatIP(dim)
            elif kind == "ivf":
                quantizer = faiss.IndexFlatIP(dim)
                index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
                train_emb = emb if emb.shape[0] >= min(train_sample, 1) else emb
                index.train(train_emb[:train_sample])
                index.nprobe = max(nlist // 64, 8)
            else:  # hnsw
                index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = 200

        index.add(emb)
        entity_ids.extend(chunk_df["entity_id"].tolist())
        print(f"[index] {len(entity_ids)}/{n_total} other-pool records embedded+indexed", flush=True)

    if kind == "hnsw":
        index.hnsw.ef = hnsw_ef

    return entity_ids, (f"faiss-{kind}", index)


def _numpy_topk_search(
    query_embeddings: np.ndarray, embeddings: np.ndarray, top_k: int,
    max_bytes: int = DEFAULT_MAX_BYTES,
):
    """Batched cosine-similarity top-k without faiss.

    Both inputs are assumed L2-normalized, so a plain matrix product gives
    cosine similarity for every (query, other) pair at once. To avoid OOM on the
    real ~10M-record pool (a full `(n_queries x n_other)` matrix is terabytes),
    queries are processed in chunks sized to stay under `max_bytes` per chunk:
    `chunk = max(1, max_bytes // (n_other * 4))`. Each chunk is a single
    vectorized numpy op -- still no per-row Python loop.
    """
    n_queries = query_embeddings.shape[0]
    n_other = embeddings.shape[0]
    k = min(top_k, n_other)
    if k == 0:
        return np.zeros((n_queries, 0), dtype=np.float32), np.zeros((n_queries, 0), dtype=np.int64)

    chunk = max(1, int(max_bytes // (n_other * 4)))
    out_scores, out_idx = [], []
    for start in range(0, n_queries, chunk):
        q = query_embeddings[start:start + chunk]  # (c, dim)
        sims = q @ embeddings.T  # (c, n_other) -- stays under max_bytes by construction
        if k < n_other:
            part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        else:
            part = np.tile(np.arange(n_other), (q.shape[0], 1))
        row_idx = np.arange(q.shape[0])[:, None]
        ps = sims[row_idx, part]
        order = np.argsort(-ps, axis=1)
        out_scores.append(ps[row_idx, order])
        out_idx.append(part[row_idx, order])
    return np.concatenate(out_scores, axis=0), np.concatenate(out_idx, axis=0)


def search_index(
    index, query_embeddings: np.ndarray, top_k: int,
    max_bytes: int = DEFAULT_MAX_BYTES,
):
    """Return (scores, indices) of shape (n_queries, <=top_k) -- indices into
    the embedding matrix build_index() was given."""
    kind, obj = index
    n_queries = query_embeddings.shape[0]
    if kind == "empty" or n_queries == 0:
        return np.zeros((n_queries, 0), dtype=np.float32), np.zeros((n_queries, 0), dtype=np.int64)

    if kind == "numpy":
        return _numpy_topk_search(query_embeddings, obj, top_k, max_bytes=max_bytes)

    return obj.search(query_embeddings.astype(np.float32), top_k)


def nearest_neighbor_candidates(
    s1_ids: list[str], s1_emb: np.ndarray, other_ids: list[str], other_emb: np.ndarray,
    top_k: int, use_faiss: bool = True, index_kind: str = "auto",
    nlist: int = DEFAULT_NLIST, hnsw_m: int = DEFAULT_HNSW_M,
    hnsw_ef: int = DEFAULT_HNSW_EF, max_bytes: int = DEFAULT_MAX_BYTES,
) -> dict[str, list[tuple[str, float]]]:
    """dict[s1_entity_id, list[(candidate_entity_id, cosine_sim)]], sorted
    descending by similarity, capped at top_k. Every s1 id gets an entry
    (possibly empty) -- this dict IS candidate_pairs.tsv once ids are
    stripped of their scores.
    """
    candidates: dict[str, list[tuple[str, float]]] = {eid: [] for eid in s1_ids}
    if not s1_ids or not other_ids:
        return candidates

    index = build_index(
        other_emb, use_faiss=use_faiss, index_kind=index_kind, nlist=nlist,
        hnsw_m=hnsw_m, hnsw_ef=hnsw_ef,
    )
    return candidates_from_prebuilt_index(s1_ids, s1_emb, other_ids, index, top_k, max_bytes=max_bytes)


def candidates_from_prebuilt_index(
    s1_ids: list[str], s1_emb: np.ndarray, other_ids: list[str], index, top_k: int,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> dict[str, list[tuple[str, float]]]:
    """Same result shape as nearest_neighbor_candidates(), but takes an
    already-built (kind, backing_object) index (e.g. from
    embed_and_index_streaming()) instead of building one from a raw
    embeddings matrix -- used when the "other" side was embedded+indexed in
    memory-bounded chunks rather than all at once.
    """
    candidates: dict[str, list[tuple[str, float]]] = {eid: [] for eid in s1_ids}
    if not s1_ids or not other_ids:
        return candidates

    scores, indices = search_index(index, s1_emb, top_k, max_bytes=max_bytes)

    n_other = len(other_ids)
    for row, s1_id in enumerate(s1_ids):
        pairs = []
        for col in range(indices.shape[1]):
            idx = int(indices[row, col])
            if idx < 0 or idx >= n_other:
                continue  # faiss pads short result rows with -1
            pairs.append((other_ids[idx], float(scores[row, col])))
        candidates[s1_id] = pairs
    return candidates


def apply_threshold(
    candidates_with_scores: dict[str, list[tuple[str, float]]], threshold: float
) -> dict[str, list[str]]:
    """Cheap filter over a nearest_neighbor_candidates() result -- no re-embedding
    or re-searching. Mirrors approach 1's score-once/apply-threshold-per-sweep
    split so local_validate() doesn't redo retrieval per threshold."""
    matches: dict[str, list[str]] = {}
    for s1_id, pairs in candidates_with_scores.items():
        kept = [cid for cid, score in pairs if score >= threshold]
        if kept:
            matches[s1_id] = kept
    return matches


def local_validate(
    dataset_root: str,
    thresholds: list[float],
    model_name: str = DEFAULT_MODEL_NAME,
    top_k: int = DEFAULT_TOP_K,
    val_fraction: float = 0.2,
    batch_size: int = DEFAULT_BATCH_SIZE,
    embed_fn=None,
    use_faiss: bool = True,
    index_kind: str = "auto",
    nlist: int = DEFAULT_NLIST,
    hnsw_m: int = DEFAULT_HNSW_M,
    hnsw_ef: int = DEFAULT_HNSW_EF,
    max_bytes: int = DEFAULT_MAX_BYTES,
):
    """Sweep thresholds on a held-out split of train/, report the blocking
    (retrieval) recall ceiling, avg candidates/entity, and macro F_0.5 per
    threshold -- embed+retrieve ONCE, reuse for every threshold in the sweep.
    """
    data = load_split(dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]

    _, val_ids = train_val_split(gt, val_fraction=val_fraction)
    val_ids = set(val_ids)
    s1_val = s1[s1["entity_id"].isin(val_ids)]
    truth = {k: v for k, v in ground_truth_to_dict(gt).items() if k in val_ids}

    if embed_fn is None:
        embed_fn = make_sentence_transformer_embed_fn(model_name, batch_size=batch_size)

    s1_ids, s1_emb = embed_records(s1_val, embed_fn, batch_size=batch_size)
    other_df = pd.concat([s2, s3], ignore_index=True)
    # Chunked embed+index (not embed_records + build_index): a single
    # embed_records() call over the full ~10.3M-record pool accumulates
    # every embedding before returning, which OOM-killed a real run even
    # with GPU confirmed working. See embed_and_index_streaming()'s docstring.
    other_ids, index = embed_and_index_streaming(
        other_df, embed_fn, batch_size=batch_size,
        use_faiss=use_faiss, index_kind=index_kind, nlist=nlist,
        hnsw_m=hnsw_m, hnsw_ef=hnsw_ef,
    )

    candidates_with_scores = candidates_from_prebuilt_index(
        s1_ids, s1_emb, other_ids, index, top_k, max_bytes=max_bytes,
    )

    candidate_sizes = [len(v) for v in candidates_with_scores.values()]
    avg_candidates = sum(candidate_sizes) / len(candidate_sizes) if candidate_sizes else 0.0
    reachable = sum(
        1 for s1_id, matched in truth.items()
        if not matched or matched & {cid for cid, _ in candidates_with_scores.get(s1_id, [])}
    )
    print(f"Blocking recall ceiling: {reachable}/{len(truth)} entities have all/no matches reachable")
    print(f"Avg candidates per Source-1 entity: {avg_candidates:.1f} (cap={top_k})")

    for threshold in thresholds:
        matches = apply_threshold(candidates_with_scores, threshold)
        predictions = {sid: set(v) for sid, v in matches.items()}
        score = macro_f_beta(predictions, truth)
        print(f"threshold={threshold:.2f}  macro F_0.5={score:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/03_embedding_similarity")
    ap.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--threshold", type=float, default=0.80)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument(
        "--index-kind", default="auto", choices=["auto", "flat", "ivf", "hnsw"],
        help="faiss index type for candidate retrieval. 'auto' picks flat/ivf/hnsw "
        "by pool size; use 'flat' for exact small-pool runs, ivf/hnsw for the real "
        "~5M-pool (IndexFlatIP is O(n)/query and the numpy fallback OOMs at that "
        "scale). Use --no-faiss to force the chunked numpy fallback.",
    )
    ap.add_argument("--nlist", type=int, default=DEFAULT_NLIST, help="IVF nlist (ignored unless --index-kind ivf)")
    ap.add_argument("--hnsw-m", type=int, default=DEFAULT_HNSW_M, help="HNSW graph degree (ignored unless --index-kind hnsw)")
    ap.add_argument("--hnsw-ef", type=int, default=DEFAULT_HNSW_EF, help="HNSW search ef (ignored unless --index-kind hnsw)")
    ap.add_argument(
        "--max-bytes", type=int, default=DEFAULT_MAX_BYTES,
        help="memory budget (bytes) for the numpy fallback's per-chunk similarity matrix",
    )
    ap.add_argument(
        "--no-faiss", action="store_true",
        help="force the chunked numpy cosine top-k fallback (no faiss index)",
    )
    ap.add_argument(
        "--local-validate", action="store_true",
        help="sweep thresholds on a held-out split of train/ instead of writing a submission",
    )
    args = ap.parse_args()

    use_faiss = not args.no_faiss

    if args.local_validate:
        local_validate(
            args.dataset_root,
            thresholds=[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
            model_name=args.model_name, top_k=args.top_k, batch_size=args.batch_size,
            use_faiss=use_faiss, index_kind=args.index_kind, nlist=args.nlist,
            hnsw_m=args.hnsw_m, hnsw_ef=args.hnsw_ef, max_bytes=args.max_bytes,
        )
        return

    data = load_split(args.dataset_root, args.split)
    s1, s2, s3 = data["source1"], data["source2"], data["source3"]
    all_s1_ids = list(s1["entity_id"])

    embed_fn = make_sentence_transformer_embed_fn(args.model_name, batch_size=args.batch_size)
    s1_ids, s1_emb = embed_records(s1, embed_fn, batch_size=args.batch_size)
    other_df = pd.concat([s2, s3], ignore_index=True)
    other_ids, index = embed_and_index_streaming(
        other_df, embed_fn, batch_size=args.batch_size,
        use_faiss=use_faiss, index_kind=args.index_kind, nlist=args.nlist,
        hnsw_m=args.hnsw_m, hnsw_ef=args.hnsw_ef,
    )

    candidates_with_scores = candidates_from_prebuilt_index(
        s1_ids, s1_emb, other_ids, index, args.top_k, max_bytes=args.max_bytes,
    )
    matches = apply_threshold(candidates_with_scores, args.threshold)
    candidates = {k: [c for c, _ in v] for k, v in candidates_with_scores.items()}

    out_dir = Path(args.output_dir)
    write_candidate_pairs(out_dir / "candidate_pairs.tsv", candidates, all_s1_ids)
    write_matching_results(out_dir / "matching_results.tsv", matches, all_s1_ids)

    n_matched = sum(1 for v in matches.values() if v)
    print(f"{n_matched}/{len(all_s1_ids)} Source-1 entities got >=1 match")
    print(f"Wrote {out_dir / 'matching_results.tsv'} and {out_dir / 'candidate_pairs.tsv'}")


if __name__ == "__main__":
    main()
