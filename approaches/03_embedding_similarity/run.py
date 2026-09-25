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
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
    name = normalize_name(business_name)
    address = normalize_address(business_address)
    return f"{name} ; {address} ; {country.strip().lower()}"


def build_texts_for_df(df: pd.DataFrame) -> list[str]:
    """Vectorized equivalent of build_text() for a whole DataFrame -- used for
    the real encode path so normalization doesn't become a per-row Python
    loop at millions-of-rows scale (see shared/text_utils.py's *_series note).
    """
    if df.empty:
        return []
    names = normalize_name_series(df["business_name"])
    addresses = normalize_address_series(df["business_address"])
    countries = df["country"].str.strip().str.lower()
    return (names + " ; " + addresses + " ; " + countries).tolist()


def make_sentence_transformer_embed_fn(model_name: str, batch_size: int = DEFAULT_BATCH_SIZE):
    """Build a real embed_fn(texts) -> np.ndarray backed by sentence-transformers.

    Kept as a factory (rather than importing/loading at module scope) so
    tests can inject a fake embed_fn instead and never need network access or
    GPU time just to exercise the nearest-neighbor/threshold logic.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed_fn(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, model.get_sentence_embedding_dimension()), dtype=np.float32)
        return np.asarray(
            model.encode(texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True),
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
    try:
        import faiss
        return faiss
    except ImportError:
        return None


APPROX_INDEX_THRESHOLD = 50_000
DEFAULT_NPROBE = 16


def build_index(
    embeddings: np.ndarray,
    use_faiss: bool = True,
    use_approx: bool | None = None,
    nlist: int | None = None,
    nprobe: int = DEFAULT_NPROBE,
):
    """Nearest-neighbor index over L2-normalized embeddings (inner product ==
    cosine similarity). Returns (kind, backing_object); `use_faiss=False` is
    exposed purely so tests can exercise the numpy fallback path even in an
    environment where faiss IS installed.

    `use_approx=None` (default) auto-picks: exact IndexFlatIP below
    APPROX_INDEX_THRESHOLD vectors (matches existing test expectations at
    small scale), IVF above it. Exact search is O(n) per query -- at the
    real ~10.3M-record Source-2/3 pool that's on the order of petaflops for
    a few hundred thousand queries, realistically hours on CPU-only faiss.
    IVF trades a small amount of recall for a large constant-factor speedup
    by only searching `nprobe` of `nlist` clusters per query.
    """
    if embeddings.shape[0] == 0:
        return ("empty", None)

    n, dim = embeddings.shape
    if use_approx is None:
        use_approx = n > APPROX_INDEX_THRESHOLD

    faiss = _try_import_faiss() if use_faiss else None
    if faiss is not None:
        if use_approx:
            if nlist is None:
                nlist = max(100, min(4096, int(n ** 0.5)))
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            rng = np.random.default_rng(0)
            train_size = min(n, max(nlist * 40, 100_000))
            train_sample = (
                embeddings[rng.choice(n, size=train_size, replace=False)]
                if train_size < n else embeddings
            )
            index.train(train_sample.astype(np.float32))
            index.add(embeddings.astype(np.float32))
            index.nprobe = nprobe
            return ("faiss", index)

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype(np.float32))
        return ("faiss", index)

    # Fallback: keep the raw matrix, search does a batched dot product.
    return ("numpy", embeddings.astype(np.float32))


def _numpy_topk_search(query_embeddings: np.ndarray, embeddings: np.ndarray, top_k: int):
    """Batched cosine-similarity top-k without faiss.

    Both inputs are assumed L2-normalized, so a plain matrix product gives
    cosine similarity for every (query, other) pair at once -- still a single
    vectorized numpy op, not a per-row Python loop.
    """
    n_queries = query_embeddings.shape[0]
    n_other = embeddings.shape[0]
    k = min(top_k, n_other)
    if k == 0:
        return np.zeros((n_queries, 0), dtype=np.float32), np.zeros((n_queries, 0), dtype=np.int64)

    sims = query_embeddings.astype(np.float32) @ embeddings.T  # (n_queries, n_other)
    if k < n_other:
        part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    else:
        part = np.tile(np.arange(n_other), (n_queries, 1))

    row_idx = np.arange(n_queries)[:, None]
    part_scores = sims[row_idx, part]
    order = np.argsort(-part_scores, axis=1)
    sorted_idx = part[row_idx, order]
    sorted_scores = part_scores[row_idx, order]
    return sorted_scores, sorted_idx


def search_index(index, query_embeddings: np.ndarray, top_k: int):
    """Return (scores, indices) of shape (n_queries, <=top_k) -- indices into
    the embedding matrix build_index() was given."""
    kind, obj = index
    n_queries = query_embeddings.shape[0]
    if kind == "empty" or n_queries == 0:
        return np.zeros((n_queries, 0), dtype=np.float32), np.zeros((n_queries, 0), dtype=np.int64)

    if kind == "faiss":
        return obj.search(query_embeddings.astype(np.float32), top_k)

    return _numpy_topk_search(query_embeddings, obj, top_k)


def nearest_neighbor_candidates(
    s1_ids: list[str], s1_emb: np.ndarray, other_ids: list[str], other_emb: np.ndarray,
    top_k: int, use_faiss: bool = True,
    use_approx: bool | None = None, nlist: int | None = None, nprobe: int = DEFAULT_NPROBE,
) -> dict[str, list[tuple[str, float]]]:
    """dict[s1_entity_id, list[(candidate_entity_id, cosine_sim)]], sorted
    descending by similarity, capped at top_k. Every s1 id gets an entry
    (possibly empty) -- this dict IS candidate_pairs.tsv once ids are
    stripped of their scores.
    """
    candidates: dict[str, list[tuple[str, float]]] = {eid: [] for eid in s1_ids}
    if not s1_ids or not other_ids:
        return candidates

    index = build_index(other_emb, use_faiss=use_faiss, use_approx=use_approx, nlist=nlist, nprobe=nprobe)
    scores, indices = search_index(index, s1_emb, top_k)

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
    use_approx: bool | None = None,
    nlist: int | None = None,
    nprobe: int = DEFAULT_NPROBE,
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
    other_ids, other_emb = embed_records(other_df, embed_fn, batch_size=batch_size)

    candidates_with_scores = nearest_neighbor_candidates(
        s1_ids, s1_emb, other_ids, other_emb, top_k,
        use_approx=use_approx, nlist=nlist, nprobe=nprobe,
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
        "--local-validate", action="store_true",
        help="sweep thresholds on a held-out split of train/ instead of writing a submission",
    )
    ap.add_argument(
        "--exact-index", action="store_true",
        help=f"force exact IndexFlatIP search even above {APPROX_INDEX_THRESHOLD} records "
             "(slow at real scale -- only for small debugging runs)",
    )
    ap.add_argument("--nlist", type=int, default=None, help="IVF cluster count (auto by default)")
    ap.add_argument("--nprobe", type=int, default=DEFAULT_NPROBE, help="IVF clusters searched per query")
    args = ap.parse_args()
    use_approx = False if args.exact_index else None

    if args.local_validate:
        local_validate(
            args.dataset_root,
            thresholds=[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
            model_name=args.model_name, top_k=args.top_k, batch_size=args.batch_size,
            use_approx=use_approx, nlist=args.nlist, nprobe=args.nprobe,
        )
        return

    data = load_split(args.dataset_root, args.split)
    s1, s2, s3 = data["source1"], data["source2"], data["source3"]
    all_s1_ids = list(s1["entity_id"])

    embed_fn = make_sentence_transformer_embed_fn(args.model_name, batch_size=args.batch_size)
    s1_ids, s1_emb = embed_records(s1, embed_fn, batch_size=args.batch_size)
    other_df = pd.concat([s2, s3], ignore_index=True)
    other_ids, other_emb = embed_records(other_df, embed_fn, batch_size=args.batch_size)

    candidates_with_scores = nearest_neighbor_candidates(
        s1_ids, s1_emb, other_ids, other_emb, args.top_k,
        use_approx=use_approx, nlist=args.nlist, nprobe=args.nprobe,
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
