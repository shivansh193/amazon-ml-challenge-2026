"""Synthetic smoke tests for approach 3's embedding retrieval + threshold
logic, so it's verified before spending GPU time on a real, larger-scale run.
Run with:

    python approaches/03_embedding_similarity/test_run.py

(Can't literally import a dotted module starting with a digit, so this file
is run directly rather than imported -- see the __main__ block loading it
via importlib, or just run it as a script from the repo root.)

Most tests use a small deterministic fake embedder (bag-of-words over a fixed
vocab) instead of the real sentence-transformers model, so the
nearest-neighbor/threshold logic is verified independent of network access or
GPU time. One end-to-end test (test_real_model_end_to_end_round_trip) DOES use
the real default model -- sentence-transformers/all-MiniLM-L6-v2 downloads
and encodes successfully in this sandbox, so it's exercised directly there.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_PATH = Path(__file__).resolve().parent / "run.py"
spec = importlib.util.spec_from_file_location("approach03_run", MODULE_PATH)
run = importlib.util.module_from_spec(spec)
sys.modules["approach03_run"] = run
spec.loader.exec_module(run)


def make_df(rows):
    return pd.DataFrame(rows, columns=["entity_id", "business_name", "business_address", "country"])


def make_bow_embed_fn(vocab: list[str]):
    """Deterministic fake embed_fn: bag-of-words counts over a fixed vocab.

    Records sharing more normalized tokens get higher cosine similarity;
    records sharing none get exactly zero similarity. The vocab is fixed (not
    rebuilt per call) so embeddings from separate embed_records() calls (e.g.
    once for source1, once for source2+3) live in the same vector space and
    remain comparable -- exactly like a real model's fixed embedding
    dimension.
    """
    vocab_index = {tok: i for i, tok in enumerate(vocab)}

    def embed_fn(texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in text.replace(";", " ").split():
                idx = vocab_index.get(tok)
                if idx is not None:
                    vecs[row, idx] += 1.0
        return vecs

    return embed_fn


BOW_VOCAB = [
    "acme", "corp", "corporation", "main", "road", "us",
    "zephyr", "bakery", "nowhere", "lane", "france",
    "blue", "ocean", "traders", "harbor", "india",
    "red", "mountain", "logistics", "hilltop", "avenue",
    "building", "sector", "five", "complex", "totally", "different", "trade", "name",
]


def test_true_match_is_top_candidate_and_kept_above_threshold():
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Road", "US")])
    s2 = make_df([
        ("S2-1", "Acme Corporation", "12 Main Road", "US"),  # true match, near-identical
        ("S2-2", "Zephyr Bakery", "1 Nowhere Lane", "France"),  # unrelated
    ])
    s3 = make_df([])

    embed_fn = make_bow_embed_fn(BOW_VOCAB)
    s1_ids, s1_emb = run.embed_records(s1, embed_fn)
    other_df = pd.concat([s2, s3], ignore_index=True)
    other_ids, other_emb = run.embed_records(other_df, embed_fn)

    candidates = run.nearest_neighbor_candidates(s1_ids, s1_emb, other_ids, other_emb, top_k=5)
    top_candidate_id, top_score = candidates["S1-1"][0]
    assert top_candidate_id == "S2-1", candidates
    assert top_score > 0.5, candidates

    matches = run.apply_threshold(candidates, threshold=0.5)
    assert matches.get("S1-1") == ["S2-1"], matches


def test_unrelated_business_is_not_a_false_positive():
    s1 = make_df([("S1-1", "Blue Ocean Traders", "45 Harbor Road", "India")])
    s2 = make_df([("S2-1", "Red Mountain Logistics", "12 Hilltop Avenue", "US")])
    s3 = make_df([])

    embed_fn = make_bow_embed_fn(BOW_VOCAB)
    s1_ids, s1_emb = run.embed_records(s1, embed_fn)
    other_df = pd.concat([s2, s3], ignore_index=True)
    other_ids, other_emb = run.embed_records(other_df, embed_fn)

    candidates = run.nearest_neighbor_candidates(s1_ids, s1_emb, other_ids, other_emb, top_k=5)
    # totally disjoint vocab -> zero cosine similarity
    assert candidates["S1-1"][0][1] == 0.0, candidates

    matches = run.apply_threshold(candidates, threshold=0.5)
    assert matches.get("S1-1", []) == [], matches


def test_dba_style_match_via_shared_building_number_survives_embedding():
    # Name is completely different (trade name), but the address/building
    # number token overlaps -- exactly the kind of match token-blocking
    # (shared/blocking.py) misses on the name side but embeddings can still
    # surface via the address portion of the combined text.
    s1 = make_df([("S1-1", "Acme Corp", "Building 78432 Sector Five Complex", "India")])
    s3 = make_df([("S3-1", "Totally Different Trade Name", "Building 78432 Sector Five Complex", "India")])
    s2 = make_df([("S2-2", "Zephyr Bakery", "1 Nowhere Lane", "France")])

    vocab = BOW_VOCAB + ["78432"]
    embed_fn = make_bow_embed_fn(vocab)
    s1_ids, s1_emb = run.embed_records(s1, embed_fn)
    other_df = pd.concat([s2, s3], ignore_index=True)
    other_ids, other_emb = run.embed_records(other_df, embed_fn)

    candidates = run.nearest_neighbor_candidates(s1_ids, s1_emb, other_ids, other_emb, top_k=5)
    cand_ids = [cid for cid, _ in candidates["S1-1"]]
    assert cand_ids[0] == "S3-1", candidates


def test_top_k_caps_candidate_count():
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Road", "US")])
    s2_rows = [(f"S2-{i}", "Acme Corp", "12 Main Road", "US") for i in range(10)]
    s2 = make_df(s2_rows)
    s3 = make_df([])

    embed_fn = make_bow_embed_fn(BOW_VOCAB)
    s1_ids, s1_emb = run.embed_records(s1, embed_fn)
    other_df = pd.concat([s2, s3], ignore_index=True)
    other_ids, other_emb = run.embed_records(other_df, embed_fn)

    candidates = run.nearest_neighbor_candidates(s1_ids, s1_emb, other_ids, other_emb, top_k=3)
    assert len(candidates["S1-1"]) == 3, candidates


def test_empty_source1_or_other_pool_produces_empty_candidates():
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Road", "US")])
    empty = make_df([])

    embed_fn = make_bow_embed_fn(BOW_VOCAB)
    s1_ids, s1_emb = run.embed_records(s1, embed_fn)
    other_ids, other_emb = run.embed_records(empty, embed_fn)

    candidates = run.nearest_neighbor_candidates(s1_ids, s1_emb, other_ids, other_emb, top_k=5)
    assert candidates == {"S1-1": []}, candidates


def test_numpy_fallback_matches_faiss_result():
    """build_index(use_faiss=False) must find the same nearest neighbor as
    the faiss path -- exercised explicitly so the fallback (for environments
    without faiss) is verified even though faiss IS installed here."""
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Road", "US")])
    s2 = make_df([
        ("S2-1", "Acme Corporation", "12 Main Road", "US"),
        ("S2-2", "Zephyr Bakery", "1 Nowhere Lane", "France"),
        ("S2-3", "Blue Ocean Traders", "45 Harbor Road", "India"),
    ])
    s3 = make_df([])

    embed_fn = make_bow_embed_fn(BOW_VOCAB)
    s1_ids, s1_emb = run.embed_records(s1, embed_fn)
    other_df = pd.concat([s2, s3], ignore_index=True)
    other_ids, other_emb = run.embed_records(other_df, embed_fn)

    faiss_candidates = run.nearest_neighbor_candidates(
        s1_ids, s1_emb, other_ids, other_emb, top_k=3, use_faiss=True,
    )
    numpy_candidates = run.nearest_neighbor_candidates(
        s1_ids, s1_emb, other_ids, other_emb, top_k=3, use_faiss=False,
    )

    faiss_top = faiss_candidates["S1-1"][0]
    numpy_top = numpy_candidates["S1-1"][0]
    assert faiss_top[0] == numpy_top[0] == "S2-1", (faiss_candidates, numpy_candidates)
    assert abs(faiss_top[1] - numpy_top[1]) < 1e-5, (faiss_candidates, numpy_candidates)


def test_real_model_end_to_end_round_trip():
    """Full round trip with the REAL default sentence-transformers model
    (downloads/encodes successfully in this sandbox) -- confirms embed_records
    -> nearest_neighbor_candidates -> apply_threshold works with an actual
    model's output, not just the synthetic bag-of-words stand-in above."""
    s1 = make_df([
        ("S1-1", "Acme Corporation", "12 Main Road", "US"),
        ("S1-2", "Zephyr Analytics Inc", "1 Nowhere Lane", "France"),
    ])
    s2 = make_df([
        ("S2-1", "Acme Corp", "12 Main Rd", "US"),  # true near-duplicate of S1-1
        ("S2-2", "Totally Unrelated Bakery", "8 Baker Street", "France"),  # S1-2 is a singleton
    ])
    s3 = make_df([])

    embed_fn = run.make_sentence_transformer_embed_fn(run.DEFAULT_MODEL_NAME, batch_size=8)
    s1_ids, s1_emb = run.embed_records(s1, embed_fn, batch_size=8)
    other_df = pd.concat([s2, s3], ignore_index=True)
    other_ids, other_emb = run.embed_records(other_df, embed_fn, batch_size=8)

    assert s1_emb.shape[0] == 2
    assert other_emb.shape[0] == 2
    # embeddings should be (approximately) unit-norm after embed_records' L2 normalization
    assert np.allclose(np.linalg.norm(s1_emb, axis=1), 1.0, atol=1e-4)

    candidates = run.nearest_neighbor_candidates(s1_ids, s1_emb, other_ids, other_emb, top_k=2)
    assert set(candidates.keys()) == {"S1-1", "S1-2"}

    top_id, top_score = candidates["S1-1"][0]
    assert top_id == "S2-1", candidates
    assert -1.0 <= top_score <= 1.0 + 1e-6

    matches = run.apply_threshold(candidates, threshold=0.6)
    assert matches.get("S1-1") == ["S2-1"], matches


def test_streaming_embed_and_index_matches_non_chunked_path():
    """embed_and_index_streaming() (chunked, used for the real ~10.3M-record
    pool to avoid accumulating one giant embeddings array -- see its
    docstring for the OOM this fixed on a real GPU run) must return the same
    nearest neighbor as the non-chunked embed_records()+build_index() path,
    for flat, hnsw, and ivf index kinds alike.
    """
    n = 300
    dim = n + 1

    def one_hot_embed(texts):
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            num = int("".join(c for c in t.split()[1] if c.isdigit()))
            out[i, num] = 1.0
            out[i, -1] = 0.001
        return out

    rows = [
        {"entity_id": f"S2-{i}", "business_name": f"business {i} group",
         "business_address": f"addr {i}", "country": "US"}
        for i in range(n)
    ]
    df = pd.DataFrame(rows)
    query_row = pd.DataFrame([{
        "entity_id": "Q-1", "business_name": "business 42 group",
        "business_address": "addr 42", "country": "US",
    }])
    q_ids, q_emb = run.embed_records(query_row, one_hot_embed)

    ids_stream, index = run.embed_and_index_streaming(
        df, one_hot_embed, use_faiss=True, index_kind="flat", chunk_rows=77,
    )
    assert set(ids_stream) == set(df["entity_id"]), "entity id set mismatch after chunking"

    cand = run.candidates_from_prebuilt_index(q_ids, q_emb, ids_stream, index, top_k=5)
    assert cand["Q-1"][0][0] == "S2-42", cand

    other_ids2, other_emb2 = run.embed_records(df, one_hot_embed)
    index2 = run.build_index(other_emb2, use_faiss=True, index_kind="flat")
    cand2 = run.candidates_from_prebuilt_index(q_ids, q_emb, other_ids2, index2, top_k=5)
    assert cand["Q-1"][0][0] == cand2["Q-1"][0][0], (cand, cand2)

    for kind in ["hnsw", "ivf"]:
        ids_k, index_k = run.embed_and_index_streaming(
            df, one_hot_embed, use_faiss=True, index_kind=kind, chunk_rows=120, nlist=16,
        )
        assert set(ids_k) == set(df["entity_id"]), (kind, "entity id set mismatch")
        cand_k = run.candidates_from_prebuilt_index(q_ids, q_emb, ids_k, index_k, top_k=5)
        assert cand_k["Q-1"][0][0] == "S2-42", (kind, cand_k)


if __name__ == "__main__":
    test_true_match_is_top_candidate_and_kept_above_threshold()
    test_unrelated_business_is_not_a_false_positive()
    test_dba_style_match_via_shared_building_number_survives_embedding()
    test_top_k_caps_candidate_count()
    test_empty_source1_or_other_pool_produces_empty_candidates()
    test_numpy_fallback_matches_faiss_result()
    test_real_model_end_to_end_round_trip()
    test_streaming_embed_and_index_matches_non_chunked_path()
    print("all approach-3 checks passed")
