"""Tests for approach 5. Run from the repo root:

    python approaches/05_embedding_ivf_jw/test_run.py
"""
import importlib.util
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_PATH = Path(__file__).resolve().parent / "run.py"
spec = importlib.util.spec_from_file_location("approach05_run", MODULE_PATH)
run = importlib.util.module_from_spec(spec)
sys.modules["approach05_run"] = run
spec.loader.exec_module(run)

from shared.eval import macro_f_beta  # noqa: E402
from shared.submission import exclusive_assignment  # noqa: E402


def _random_pairs(rng, n_s1=40, n_other=60, n_pairs=200):
    s1 = rng.integers(0, n_s1, n_pairs).astype(np.int32)
    other = rng.integers(0, n_other, n_pairs).astype(np.int32)
    score = rng.random(n_pairs).astype(np.float32)
    return s1, other, score


def test_top_k_union_dedupes_and_caps():
    s1 = np.array([0, 0, 0, 0, 1, 1], dtype=np.int32)
    other = np.array([5, 6, 5, 7, 5, 8], dtype=np.int32)
    sim = np.array([0.9, 0.8, 0.95, 0.1, 0.5, 0.6], dtype=np.float32)
    s, o, m = run.top_k_union(s1, other, sim, k=2)
    got = sorted(zip(s.tolist(), o.tolist()))
    assert got == [(0, 5), (0, 6), (1, 5), (1, 8)], got
    # duplicate (0,5) keeps its best similarity
    assert np.isclose(m[(s == 0) & (o == 5)][0], 0.95)


def test_exclusive_mask_matches_shared_exclusive_assignment():
    rng = np.random.default_rng(0)
    s1, other, score = _random_pairs(rng)
    s1, other, score = run.top_k_union(s1, other, score, k=100)  # unique pairs, like real candidates
    keep = run.exclusive_mask(s1, other, score)
    scored = {}
    for a, b, c in zip(s1.tolist(), other.tolist(), score.tolist()):
        scored.setdefault(str(a), []).append((str(b), c))
    expected = {(a, b) for a, pairs in exclusive_assignment(scored).items() for b, _ in pairs}
    got = {(str(a), str(b)) for a, b in zip(s1[keep].tolist(), other[keep].tolist())}
    assert got == expected


def test_macro_f05_matches_shared_metric():
    rng = np.random.default_rng(1)
    eval_s1 = np.arange(30, dtype=np.int32)
    true_s1, true_other, _ = _random_pairs(rng, n_s1=20, n_other=50, n_pairs=60)  # s1 20..29 are singletons
    true_s1, true_other, _ = run.top_k_union(true_s1, true_other, np.ones(len(true_s1), np.float32), k=100)
    pred_s1, pred_other, _ = _random_pairs(rng, n_s1=30, n_other=50, n_pairs=80)
    pred_s1, pred_other, _ = run.top_k_union(pred_s1, pred_other, np.ones(len(pred_s1), np.float32), k=100)
    # make some predictions correct
    pred_s1 = np.concatenate([pred_s1, true_s1[:30]])
    pred_other = np.concatenate([pred_other, true_other[:30]])
    pred_s1, pred_other, _ = run.top_k_union(pred_s1, pred_other, np.ones(len(pred_s1), np.float32), k=100)

    truth = {str(i): set() for i in eval_s1.tolist()}
    for a, b in zip(true_s1.tolist(), true_other.tolist()):
        truth[str(a)].add(str(b))
    preds = {}
    for a, b in zip(pred_s1.tolist(), pred_other.tolist()):
        preds.setdefault(str(a), set()).add(str(b))
    expected = macro_f_beta(preds, truth)
    got = run.macro_f05(pred_s1, pred_other, true_s1, true_other, n_s1=30)
    assert abs(got - expected) < 1e-9, (got, expected)


def test_ivf_search_finds_planted_neighbours_and_reverse_direction():
    rng = np.random.default_rng(2)
    base = rng.standard_normal((3000, 16)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    queries = base[[10, 500, 2999]] + 0.01 * rng.standard_normal((3, 16)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    _, idx = run.ivf_search(base, queries, k=3, nprobe=8, flat_below=100)  # force the IVF path
    assert idx[:, 0].tolist() == [10, 500, 2999], idx

    # retrieve(): fwd + rev union, only within the same country
    s1_vecs, other_vecs = base[:50], base[:50].copy()
    s1_country = np.array(["us"] * 25 + ["in"] * 25)
    other_country = np.array(["us"] * 25 + ["fr"] * 25)
    s, o, _ = run.retrieve(s1_vecs, other_vecs, s1_country, other_country, k_fwd=2, k_rev=1, nprobe=4)
    pairs = set(zip(s.tolist(), o.tolist()))
    assert all((i, i) in pairs for i in range(25))
    assert all(s1_country[a] == other_country[b] for a, b in pairs)
    assert not any(a >= 25 for a in s.tolist())  # "in" S1s have no "in" records -> no candidates


def test_jw_features_transliterate_native_script():
    s1 = pd.DataFrame({"business_name": ["Sky Software LLP"], "business_address": ["F-2, Nashik"]})
    other = pd.DataFrame({"business_name": ["स्काई सॉफ्टवेयर एलएलपी", "Totally Unrelated Co"],
                          "business_address": ["F-2, NASHIK", "99 Elm St"]})
    names, addrs = run.jw_features(s1, other, np.array([0, 0]), np.array([0, 1]))
    assert names[0] > names[1] and addrs[0] > addrs[1], (names, addrs)


def test_encoder_finetune_and_encode_to_memmap():
    import torch
    torch.manual_seed(0)
    enc, tok = run.load_encoder("bert-base-uncased", dim=32)
    a = ["acme corp | 12 main rd", "zephyr bakery | 9 elm st", "blue ocean traders | 45 harbor road",
         "red mountain logistics | 12 hilltop avenue"]
    b = ["acme corporation | 12 main road", "zephyr bakes | 9 elm street", "blue ocean trading | 45 harbour rd",
         "red mtn logistics | 12 hilltop ave"]
    run.finetune(enc, tok, a * 4, b * 4, epochs=3, batch_size=4, lr=5e-5)
    with tempfile.TemporaryDirectory() as tmp:
        va = run.encode_to_memmap(enc, tok, a, Path(tmp) / "a.f16", batch_size=2)
        vb = run.encode_to_memmap(enc, tok, b, Path(tmp) / "b.f16", batch_size=2)
        va, vb = np.asarray(va, np.float32), np.asarray(vb, np.float32)
    assert np.allclose(np.linalg.norm(va, axis=1), 1, atol=1e-2)
    sims = va @ vb.T
    assert (sims.argmax(axis=1) == np.arange(4)).all(), sims


if __name__ == "__main__":
    test_top_k_union_dedupes_and_caps()
    test_exclusive_mask_matches_shared_exclusive_assignment()
    test_macro_f05_matches_shared_metric()
    test_ivf_search_finds_planted_neighbours_and_reverse_direction()
    test_jw_features_transliterate_native_script()
    test_encoder_finetune_and_encode_to_memmap()
    print("all approach-5 checks passed")
