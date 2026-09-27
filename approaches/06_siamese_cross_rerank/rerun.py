"""Approach 6 fast rerun: push recall with char-trigram candidates, no retraining.

Reuses everything expensive from earlier runs -- approach 5's encoder, v2's
saved embeddings, approach 6's saved cross-encoder -- so only retrieval and
cross-encoder scoring remain. Candidates = dense IVF top-10 union char-trigram
TF-IDF top-4 (shared.char_blocking), each pair tagged with its dense and char
rank. Validation (same 100k entities approach 6 used) picks how many of each to
keep, the blend weight and the threshold; (dense 10, char 0) is exactly
approach 6, so the rerun can only pick char candidates if they help.

    python approaches/06_siamese_cross_rerank/rerun.py --dataset-root dataset \\
        --encoder-path approach5/encoder.pt --ce-path approach6/output/cross_encoder \\
        --workdir <dir with v2's train_/test_ *.npy> --output-dir output/06_rerun
"""
import argparse
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("approach06_run", Path(__file__).resolve().parent / "run.py")
a6 = importlib.util.module_from_spec(_spec)
sys.modules["approach06_run"] = a6
_spec.loader.exec_module(a6)
a5 = a6.a5

import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from shared.eval import train_val_split  # noqa: E402
from shared.submission import write_candidate_pairs, write_matching_results  # noqa: E402

_log = a5._log
DENSE_K = 10
CHAR_K = 4
MIXES = [(10, 0), (10, 2), (10, 3), (10, 4), (8, 2), (8, 3), (8, 4), (6, 4)]


def candidates(enc, tok, s1, other, workdir, tag, mask, args):
    """Dense top-10 (IVF, fwd + rev) union char-trigram top-4, with each pair's
    dense rank and char rank (99 = not found by that source) and its cosine."""
    v1 = a5.encode_to_memmap(enc, tok, a5.joint_texts(s1), Path(workdir) / f"{tag}_s1.npy", reuse=True)
    vo = a5.encode_to_memmap(enc, tok, a5.joint_texts(other), Path(workdir) / f"{tag}_other.npy", reuse=True)
    enc.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    s, o, sim = a5.retrieve(v1, vo, a5._country(s1), a5._country(other), DENSE_K, args.k_rev, args.nprobe, mask,
                            metric=args.metric, cells_per_sqrt=args.cells_per_sqrt)
    s, o, sim = a5.top_k_union(s, o, sim, DENSE_K)
    dense = pd.DataFrame({"s": s, "o": o, "sim": sim, "drank": a5._rank_within(s)})
    rows = np.arange(len(s1)) if mask is None else np.flatnonzero(mask)
    cs, co = a5.char_pairs(s1, other, rows, CHAR_K)  # each S1's list stays contiguous and best-first
    char = pd.DataFrame({"s": cs, "o": co, "crank": a5._rank_within(cs) if len(cs) else np.zeros(0, int)})
    u = dense.merge(char, on=["s", "o"], how="outer")
    u["drank"] = u["drank"].fillna(99).astype(np.int16)
    u["crank"] = u["crank"].fillna(99).astype(np.int16)
    miss = u["sim"].isna().to_numpy()
    sim = u["sim"].to_numpy(np.float32, na_value=0.0)
    sim[miss] = a5.pair_cosine(v1, vo, u["s"].to_numpy()[miss], u["o"].to_numpy()[miss])
    u["sim"] = sim
    u = u.sort_values("s", kind="stable")
    _log(f"{tag}: {len(dense)} dense + {len(char)} char pairs -> {len(u)} union ({int(miss.sum())} char-only)")
    return (u["s"].to_numpy(np.int32), u["o"].to_numpy(np.int32), u["sim"].to_numpy(np.float32),
            u["drank"].to_numpy(), u["crank"].to_numpy())


def load_cross_encoder(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(a5._device())
    return model.eval(), tok


def validate(args, enc, tok, ce, ce_tok):
    s1, other, gt = a5._load(args.dataset_root, "train")
    s1_pos, other_pos = pd.Index(s1["entity_id"]), pd.Index(other["entity_id"])
    train_ids, val_ids = train_val_split(gt)
    rng = np.random.default_rng(0)  # same draws as approach 6's validate(): train sample first, then val
    rng.choice(np.array(train_ids, dtype=object), min(args.n_train, len(train_ids)), replace=False)
    val_s = set(rng.choice(np.array(val_ids, dtype=object), min(args.n_val, len(val_ids)), replace=False))
    in_val = s1["entity_id"].isin(val_s).to_numpy()

    s, o, sim, dr, cr = candidates(enc, tok, s1, other, args.workdir, "train", in_val, args)
    ts, to = a6._true_pairs(gt, val_s, s1_pos, other_pos)
    mx = len(other)
    hit = np.isin(s.astype(np.int64) * mx + o, ts * mx + to)
    p = a6.score_cross_encoder(ce, ce_tok, a6.record_texts(s1)[s], a6.record_texts(other)[o])

    val_idx = np.flatnonzero(in_val)
    to_local = np.full(len(s1), -1, np.int64)
    to_local[val_idx] = np.arange(len(val_idx))
    ls, true_s1, n_val = to_local[s], to_local[ts], len(val_idx)
    reach = np.bincount(true_s1, minlength=n_val)

    best = {"f05": -1.0}
    for kd, nc in MIXES:
        m = (dr < kd) | (cr < nc)
        found = np.bincount(ls[m & hit], minlength=n_val)
        avg = m.sum() / n_val
        _log(f"mix dense={kd} char={nc}: {avg:.2f} cands/entity, pair recall {found.sum() / max(reach.sum(), 1):.4f}, "
             f"entities fully reachable {np.mean(found == reach):.4f}")
        if avg > args.max_avg_cands:
            continue
        for w in np.round(np.arange(0.5, 1.001, 0.1), 1):
            score = w * p[m] + (1 - w) * sim[m]
            ex = a5.exclusive_mask(ls[m], o[m], score)
            for t in np.round(np.arange(0.60, 0.93, 0.01), 2):
                keep = ex & (score >= t)
                f = a5.macro_f05(ls[m][keep], o[m][keep], true_s1, to, n_val, hit=hit[m][keep])
                if f > best["f05"]:
                    best = {"f05": f, "dense_k": kd, "char_k": nc, "w_ce": float(w), "threshold": float(t),
                            "avg_cands": float(avg)}
        _log(f"mix dense={kd} char={nc} done, best so far {best}")
    return best


def predict(args, enc, tok, ce, ce_tok, params):
    s1, other, _ = a5._load(args.dataset_root, args.split)
    s, o, sim, dr, cr = candidates(enc, tok, s1, other, args.workdir, args.split, None, args)
    m = (dr < params["dense_k"]) | (cr < params["char_k"])
    s, o, sim = s[m], o[m], sim[m]
    _log(f"test: scoring {len(s)} pairs ({len(s) / len(s1):.2f} per entity)")
    p = a6.score_cross_encoder(ce, ce_tok, a6.record_texts(s1)[s], a6.record_texts(other)[o])
    score = params["w_ce"] * p + (1 - params["w_ce"]) * sim
    keep = a5.exclusive_mask(s, o, score) & (score >= params["threshold"])

    s1_ids, other_ids = s1["entity_id"].to_numpy(), other["entity_id"].to_numpy()

    def to_map(ss, oo):
        return pd.DataFrame({"s": s1_ids[ss], "o": other_ids[oo]}).groupby("s", sort=False)["o"].agg(list).to_dict()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_s1 = list(s1_ids)
    write_candidate_pairs(out / "candidate_pairs.tsv", to_map(s, o), all_s1)
    matches = to_map(s[keep], o[keep])
    write_matching_results(out / "matching_results.tsv", matches, all_s1)
    _log(f"{len(matches)}/{len(all_s1)} S1 entities matched; wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/06_rerun")
    ap.add_argument("--workdir", required=True, help="dir holding {train,test}_{s1,other}.npy (encoded if missing)")
    ap.add_argument("--encoder-path", required=True)
    ap.add_argument("--ce-path", required=True, help="approach 6's saved cross_encoder dir")
    ap.add_argument("--n-train", type=int, default=120_000, help="only to reproduce approach 6's val sample")
    ap.add_argument("--n-val", type=int, default=60_000)
    ap.add_argument("--max-avg-cands", type=float, default=11.0, help="keeps test cross-encoder scoring inside the time budget")
    ap.add_argument("--k-rev", type=int, default=2)
    ap.add_argument("--nprobe", type=int, default=32)
    ap.add_argument("--metric", default="ip", choices=["ip", "l2"])
    ap.add_argument("--cells-per-sqrt", type=float, default=4)
    args = ap.parse_args()
    Path(args.workdir).mkdir(parents=True, exist_ok=True)  # embeddings get encoded here if none are saved

    enc, tok = a5.load_encoder(a5.DEFAULT_MODEL, a5.EMB_DIM, args.encoder_path)
    enc.eval()
    ce, ce_tok = load_cross_encoder(args.ce_path)
    params = validate(args, enc, tok, ce, ce_tok)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(params, indent=2))
    _log(f"chosen: {params}")
    predict(args, enc, tok, ce, ce_tok, params)


if __name__ == "__main__":
    main()
