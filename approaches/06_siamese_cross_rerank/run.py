"""Approach 6: approach 5's siamese retrieval + a multilingual cross-encoder reranker.

Stage 1 (siamese, from approach 5): the fine-tuned multilingual BERT
bi-encoder (same weights both sides) embeds `name | address`; per country, a
FAISS IVF index returns each S1's top-K records plus each record's top S1s.
The encoder is loaded from approach 5's saved encoder.pt -- no retraining.

Stage 2 (cross-encoder, the approach 4 idea): distilbert-base-multilingual-cased
(Apache-2.0, 134M) reads both records together and scores the pair. Unlike
approach 4 it is multilingual (native-script S2 names, French test rows) and
it is trained on stage 1's own top-K for train entities, i.e. the exact hard
negatives it has to separate at test time.

Final score = w_ce * P(match) + w_cos * cosine + w_jw * address Jaro-Winkler;
K, weights and threshold are grid-searched on held-out train entities, then
each S2/S3 record is kept only under its best-scoring S1.

One command does validation then test, so both models stay in memory:

    python approaches/06_siamese_cross_rerank/run.py --dataset-root dataset \\
        --encoder-path approach5/encoder.pt --output-dir output/06_siamese_cross_rerank
"""
import argparse
import gc
import importlib.util
import itertools
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

A5_PATH = Path(__file__).resolve().parents[1] / "05_embedding_ivf_jw" / "run.py"
_spec = importlib.util.spec_from_file_location("approach05_run", A5_PATH)
a5 = importlib.util.module_from_spec(_spec)
sys.modules["approach05_run"] = a5
_spec.loader.exec_module(a5)

import torch  # noqa: E402  (after a5, which sets the macOS libomp workaround first)
from transformers import (  # noqa: E402
    AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup,
)

from shared.data_loader import load_split  # noqa: E402
from shared.eval import train_val_split  # noqa: E402
from shared.submission import write_candidate_pairs, write_matching_results  # noqa: E402

_log = a5._log
CE_MODEL = "distilbert-base-multilingual-cased"
CE_MAX_LEN = 96
K_MAX = 10
K_GRID = (5, 8, 10)


# ------------------------------------------------------------ cross-encoder

def record_texts(df: pd.DataFrame) -> np.ndarray:
    s = (df["business_name"] + " | " + df["business_address"] + " | " + df["country"]).str.lower()
    return s.str.replace(r"\s+", " ", regex=True).str.strip().to_numpy(object)


def train_cross_encoder(ta, tb, labels, model_name=CE_MODEL, epochs=1, batch_size=64, lr=3e-5):
    """Fine-tune a sequence-pair classifier (fp16 on CUDA, batch tokenization, dynamic padding)."""
    device = a5._device()
    use_amp = device.type == "cuda"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    n = len(labels)
    steps = max(n // batch_size, 1) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(0)
    model.train()
    step = 0
    for epoch in range(epochs):
        perm, total = rng.permutation(n), 0.0
        batches = [perm[s:s + batch_size] for s in range(0, n - batch_size + 1, batch_size)] or [perm]

        def tokenize(idx):
            t = tok(list(ta[idx]), list(tb[idx]), truncation=True, padding=True,
                    max_length=CE_MAX_LEN, return_tensors="pt")
            t["labels"] = torch.as_tensor(labels[idx], dtype=torch.long)
            return t

        with ThreadPoolExecutor(2) as pool:
            pending = [pool.submit(tokenize, b) for b in batches[:3]]
            for j in range(len(batches)):
                batch = pending.pop(0).result()
                if j + 3 < len(batches):
                    pending.append(pool.submit(tokenize, batches[j + 3]))
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = model(**batch).loss
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item()
                step += 1
                if step % 2000 == 0:
                    _log(f"cross-encoder step {step}/{steps} loss={total / (j + 1):.4f}")
        _log(f"cross-encoder epoch {epoch + 1}/{epochs} avg loss={total / len(batches):.4f}")
    model.eval()
    return model, tok


def score_cross_encoder(model, tok, ta, tb, batch_size=512, prefetch=3):
    """P(match) per pair; length-sorted batches, background tokenization, fp16, all GPUs."""
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    runner = torch.nn.DataParallel(model) if device.type == "cuda" and torch.cuda.device_count() > 1 else model
    order = np.argsort(np.fromiter((len(a) + len(b) for a, b in zip(ta, tb)), np.int64, len(ta)), kind="stable")
    batches = [order[s:s + batch_size] for s in range(0, len(order), batch_size)]
    probs = np.empty(len(ta), np.float32)

    def tokenize(idx):
        return tok(list(ta[idx]), list(tb[idx]), truncation=True, padding=True,
                   max_length=CE_MAX_LEN, return_tensors="pt")

    report = max(len(batches) // 10, 1)
    with ThreadPoolExecutor(2) as pool, torch.inference_mode(), \
            torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        pending = [pool.submit(tokenize, b) for b in batches[:prefetch]]
        for j, idx in enumerate(batches):
            t = pending.pop(0).result()
            if j + prefetch < len(batches):
                pending.append(pool.submit(tokenize, batches[j + prefetch]))
            logits = runner(input_ids=t["input_ids"].to(device, non_blocking=True),
                            attention_mask=t["attention_mask"].to(device, non_blocking=True)).logits
            probs[idx] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
            if (j + 1) % report == 0:
                _log(f"cross-encoder scored {min((j + 1) * batch_size, len(order))}/{len(order)} pairs")
    return probs


# ------------------------------------------------------------------ stages

def _retrieve(enc, tok, s1, other, workdir, tag, k, k_rev, nprobe, s1_query_mask=None):
    v1 = a5.encode_to_memmap(enc, tok, a5.joint_texts(s1), Path(workdir) / f"{tag}_s1.npy")
    vo = a5.encode_to_memmap(enc, tok, a5.joint_texts(other), Path(workdir) / f"{tag}_other.npy")
    s, o, sim = a5.retrieve(v1, vo, a5._country(s1), a5._country(other), k, k_rev, nprobe, s1_query_mask)
    del v1, vo
    gc.collect()
    s, o, sim = a5.top_k_union(s, o, sim, k)
    _log(f"{tag}: {len(s)} candidate pairs")
    return s, o, sim


def _true_pairs(gt, ids, s1_pos, other_pos):
    t = gt[gt["source1_entity_id"].isin(ids) & (gt["matched_entity_ids"] != "")]
    t = t.assign(m=t["matched_entity_ids"].str.split(",")).explode("m")
    ts, to = s1_pos.get_indexer(t["source1_entity_id"]), other_pos.get_indexer(t["m"])
    ok = (ts >= 0) & (to >= 0)
    return ts[ok].astype(np.int64), to[ok].astype(np.int64)


def validate(args, enc, tok):
    """Train the cross-encoder on stage-1 hard negatives, then grid-search K / blend / threshold."""
    s1, other, gt = a5._load(args.dataset_root, "train")
    s1_pos, other_pos = pd.Index(s1["entity_id"]), pd.Index(other["entity_id"])
    train_ids, val_ids = train_val_split(gt)
    rng = np.random.default_rng(0)
    train_s = set(rng.choice(np.array(train_ids, dtype=object), min(args.n_train, len(train_ids)), replace=False))
    val_s = set(rng.choice(np.array(val_ids, dtype=object), min(args.n_val, len(val_ids)), replace=False))
    in_train = s1["entity_id"].isin(train_s).to_numpy()
    in_val = s1["entity_id"].isin(val_s).to_numpy()

    s, o, sim = _retrieve(enc, tok, s1, other, args.workdir, "train", K_MAX, args.k_rev, args.nprobe, in_train | in_val)
    shutil.rmtree(args.workdir, ignore_errors=True)
    Path(args.workdir).mkdir(parents=True, exist_ok=True)
    mx = len(other)
    ts, to = _true_pairs(gt, train_s | val_s, s1_pos, other_pos)
    hit = np.isin(s.astype(np.int64) * mx + o, ts * mx + to)

    # cross-encoder training data: stage-1 candidates of train entities + any true pair stage 1 missed
    t1, t2 = record_texts(s1), record_texts(other)
    tr = in_train[s]
    miss = np.setdiff1d(ts * mx + to, s.astype(np.int64) * mx + o)
    miss = miss[in_train[miss // mx]]
    a_idx = np.concatenate([s[tr], miss // mx]).astype(np.int64)
    b_idx = np.concatenate([o[tr], miss % mx]).astype(np.int64)
    labels = np.concatenate([hit[tr], np.ones(len(miss), bool)]).astype(np.int64)
    _log(f"cross-encoder training pairs: {len(labels)} ({labels.mean():.3f} positive)")
    ce, ce_tok = train_cross_encoder(t1[a_idx], t2[b_idx], labels, args.ce_model,
                                     epochs=args.ce_epochs, batch_size=args.ce_batch_size, lr=args.ce_lr)

    # score validation candidates
    va = in_val[s]
    s, o, sim, hit = s[va], o[va], sim[va], hit[va]
    p = score_cross_encoder(ce, ce_tok, t1[s], t2[o])
    _, jwa = a5.jw_features(s1, other, s, o)
    val_idx = np.flatnonzero(in_val)
    to_local = np.full(len(s1), -1, np.int64)
    to_local[val_idx] = np.arange(len(val_idx))
    ls = to_local[s]
    vt = in_val[ts]
    true_s1, true_other = to_local[ts[vt]], to[vt]
    n_val = len(val_idx)
    rank = a5._rank_within(s)
    _log(f"validation: {n_val} entities, {len(s)} candidate pairs")

    best = {"f05": -1.0}
    weights = [(round(a, 1), round(b, 1), round(1 - a - b, 1))
               for a, b in itertools.product(np.arange(0, 1.01, 0.1), repeat=2) if a + b <= 1.0 + 1e-9]
    for k in K_GRID:
        m = rank < k
        reach = np.bincount(true_s1, minlength=n_val)
        found = np.bincount(ls[m & hit], minlength=n_val)
        _log(f"K={k}: pair recall {found.sum() / max(reach.sum(), 1):.4f}, "
             f"entities fully reachable {np.mean(found == reach):.4f}")
        for w_ce, w_cos, w_jw in weights:
            score = w_ce * p[m] + w_cos * sim[m] + w_jw * jwa[m]
            ex = a5.exclusive_mask(ls[m], o[m], score)
            for t in a5.THRESHOLDS:
                keep = ex & (score >= t)
                f = a5.macro_f05(ls[m][keep], o[m][keep], true_s1, true_other, n_val, hit=hit[m][keep])
                if f > best["f05"]:
                    best = {"f05": f, "K": int(k), "w_ce": w_ce, "w_cos": w_cos, "w_jw": w_jw, "threshold": float(t)}
        _log(f"grid K={k} done, best so far {best}")

    # report the sweep at the best K / weights so the curve is visible
    m = rank < best["K"]
    score = best["w_ce"] * p[m] + best["w_cos"] * sim[m] + best["w_jw"] * jwa[m]
    ex = a5.exclusive_mask(ls[m], o[m], score)
    for t in a5.THRESHOLDS:
        keep = score >= t
        plain = a5.macro_f05(ls[m][keep], o[m][keep], true_s1, true_other, n_val, hit=hit[m][keep])
        keep &= ex
        excl = a5.macro_f05(ls[m][keep], o[m][keep], true_s1, true_other, n_val, hit=hit[m][keep])
        print(f"threshold={t:.2f}  macro F_0.5={plain:.4f}  exclusive={excl:.4f}", flush=True)
    _log(f"best: {best}")
    return ce, ce_tok, best


def predict_test(args, enc, tok, ce, ce_tok, params):
    s1, other, _ = a5._load(args.dataset_root, args.split)
    s, o, sim = _retrieve(enc, tok, s1, other, args.workdir, args.split, params["K"], args.k_rev, args.nprobe)
    enc.cpu()
    torch.cuda.empty_cache()
    t1, t2 = record_texts(s1), record_texts(other)
    score = params["w_cos"] * sim
    if params["w_ce"] > 0:
        score = score + params["w_ce"] * score_cross_encoder(ce, ce_tok, t1[s], t2[o])
    if params["w_jw"] > 0:
        score = score + params["w_jw"] * a5.jw_features(s1, other, s, o)[1]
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
    _log(f"{len(matches)}/{len(all_s1)} S1 entities matched; {len(s) / len(all_s1):.2f} candidates each; wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/06_siamese_cross_rerank")
    ap.add_argument("--workdir", default="/tmp/approach6")
    ap.add_argument("--encoder-path", required=True, help="approach 5's fine-tuned encoder.pt")
    ap.add_argument("--encoder-model", default=a5.DEFAULT_MODEL)
    ap.add_argument("--encoder-dim", type=int, default=a5.EMB_DIM)
    ap.add_argument("--ce-model", default=CE_MODEL)
    ap.add_argument("--ce-epochs", type=int, default=1)
    ap.add_argument("--ce-batch-size", type=int, default=128)
    ap.add_argument("--ce-lr", type=float, default=4e-5)
    ap.add_argument("--n-train", type=int, default=120_000, help="train-split S1 entities whose candidates train the cross-encoder")
    ap.add_argument("--n-val", type=int, default=100_000, help="held-out S1 entities used for the grid search")
    ap.add_argument("--k-rev", type=int, default=2)
    ap.add_argument("--nprobe", type=int, default=32)
    args = ap.parse_args()
    Path(args.workdir).mkdir(parents=True, exist_ok=True)

    enc, tok = a5.load_encoder(args.encoder_model, args.encoder_dim, args.encoder_path)
    enc.eval()
    ce, ce_tok, params = validate(args, enc, tok)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps({**params, "ce_model": args.ce_model}, indent=2))
    ce.save_pretrained(out / "cross_encoder")
    ce_tok.save_pretrained(out / "cross_encoder")
    gc.collect()
    predict_test(args, enc, tok, ce, ce_tok, params)


if __name__ == "__main__":
    main()
