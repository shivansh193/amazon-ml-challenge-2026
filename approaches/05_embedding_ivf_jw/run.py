"""Approach 5: country blocking + fine-tuned multilingual BERT joint embeddings
+ FAISS IVF candidate retrieval + Jaro-Winkler matching.

1. Blocking key chosen by frequency: across 14.7k sampled true pairs, country
   agrees 100% of the time (address tokens 95%, first name token 74%, "city"
   53%, ZIP 5%), so country is the only hard block that loses nothing.
2. Instead of Soundex, `name | address` is embedded as one string by
   bert-base-multilingual-cased (Apache-2.0, 178M) + mean pooling + a trained
   256-d projection, fine-tuned with in-batch negatives on train pairs.
   Multilingual because ~10% of S2 names are Devanagari/Gujarati/Malayalam and
   test adds France.
3. Per country, a FAISS IVF (fp16 scalar quantizer, inner product) index
   extracts candidates in both directions: each S1 -> top-k S2/S3, and each
   S2/S3 -> top-m S1 (every record belongs to at most one S1, so the reverse
   direction is a strong recall net). Union, capped at K per S1 by cosine.
4. Jaro-Winkler on ASCII-transliterated (anyascii) name and address, blended
   with the cosine; weights, threshold and K are grid-searched on validation.
   Each S2/S3 record is kept only under its best-scoring S1.

Memory: embeddings live on disk as fp16 .npy memmaps, one country is searched
at a time, and every candidate structure is a flat numpy array.

    python approaches/05_embedding_ivf_jw/run.py --local-validate --output-dir output/05_embedding_ivf_jw
    python approaches/05_embedding_ivf_jw/run.py --split test --output-dir output/05_embedding_ivf_jw \\
        --encoder-path output/05_embedding_ivf_jw/encoder.pt --params output/05_embedding_ivf_jw/params.json
"""
import argparse
import gc
import itertools
import json
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if sys.platform == "darwin":  # pip faiss + torch both bundle libomp on macOS
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from anyascii import anyascii  # noqa: E402
from rapidfuzz.distance import JaroWinkler  # noqa: E402
from rapidfuzz.process import cpdist  # noqa: E402
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.data_loader import load_split  # noqa: E402
from shared.eval import train_val_split  # noqa: E402
from shared.submission import write_candidate_pairs, write_matching_results  # noqa: E402
from shared.text_utils import normalize_address_series, normalize_name_series  # noqa: E402

DEFAULT_MODEL = "bert-base-multilingual-cased"
EMB_DIM = 256
MAX_LEN = 64
K_GRID = (3, 5, 8, 10, 15)  # 15 only exists when the char-trigram union adds candidates
K_DENSE = 10  # dense (IVF) candidates per S1 before the optional char-trigram union
THRESHOLDS = np.round(np.arange(0.40, 0.99, 0.02), 2)  # coarse pass; refined in 0.005 steps around the best
# k-means sample per IVF list: 256 is faiss's own cap per centroid (it subsamples above that).
# Capped in points too: with 16*sqrt(n) cells the US pool would otherwise train on all 6.2M
# vectors as float32 (+6.3GB RAM on a run that already peaked at 22.4GB of Kaggle's ~30GB).
IVF_POINTS_PER_LIST = 256
IVF_MAX_TRAIN_POINTS = 3_000_000

_T0 = time.time()


def _log(msg: str) -> None:
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
    print(f"[{time.time() - _T0:6.0f}s peak_rss={rss_gb:.1f}GB] {msg}", flush=True)


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------- arrays

def top_k_union(s1, other, sim, k):
    """Dedupe (s1, other) pairs keeping the best sim, then keep the top-k per
    s1 by sim (ties -> lower other index). Output is sorted by s1, then sim desc."""
    if len(s1) == 0:
        return s1, other, sim
    order = np.lexsort((other, -sim, s1))
    s1, other, sim = s1[order], other[order], sim[order]
    key = s1.astype(np.int64) * (int(other.max()) + 1) + other
    _, first = np.unique(key, return_index=True)
    first.sort()
    s1, other, sim = s1[first], other[first], sim[first]
    rank = _rank_within(s1)
    keep = rank < k
    return s1[keep], other[keep], sim[keep]


def _rank_within(sorted_groups):
    """0-based position of each element inside its run of equal values."""
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_groups)) + 1]
    return np.arange(len(sorted_groups)) - np.repeat(starts, np.diff(np.r_[starts, len(sorted_groups)]))


def exclusive_mask(s1, other, score):
    """True where the pair is the best-scoring S1 for that S2/S3 record
    (every matched record belongs to exactly one S1 in train)."""
    keep = np.zeros(len(s1), dtype=bool)
    if len(s1):
        order = np.lexsort((s1, -score))
        _, first = np.unique(other[order], return_index=True)
        keep[order[first]] = True
    return keep


def macro_f05(pred_s1, pred_other, true_s1, true_other, n_s1, hit=None):
    """Vectorized shared.eval.macro_f_beta (beta=0.5) over S1 indices 0..n_s1-1.
    Pass `hit` (bool per predicted pair: is it a true match) to skip the isin."""
    if hit is None:
        m = int(max(pred_other.max(initial=0), true_other.max(initial=0))) + 1
        hit = np.isin(pred_s1.astype(np.int64) * m + pred_other, true_s1.astype(np.int64) * m + true_other)
    npred = np.bincount(pred_s1, minlength=n_s1)
    ntrue = np.bincount(true_s1, minlength=n_s1)
    tp = np.bincount(pred_s1[hit], minlength=n_s1)
    p = tp / np.maximum(npred, 1)
    r = tp / np.maximum(ntrue, 1)
    f = np.where(tp > 0, 1.25 * p * r / np.maximum(0.25 * p + r, 1e-12), 0.0)
    f = np.where(ntrue == 0, (npred == 0).astype(float), f)
    return float(f.mean())


def f_per_entity(pred_s1, hit, ntrue, n_s1):
    """Per-entity F_0.5 / precision / recall (same rules as shared.eval) for a set of predicted pairs."""
    npred = np.bincount(pred_s1, minlength=n_s1)
    tp = np.bincount(pred_s1[hit], minlength=n_s1)
    p = tp / np.maximum(npred, 1)
    r = tp / np.maximum(ntrue, 1)
    f = np.where(tp > 0, 1.25 * p * r / np.maximum(0.25 * p + r, 1e-12), 0.0)
    f = np.where(ntrue == 0, (npred == 0).astype(float), f)
    return f, p, r, npred, tp


def entity_max(sorted_s1, score):
    """Max score of each pair's S1 entity (pairs grouped by S1, as top_k_union returns them)."""
    if len(score) == 0:
        return score
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_s1)) + 1]
    return np.repeat(np.maximum.reduceat(score, starts), np.diff(np.r_[starts, len(score)]))


def gate(score, top, country, thresholds, default_t, margin):
    """Keep pairs above their country's threshold and within `margin` of the entity's best score."""
    t = np.full(len(score), default_t, np.float32)
    for c, tc in thresholds.items():
        t[country == c] = tc
    return (score >= t) & (score >= top - margin)


def diagnose(label, ls, keep, hit, ntrue, n_val, val_country, retrieved_true, n_true_pairs, fp_owned):
    """Print where F_0.5 is lost: precision vs recall, by group, and why pairs were missed / wrong."""
    f, p, r, npred, tp = f_per_entity(ls[keep], hit[keep], ntrue, n_val)
    has_pred, has_true = npred > 0, ntrue > 0
    _log(f"[diag {label}] macro F_0.5={f.mean():.4f}  macro precision={p[has_pred].mean():.4f} "
         f"(over {has_pred.mean():.1%} entities with predictions)  macro recall={r[has_true].mean():.4f}")
    single = ntrue == 0
    _log(f"[diag {label}] singletons: {single.sum()} ({single.mean():.1%}), predicted empty "
         f"{(npred[single] == 0).mean():.1%}; entities with matches but no prediction {((npred == 0) & has_true).mean():.1%}")
    for b in range(7):
        m = (ntrue == b) if b < 6 else (ntrue >= 6)
        if m.any():
            _log(f"[diag {label}] true matches={b if b < 6 else '6+'}: {m.sum()} entities, F={f[m].mean():.4f} "
                 f"P={p[m & has_pred].mean() if (m & has_pred).any() else float('nan'):.4f} "
                 f"R={r[m & has_true].mean() if (m & has_true).any() else float('nan'):.4f}")
    for c in np.unique(val_country):
        m = val_country == c
        _log(f"[diag {label}] country={c}: {m.sum()} entities, F={f[m].mean():.4f}")
    fn_kept = int(tp.sum())
    fp = keep & ~hit
    _log(f"[diag {label}] true pairs {n_true_pairs}: never retrieved {n_true_pairs - retrieved_true} "
         f"({1 - retrieved_true / max(n_true_pairs, 1):.1%}), retrieved but dropped {retrieved_true - fn_kept} "
         f"({(retrieved_true - fn_kept) / max(n_true_pairs, 1):.1%}), kept {fn_kept}")
    _log(f"[diag {label}] false positives {int(fp.sum())}: record belongs to another S1 {int((fp & fp_owned).sum())}, "
         f"record matches no S1 {int((fp & ~fp_owned).sum())}")
    return f.mean()


# ------------------------------------------------------------- embeddings

class JointEncoder(torch.nn.Module):
    """BERT -> masked mean pool -> linear projection -> L2 normalise."""

    def __init__(self, base: str, dim: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(base)
        self.proj = torch.nn.Linear(self.bert.config.hidden_size, dim)

    def forward(self, input_ids, attention_mask):
        h = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize(self.proj(pooled).float(), dim=-1)


def load_encoder(base: str = DEFAULT_MODEL, dim: int = EMB_DIM, path=None):
    tok = AutoTokenizer.from_pretrained(base)
    enc = JointEncoder(base, dim)
    if path:
        enc.load_state_dict(torch.load(path, map_location="cpu"))
    return enc.to(_device()), tok


def joint_texts(df: pd.DataFrame) -> list[str]:
    s = (df["business_name"] + " | " + df["business_address"]).str.lower()
    return s.str.replace(r"\s+", " ", regex=True).str.strip().tolist()


def _tok(tok, texts, device):
    t = tok(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    return t["input_ids"].to(device), t["attention_mask"].to(device)


def finetune(enc, tok, a_texts, b_texts, epochs=1, batch_size=128, lr=3e-5, scale=20.0):
    """In-batch-negatives contrastive fine-tune (symmetric InfoNCE) on (S1, match) text pairs."""
    device = next(enc.parameters()).device
    use_amp = device.type == "cuda"
    n = len(a_texts)
    steps_per_epoch = max(n // batch_size, 1)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps_per_epoch * epochs), steps_per_epoch * epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(0)
    enc.train()
    for epoch in range(epochs):
        perm, total = rng.permutation(n), 0.0
        for step in range(steps_per_epoch):
            idx = perm[step * batch_size:(step + 1) * batch_size]
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                ea = enc(*_tok(tok, [a_texts[i] for i in idx], device))
                eb = enc(*_tok(tok, [b_texts[i] for i in idx], device))
                logits = ea @ eb.T * scale
                labels = torch.arange(len(idx), device=device)
                loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            if (step + 1) % 500 == 0:
                _log(f"finetune epoch {epoch + 1} step {step + 1}/{steps_per_epoch} loss={total / (step + 1):.4f}")
        _log(f"finetune epoch {epoch + 1}/{epochs} done, avg loss={total / steps_per_epoch:.4f}")
    enc.eval()


def encode_to_memmap(enc, tok, texts, path, batch_size=1024, prefetch=3, reuse=False):
    """Encode to an fp16 .npy memmap on disk. Length-sorted batches (less
    padding); the next few batches are tokenized on a background thread while
    the GPU runs (the Rust tokenizer releases the GIL), which was the
    bottleneck at ~2k texts/s."""
    dim = enc.proj.out_features
    if reuse and Path(path).exists():  # embeddings saved by an earlier run with the same encoder
        saved = np.load(path, mmap_mode="r")
        if saved.shape == (len(texts), dim):
            _log(f"reusing saved embeddings {path}")
            return saved
    device = next(enc.parameters()).device
    use_amp = device.type == "cuda"
    model = torch.nn.DataParallel(enc) if device.type == "cuda" and torch.cuda.device_count() > 1 else enc
    out = np.lib.format.open_memmap(str(path), mode="w+", dtype=np.float16, shape=(len(texts), dim))
    order = np.argsort([len(t) for t in texts], kind="stable")
    batches = [np.sort(order[s:s + batch_size]) for s in range(0, len(texts), batch_size)]

    def tokenize(idx):
        return tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")

    report = max(len(batches) // 10, 1)
    with ThreadPoolExecutor(2) as pool, torch.inference_mode(), \
            torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        pending = [pool.submit(tokenize, b) for b in batches[:prefetch]]
        for j, idx in enumerate(batches):
            t = pending.pop(0).result()
            if j + prefetch < len(batches):
                pending.append(pool.submit(tokenize, batches[j + prefetch]))
            emb = model(t["input_ids"].to(device, non_blocking=True), t["attention_mask"].to(device, non_blocking=True))
            out[idx] = emb.cpu().numpy().astype(np.float16)
            if (j + 1) % report == 0:
                _log(f"encoded {min((j + 1) * batch_size, len(texts))}/{len(texts)} -> {Path(path).name}")
    out.flush()
    return out


# -------------------------------------------------------------- retrieval

_GPU_RES = []


def _gpu_resources(faiss):
    if not _GPU_RES:
        _GPU_RES.append(faiss.StandardGpuResources())
    return _GPU_RES[0]


def ivf_search(base, queries, k, nprobe=32, flat_below=50_000, chunk=500_000, metric="ip", cells_per_sqrt=4):
    """Top-k neighbours; IVF + fp16 scalar quantizer once the base is big enough to need it.

    The IVF index splits the space into `cells_per_sqrt * sqrt(n)` Voronoi cells
    (k-means centroids); a query scans its `nprobe` nearest cells. With
    metric="l2" the search is Euclidean; on these unit vectors ||a-b||^2 = 2 - 2cos,
    so the returned squared distances are mapped back to cosine for scoring."""
    # imported here, after all torch work: on macOS faiss's libomp crashes later torch ops
    import faiss
    if sys.platform == "darwin":  # ...and multi-threaded faiss crashes next to torch's libomp
        faiss.omp_set_num_threads(1)
    d = base.shape[1]
    n = len(base)
    if n == 0 or len(queries) == 0:
        return np.zeros((len(queries), k), np.float32), np.full((len(queries), k), -1, np.int64)
    use_gpu = hasattr(faiss, "StandardGpuResources") and faiss.get_num_gpus() > 0
    ip = metric == "ip"
    flat = faiss.IndexFlatIP if ip else faiss.IndexFlatL2
    if n < flat_below:
        index = flat(d)
    else:
        # ponytail: CPU k-means over 16*sqrt(n) cells takes hours, so CPU falls back to 4*sqrt(n)
        nlist = int(min(65536, max(1, (cells_per_sqrt if use_gpu else 4) * np.sqrt(n))))
        index = faiss.IndexIVFScalarQuantizer(flat(d), d, nlist, faiss.ScalarQuantizer.QT_fp16,
                                              faiss.METRIC_INNER_PRODUCT if ip else faiss.METRIC_L2)
    if use_gpu:  # CPU IVF took ~30 min per country on Kaggle's 4 cores
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # hand the encoder's cached activations back before faiss allocates
        index = faiss.index_cpu_to_gpu(_gpu_resources(faiss), 0, index)
    if n >= flat_below:
        n_train = min(n, IVF_MAX_TRAIN_POINTS, max(IVF_POINTS_PER_LIST * nlist, 200_000))
        sample = np.random.default_rng(0).choice(n, n_train, replace=False)
        index.train(np.asarray(base[np.sort(sample)], dtype=np.float32))
        if use_gpu:  # a plain attribute set is silently ignored on GPU indexes
            faiss.GpuParameterSpace().set_index_parameter(index, "nprobe", nprobe)
        else:  # CPU: nprobe 32 already took ~30 min per country; more would blow the time budget
            index.nprobe = min(nprobe, 32)
    for s in range(0, n, chunk):
        index.add(np.asarray(base[s:s + chunk], dtype=np.float32))
    dists, ids = [], []
    # GPU search allocates per query batch; 500k queries at nprobe 128 ran the T4 out of memory
    step = 65_536 if use_gpu else chunk
    for s in range(0, len(queries), step):
        q = np.asarray(queries[s:s + step], dtype=np.float32)
        try:
            dd, ii = index.search(q, k)
        except RuntimeError as err:  # GPU still out of memory: finish this index on the CPU
            if not use_gpu:
                raise
            _log(f"faiss GPU search failed ({str(err)[:60]}...), finishing this index on CPU")
            index, use_gpu = faiss.index_gpu_to_cpu(index), False
            if hasattr(index, "nprobe"):
                index.nprobe = min(nprobe, 32)
            dd, ii = index.search(q, k)
        dists.append(dd if ip else 1.0 - dd / 2.0)
        ids.append(ii)
    return np.concatenate(dists), np.concatenate(ids)


def retrieve(s1_vecs, other_vecs, s1_country, other_country, k_fwd, k_rev, nprobe=32, s1_query_mask=None,
             metric="ip", cells_per_sqrt=4):
    """Country-blocked fwd (S1 -> top-k_fwd records) + rev (record -> top-k_rev S1)
    candidates. Returns global (s1, other, sim) arrays, not deduped.
    `s1_query_mask` limits output to those S1s while the reverse search still
    ranks against every S1 (so validation mirrors test)."""
    parts = []
    for country in np.unique(s1_country):
        si = np.flatnonzero(s1_country == country)
        oi = np.flatnonzero(other_country == country)
        if len(si) == 0 or len(oi) == 0:
            continue
        s1_block = np.asarray(s1_vecs[si])
        other_block = np.asarray(other_vecs[oi])
        q = si if s1_query_mask is None else si[s1_query_mask[si]]
        if len(q):
            local_q = np.searchsorted(si, q)
            d, i = ivf_search(other_block, s1_block[local_q], k_fwd, nprobe, metric=metric, cells_per_sqrt=cells_per_sqrt)
            ok = i >= 0
            parts.append((np.repeat(q, k_fwd).reshape(-1, k_fwd)[ok], oi[i[ok]], d[ok]))
        d, i = ivf_search(s1_block, other_block, k_rev, nprobe, metric=metric, cells_per_sqrt=cells_per_sqrt)
        ok = i >= 0
        rev = (si[i[ok]], np.repeat(oi, k_rev).reshape(-1, k_rev)[ok], d[ok])
        if s1_query_mask is not None:
            m = s1_query_mask[rev[0]]
            rev = tuple(x[m] for x in rev)
        parts.append(rev)
        _log(f"retrieved country={country}: {len(q)} S1 queries x {len(oi)} records")
        del s1_block, other_block
        gc.collect()
    if not parts:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    return tuple(np.concatenate([p[j] for p in parts]).astype(t) for j, t in enumerate((np.int32, np.int32, np.float32)))


# ------------------------------------------------------------ Jaro-Winkler

def _ascii_norm(df, idx):
    uniq, inv = np.unique(idx, return_inverse=True)
    sub = df.iloc[uniq]
    names = normalize_name_series(sub["business_name"].map(anyascii)).to_numpy(object)
    addrs = normalize_address_series(sub["business_address"].map(anyascii)).to_numpy(object)
    return names, addrs, inv


def jw_features(s1_df, other_df, s1, other, chunk=2_000_000):
    """Jaro-Winkler similarity of transliterated, normalised names and addresses per pair."""
    na, aa, ia = _ascii_norm(s1_df, s1)
    nb, ab, ib = _ascii_norm(other_df, other)
    jn = np.empty(len(s1), np.float32)
    ja = np.empty(len(s1), np.float32)
    for s in range(0, len(s1), chunk):
        sl = slice(s, s + chunk)
        jn[sl] = cpdist(na[ia[sl]].tolist(), nb[ib[sl]].tolist(), scorer=JaroWinkler.normalized_similarity, workers=-1)
        ja[sl] = cpdist(aa[ia[sl]].tolist(), ab[ib[sl]].tolist(), scorer=JaroWinkler.normalized_similarity, workers=-1)
    return jn, ja


# -------------------------------------------------------------- pipeline

def _load(root, split):
    d = load_split(root, split)
    other = pd.concat([d["source2"], d["source3"]], ignore_index=True)
    return d["source1"].reset_index(drop=True), other, d.get("ground_truth")


def _country(df):
    return df["country"].str.strip().str.lower().to_numpy()


def char_pairs(s1_df, other_df, s1_rows, n):
    """Top-n char-trigram TF-IDF candidates (shared.char_blocking) for the given S1 rows,
    as global (s1, other) index arrays. Catches what the embedding misses: typos,
    empty addresses, native-script names (its extra passes target those)."""
    from shared.char_blocking import char_block_candidates
    cands = char_block_candidates(s1_df.iloc[s1_rows], other_df, other_df.iloc[:0], max_candidates=n)
    s1_pos = pd.Index(s1_df["entity_id"])
    other_pos = pd.Index(other_df["entity_id"])
    ids = [(a, b) for a, bs in cands.items() for b in bs]
    if not ids:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    a, b = zip(*ids)
    return s1_pos.get_indexer(list(a)).astype(np.int32), other_pos.get_indexer(list(b)).astype(np.int32)


def pair_cosine(v1, vo, s, o, chunk=1_000_000):
    out = np.empty(len(s), np.float32)
    for i in range(0, len(s), chunk):
        a = np.asarray(v1[s[i:i + chunk]], np.float32)
        b = np.asarray(vo[o[i:i + chunk]], np.float32)
        out[i:i + chunk] = (a * b).sum(1)
    return out


def _candidates(enc, tok, s1, other, workdir, tag, k, k_rev, nprobe, s1_query_mask=None,
                metric="ip", cells_per_sqrt=4, reuse=False, char_n=0):
    v1 = encode_to_memmap(enc, tok, joint_texts(s1), Path(workdir) / f"{tag}_s1.npy", reuse=reuse)
    vo = encode_to_memmap(enc, tok, joint_texts(other), Path(workdir) / f"{tag}_other.npy", reuse=reuse)
    enc.cpu()  # encoding is done; give faiss the whole GPU (the resident encoder + torch cache caused an OOM)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    s, o, sim = retrieve(v1, vo, _country(s1), _country(other), min(k, K_DENSE), k_rev, nprobe, s1_query_mask,
                         metric=metric, cells_per_sqrt=cells_per_sqrt)
    s, o, sim = top_k_union(s, o, sim, min(k, K_DENSE))
    _log(f"dense candidates: {len(s)} pairs")
    if char_n > 0:
        rows = np.arange(len(s1)) if s1_query_mask is None else np.flatnonzero(s1_query_mask)
        cs, co = char_pairs(s1, other, rows, char_n)
        dense_keys = s.astype(np.int64) * len(other) + o
        new = ~np.isin(cs.astype(np.int64) * len(other) + co, dense_keys)
        _log(f"char-trigram candidates: {len(cs)} pairs, {int(new.sum())} not found by the dense index")
        s = np.concatenate([s, cs[new]])
        o = np.concatenate([o, co[new]])
        sim = np.concatenate([sim, pair_cosine(v1, vo, cs[new], co[new])])
        s, o, sim = top_k_union(s, o, sim, k)  # re-sort by S1 then cosine; cap never cuts below k
    del v1, vo
    gc.collect()
    _log(f"candidates: {len(s)} pairs")
    return s, o, sim


def local_validate(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s1, other, gt = _load(args.dataset_root, "train")
    train_ids, val_ids = train_val_split(gt)
    s1_pos = pd.Index(s1["entity_id"])
    other_pos = pd.Index(other["entity_id"])

    if args.encoder_path:  # reuse an encoder already fine-tuned on this same train split
        _log(f"reusing fine-tuned encoder {args.encoder_path}")
        enc, tok = load_encoder(args.model_name, args.dim, args.encoder_path)
    else:  # fine-tune on train-split pairs only
        pairs = gt[gt["source1_entity_id"].isin(set(train_ids)) & (gt["matched_entity_ids"] != "")]
        pairs = pairs.assign(m=pairs["matched_entity_ids"].str.split(",")).explode("m")
        pairs = pairs.sample(n=min(len(pairs), args.max_train_pairs), random_state=0)
        a = joint_texts(s1.iloc[s1_pos.get_indexer(pairs["source1_entity_id"])])
        b = joint_texts(other.iloc[other_pos.get_indexer(pairs["m"])])
        _log(f"fine-tuning {args.model_name} on {len(a)} pairs")
        enc, tok = load_encoder(args.model_name, args.dim)
        finetune(enc, tok, a, b, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
        torch.save(enc.state_dict(), out_dir / "encoder.pt")
        del a, b, pairs
        gc.collect()
    enc.eval()

    if args.n_val and args.n_val < len(val_ids):  # bounds char retrieval + grid time; same split, random subset
        val_ids = list(np.random.default_rng(0).choice(np.array(val_ids, dtype=object), args.n_val, replace=False))
    val_mask = s1["entity_id"].isin(set(val_ids)).to_numpy()
    k_grid = [k for k in K_GRID if k <= K_DENSE + args.char_union]
    s, o, sim = _candidates(enc, tok, s1, other, args.workdir, "train", max(k_grid), args.k_rev, args.nprobe, val_mask,
                            metric=args.metric, cells_per_sqrt=args.cells_per_sqrt, reuse=args.reuse_embeddings,
                            char_n=args.char_union)

    # local val indexing 0..n_val-1 for the vectorized metric
    val_idx = np.flatnonzero(val_mask)
    to_local = np.full(len(s1), -1, np.int64)
    to_local[val_idx] = np.arange(len(val_idx))
    tv = gt[gt["source1_entity_id"].isin(set(val_ids)) & (gt["matched_entity_ids"] != "")]
    tv = tv.assign(m=tv["matched_entity_ids"].str.split(",")).explode("m")
    true_s1 = to_local[s1_pos.get_indexer(tv["source1_entity_id"])]
    true_other = other_pos.get_indexer(tv["m"])
    n_val = len(val_idx)
    ls = to_local[s]
    mx = int(max(o.max(initial=0), true_other.max(initial=0))) + 1
    hit = np.isin(ls * mx + o, true_s1 * mx + true_other)

    rank = _rank_within(s)
    for k in k_grid:
        m = rank < k
        reach = np.bincount(true_s1, minlength=n_val)
        found = np.bincount(ls[m & hit], minlength=n_val)
        _log(f"K={k}: pair recall {found.sum() / max(reach.sum(), 1):.4f}, "
             f"entities fully reachable {np.mean((found == reach)):.4f}, avg cands {m.sum() / n_val:.2f}")

    jn, ja = jw_features(s1, other, s, o)
    _log("jaro-winkler features done")

    best = {"f05": -1.0}

    def search(k, weights, thresholds):
        nonlocal best
        m = rank < k
        ls_k, o_k, hit_k = ls[m], o[m], hit[m]
        for wn, wa, wc in weights:
            score = wn * jn[m] + wa * ja[m] + wc * sim[m]
            ex = exclusive_mask(ls_k, o_k, score)
            for t in thresholds:
                p = ex & (score >= t)
                f = macro_f05(ls_k[p], o_k[p], true_s1, true_other, n_val, hit=hit_k[p])
                if f > best["f05"]:
                    best = {"f05": f, "K": int(k), "w_name": float(wn), "w_addr": float(wa),
                            "w_cos": float(wc), "threshold": float(t)}

    def simplex(step, centre=None, radius=None):
        grid = np.round(np.arange(0, 1 + 1e-9, step), 3)
        out = []
        for wn, wa in itertools.product(grid, repeat=2):
            wc = round(1 - wn - wa, 3)
            if wc < -1e-9 or (centre and (abs(wn - centre[0]) > radius or abs(wa - centre[1]) > radius)):
                continue
            out.append((float(wn), float(wa), max(wc, 0.0)))
        return out

    for k in k_grid:  # coarse: weights step 0.1, thresholds step 0.02
        search(k, simplex(0.1), THRESHOLDS)
        _log(f"coarse grid K={k} done, best so far {best}")
    # fine: weights step 0.02 within 0.1 of the best, thresholds step 0.005 within 0.04
    fine_t = np.round(np.arange(best["threshold"] - 0.04, best["threshold"] + 0.0401, 0.005), 3)
    search(best["K"], simplex(0.02, (best["w_name"], best["w_addr"]), 0.1 + 1e-9), fine_t)
    _log(f"fine grid done, best {best}")

    # ---- diagnostics-driven tuning at the best K / weights
    m = rank < best["K"]
    ls_m, o_m, hit_m = ls[m], o[m], hit[m]
    score = best["w_name"] * jn[m] + best["w_addr"] * ja[m] + best["w_cos"] * sim[m]
    ex = exclusive_mask(ls_m, o_m, score)
    top = entity_max(ls_m, score)
    ntrue = np.bincount(true_s1, minlength=n_val)
    val_country = _country(s1)[val_idx]
    pair_country = val_country[ls_m]
    owner = np.zeros(len(other), bool)  # records that truly belong to some S1 (any split)
    all_m = gt["matched_entity_ids"].str.split(",").explode()
    owner[other_pos.get_indexer(all_m[all_m != ""])] = True
    fp_owned = owner[o_m]
    retrieved_true = int(hit_m.sum())
    diag = dict(ls=ls_m, hit=hit_m, ntrue=ntrue, n_val=n_val, val_country=val_country,
                retrieved_true=retrieved_true, n_true_pairs=len(true_s1), fp_owned=fp_owned)
    diagnose("global threshold", keep=ex & (score >= best["threshold"]), **diag)

    # (a) relative margin: drop look-alikes that trail the entity's best candidate
    fine = np.round(np.arange(max(0.30, best["threshold"] - 0.10), min(0.995, best["threshold"] + 0.10), 0.01), 3)
    margin, t_margin, f_margin = 10.0, best["threshold"], best["f05"]
    for d in (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30):
        for t in fine:
            keep = ex & (score >= t) & (score >= top - d)
            f = macro_f05(ls_m[keep], o_m[keep], true_s1, true_other, n_val, hit=hit_m[keep])
            if f > f_margin:
                margin, t_margin, f_margin = d, float(t), f
    _log(f"margin gating: margin={margin} threshold={t_margin} F={f_margin:.4f} (was {best['f05']:.4f})")

    # (b) per-country threshold (entities only compete within their country, so each is independent)
    by_country = {}
    for c in np.unique(val_country):
        ents = val_country == c
        best_c, best_f = t_margin, -1.0
        for t in fine:
            keep = ex & (score >= t) & (score >= top - margin) & (pair_country == c)
            fc = f_per_entity(ls_m[keep], hit_m[keep], ntrue, n_val)[0][ents].mean()
            if fc > best_f:
                best_c, best_f = float(t), fc
        by_country[str(c)] = best_c
    keep = ex & gate(score, top, pair_country, by_country, t_margin, margin)
    f_final = diagnose("tuned", keep=keep, **diag)
    _log(f"per-country thresholds {by_country}: F={f_final:.4f}")

    best.update({"f05_global": best["f05"], "f05": f_final, "margin": margin, "threshold": t_margin,
                 "threshold_by_country": by_country, "k_rev": args.k_rev, "nprobe": args.nprobe,
                 "metric": args.metric, "cells_per_sqrt": args.cells_per_sqrt, "char_union": args.char_union,
                 "model_name": args.model_name, "dim": args.dim})
    (out_dir / "params.json").write_text(json.dumps(best, indent=2))
    for t in sorted(set(THRESHOLDS.tolist()) | set(np.round(np.arange(best["threshold"] - 0.02, best["threshold"] + 0.021, 0.005), 3).tolist())):
        p = score >= t
        plain = macro_f05(ls[m][p], o[m][p], true_s1, true_other, n_val, hit=hit[m][p])
        px = p & ex
        excl = macro_f05(ls[m][px], o[m][px], true_s1, true_other, n_val, hit=hit[m][px])
        print(f"threshold={t:.3f}  macro F_0.5={plain:.4f}  exclusive={excl:.4f}", flush=True)
    _log(f"best: {best}")


def predict_test(args):
    params = json.loads(Path(args.params).read_text())
    s1, other, _ = _load(args.dataset_root, args.split)
    enc, tok = load_encoder(params["model_name"], params["dim"], args.encoder_path)
    s, o, sim = _candidates(enc, tok, s1, other, args.workdir, args.split, params["K"],
                            params["k_rev"], params["nprobe"], metric=params.get("metric", "ip"),
                            cells_per_sqrt=params.get("cells_per_sqrt", 4), reuse=args.reuse_embeddings,
                            char_n=params.get("char_union", 0))
    del enc
    gc.collect()
    jn, ja = jw_features(s1, other, s, o)
    score = params["w_name"] * jn + params["w_addr"] * ja + params["w_cos"] * sim
    # countries unseen in train (France) fall back to the global threshold
    keep = exclusive_mask(s, o, score) & gate(score, entity_max(s, score), _country(s1)[s],
                                              params.get("threshold_by_country", {}), params["threshold"],
                                              params.get("margin", 10.0))

    s1_ids = s1["entity_id"].to_numpy()
    other_ids = other["entity_id"].to_numpy()

    def to_map(ss, oo):
        df = pd.DataFrame({"s": s1_ids[ss], "o": other_ids[oo]})
        return df.groupby("s", sort=False)["o"].agg(list).to_dict()

    out_dir = Path(args.output_dir)
    all_s1 = list(s1_ids)
    write_candidate_pairs(out_dir / "candidate_pairs.tsv", to_map(s, o), all_s1)
    matches = to_map(s[keep], o[keep])
    write_matching_results(out_dir / "matching_results.tsv", matches, all_s1)
    _log(f"{len(matches)}/{len(all_s1)} S1 entities matched; avg candidates {len(s) / len(all_s1):.2f}; "
         f"wrote {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/05_embedding_ivf_jw")
    ap.add_argument("--workdir", default="/tmp/approach5", help="where fp16 embedding memmaps go (needs ~7GB)")
    ap.add_argument("--local-validate", action="store_true",
                    help="fine-tune on 80%% of train, grid-search K/weights/threshold on the other 20%%")
    ap.add_argument("--model-name", default=DEFAULT_MODEL)
    ap.add_argument("--dim", type=int, default=EMB_DIM)
    ap.add_argument("--max-train-pairs", type=int, default=400_000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--k-rev", type=int, default=3, help="S1 neighbours kept per S2/S3 record (reverse search)")
    ap.add_argument("--nprobe", type=int, default=256, help="IVF Voronoi cells scanned per query")
    ap.add_argument("--cells-per-sqrt", type=float, default=16, help="IVF cells = this * sqrt(n) (GPU; CPU uses 4)")
    ap.add_argument("--metric", default="l2", choices=["l2", "ip"], help="IVF distance (same ranking on unit vectors)")
    ap.add_argument("--char-union", type=int, default=0,
                    help="also add each S1's top-N char-trigram TF-IDF candidates (shared.char_blocking)")
    ap.add_argument("--n-val", type=int, default=0, help="--local-validate on a random subset of val entities (0 = all)")
    ap.add_argument("--reuse-embeddings", action="store_true",
                    help="load <workdir>/<split>_{s1,other}.npy if present instead of re-encoding")
    ap.add_argument("--encoder-path", default=None,
                    help="fine-tuned encoder.pt; with --local-validate it skips fine-tuning")
    ap.add_argument("--params", default=None, help="params.json from --local-validate")
    args = ap.parse_args()
    Path(args.workdir).mkdir(parents=True, exist_ok=True)
    if args.local_validate:
        local_validate(args)
    else:
        predict_test(args)


if __name__ == "__main__":
    main()
