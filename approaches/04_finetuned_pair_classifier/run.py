"""Approach 4: Fine-tuned pairwise classifier (small encoder as cross-encoder).

Unlike approach 3 (independent embeddings), this approach feeds BOTH
records' text into one small encoder as a sequence pair and fine-tunes it to
output match / no-match directly -- a cross-encoder can compare the two
records token-by-token, which is typically more accurate than a bi-encoder's
independent embeddings, at the cost of needing a forward pass per candidate
pair rather than one embedding per record.

Candidate generation reuses shared/blocking.py's vectorized, document-
frequency-capped pipeline (the same one approaches 1/2 use) -- this
cross-encoder scores candidates, it does not replace blocking. IMPORTANT
LIMITATION: shared.blocking's token-overlap approach was measured on the
real training data at a 29% recall ceiling (71% of non-singleton entities
have no true match reachable in their candidate set because the records
share no name tokens -- DBA/trade names, transliteration, heavy rewording).
This approach inherits that ceiling as-is; fixing blocking recall is
approach 3's job (embedding nearest-neighbor retrieval), not this file's.

Model: distilbert-base-uncased (Apache-2.0, ~66M params, well under the 8B
cap) fine-tuned with transformers.AutoModelForSequenceClassification's
built-in binary classification head. Swappable via --model-name -- verify
license + param count of whatever checkpoint you swap in, that constraint is
a hard submission requirement.

Pipeline:
  1. block() -> shared.blocking.block_candidates, same as approaches 1/2.
  2. build_pair_text(record_a, record_b) -> (text_a, text_b), fed to the
     tokenizer's native two-sequence encoding (tokenizer(text_a, text_b,
     ...)) rather than a hand-rolled "[SEP]"-joined single string -- the
     tokenizer already knows how to build the correct [CLS]/[SEP] structure
     for its own architecture.
  3. build_pairs_labeled(): positives from train_ground_truth.tsv directly
     (even if blocking misses them), negatives sampled from that entity's
     blocked-but-wrong candidates, capped via --max-negatives-per-entity
     (same shape as approach 2's function of the same name).
  4. A short, minimal manual PyTorch fine-tuning loop (kept dependency-light
     rather than pulling in transformers.Trainer) -- a few epochs on the
     small training-pair set is enough to prove the pipeline is correct; a
     full-scale fine-tune belongs on a GPU session later.
  5. predict_matches: score every blocked candidate pair in batches (a
     forward pass per batch, never per pair), keep those with predicted
     P(match) >= --threshold.

Run:
    python approaches/04_finetuned_pair_classifier/run.py \
        --dataset-root dataset --output-dir output/04_finetuned_pair_classifier

Tune --threshold (and --max-candidates/--max-token-df/--epochs) against your
own held-out F_0.5 before spending a submission on it:
    python approaches/04_finetuned_pair_classifier/run.py --local-validate
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import joblib
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.blocking import (  # noqa: E402
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_TOKEN_DF,
    DEFAULT_MAX_TOKEN_DF_RATIO,
    block_candidates,
    load_and_merge_candidates,
    normalize_records,
    records_lookup,
)
from shared.data_loader import ground_truth_to_dict, load_split  # noqa: E402
from shared.eval import macro_f_beta, train_val_split  # noqa: E402
from shared.submission import exclusive_assignment, write_candidate_pairs, write_matching_results  # noqa: E402
from shared.text_utils import legal_form  # noqa: E402

DEFAULT_MODEL_NAME = "distilbert-base-uncased"
# 64 truncated 13% of India pairs (long multi-part addresses); all fit at 96
DEFAULT_MAX_LENGTH = 96

# re-exported for test_run.py / anyone importing this module's `block`
block = block_candidates


def build_pair_text(record_a: dict, record_b: dict) -> tuple[str, str]:
    """Serialize two normalized records (dicts with name/address/country, as
    produced by shared.blocking.records_lookup) into a (text_a, text_b) pair
    for the tokenizer's native two-sequence encoding."""
    # the legal form goes back in: normalize_name strips it, but the data's
    # distractors are mostly near-copies with the form swapped (a conflict in
    # 0.4% of true candidate pairs vs 16.2% of false ones)
    def text(r):
        name = f"{r['name']} {r.get('legal') or ''}".strip()
        return f"{name} | {r['address']} | {r['country']}"
    return text(record_a), text(record_b)


def build_pairs_labeled(
    candidates: dict[str, list[str]],
    truth: dict[str, set[str]],
    s1_records: dict[str, dict],
    other_records: dict[str, dict],
    max_negatives_per_entity: int = 5,
    seed: int = 42,
):
    """Build labeled training pairs (same shape as approach 2's function of
    the same name).

    Positives: every (s1_id, matched_id) in `truth`, regardless of whether
    blocking would have found it. Negatives: sampled from that entity's
    blocked candidates that are NOT true matches, capped at
    `max_negatives_per_entity` with a fixed random seed for reproducibility.

    Returns (pairs, labels) where pairs is a list of (record_a, record_b)
    dicts and labels is a parallel list of 0/1 ints.
    """
    rng = random.Random(seed)
    pairs: list[tuple[dict, dict]] = []
    labels: list[int] = []

    for s1_id, matched_ids in truth.items():
        rec_a = s1_records.get(s1_id)
        if rec_a is None:
            continue

        for mid in matched_ids:
            rec_b = other_records.get(mid)
            if rec_b is None:
                continue
            pairs.append((rec_a, rec_b))
            labels.append(1)

        # block_candidates() already returns candidates sorted by blocking
        # relevance (highest IDF-weighted score first) -- the top-ranked
        # NON-matches are the hard negatives: records that share enough
        # signal with the true match to rank highly, but are a different
        # business. Shuffling before sampling throws that ordering away and
        # dilutes training with mostly-easy negatives instead of the sharp
        # precision boundary F_0.5 actually needs. Keep most of the budget
        # on the hardest (highest-ranked) non-matches; fill the remainder
        # with a random sample of the rest for diversity.
        cand_ids = candidates.get(s1_id, [])
        negative_pool = [cid for cid in cand_ids if cid not in matched_ids]
        n_hard = max(1, (max_negatives_per_entity * 3) // 5) if negative_pool else 0
        hard_negatives = negative_pool[:n_hard]
        rest = negative_pool[n_hard:]
        rng.shuffle(rest)
        selected = hard_negatives + rest[:max(0, max_negatives_per_entity - len(hard_negatives))]
        for cid in selected:
            rec_b = other_records.get(cid)
            if rec_b is None:
                continue
            pairs.append((rec_a, rec_b))
            labels.append(0)

    return pairs, labels


class _ConstantPairClassifier:
    """Fallback used when a training set is degenerate (only one label class
    present -- e.g. an unlucky tiny local-validate split, or a blocking pass
    that surfaces no negatives). Avoids a hard crash; predicts the observed
    class's probability for every pair. Mirrors approach 2's
    _ConstantClassifier fallback of the same purpose."""

    def __init__(self, constant_label: int):
        self.constant_label = constant_label

    def predict_proba(self, pairs) -> np.ndarray:
        p = 1.0 if self.constant_label == 1 else 0.0
        return np.full(len(pairs), p, dtype=np.float32)


_MODEL_VERSION = 2  # input text now carries the legal form
_TRANSFORMER_META = "meta.json"
_CONSTANT_PKL = "constant.joblib"


def save_model(save_dir: str | Path, model, tokenizer) -> None:
    """Persist a trained cross-encoder (or the degenerate constant fallback) so
    you can skip the expensive fine-tune on later submissions.

    Transformer path: model.save_pretrained + tokenizer.save_pretrained (+ a tiny
    meta.json so load_model knows to reload it as a transformer).
    Constant-fallback path (tokenizer is None): joblib the constant label.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if tokenizer is None:
        joblib.dump({"kind": "constant", "constant_label": model.constant_label,
                     "version": _MODEL_VERSION}, save_dir / _CONSTANT_PKL)
        return
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    (save_dir / _TRANSFORMER_META).write_text(json.dumps({"kind": "transformer", "version": _MODEL_VERSION}))


def load_model(load_dir: str | Path):
    """Inverse of save_model() -> (model_or_fallback, tokenizer_or_None)."""
    load_dir = Path(load_dir)
    meta_path = load_dir / _TRANSFORMER_META
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("version") != _MODEL_VERSION:
            raise ValueError(f"{load_dir}: model version {meta.get('version')} != current {_MODEL_VERSION}")
        model = AutoModelForSequenceClassification.from_pretrained(load_dir)
        tokenizer = AutoTokenizer.from_pretrained(load_dir)
        return model, tokenizer
    const_path = load_dir / _CONSTANT_PKL
    if const_path.exists():
        data = joblib.load(const_path)
        if data.get("version") != _MODEL_VERSION:
            raise ValueError(f"{load_dir}: model version {data.get('version')} != current {_MODEL_VERSION}")
        return _ConstantPairClassifier(data["constant_label"]), None
    raise FileNotFoundError(f"{load_dir}: no saved model found "
                            f"(expected {meta_path.name} or {const_path.name})")


def _records_for(df, ids=None) -> dict[str, dict]:
    """Normalized records, optionally only for `ids` (the full ~10M pool as
    dicts is several GB -- callers pass just what they use)."""
    if ids is not None:
        df = df[df["entity_id"].isin(ids)]
    records = records_lookup(normalize_records(df))
    for eid, raw in zip(df["entity_id"], df["business_name"]):
        records[eid]["legal"] = legal_form(raw)
    return records


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


_T0 = time.time()


def _log(msg: str) -> None:
    print(f"[{time.time() - _T0:6.0f}s] {msg}", flush=True)


def train_model(
    dataset_root: str,
    model_name: str = DEFAULT_MODEL_NAME,
    max_negatives_per_entity: int = 5,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_token_df: int = DEFAULT_MAX_TOKEN_DF,
    max_token_df_ratio: float = DEFAULT_MAX_TOKEN_DF_RATIO,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    seed: int = 42,
    use_phonetic: bool = True,
    extra_candidates: list[str] | None = None,
    max_train_entities: int = 20_000,
):
    """Build training pairs from train_ground_truth.tsv, fine-tune a small
    encoder classifier. Returns (model_or_fallback, tokenizer_or_None)."""
    data = load_split(dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]
    return _train_model_on(
        s1, s2, s3, gt, model_name, max_negatives_per_entity, max_candidates,
        max_token_df, max_token_df_ratio, epochs, batch_size, lr, seed, use_phonetic,
        extra_candidates, max_train_entities=max_train_entities,
    )


def _train_model_on(
    s1, s2, s3, gt, model_name: str, max_negatives_per_entity: int,
    max_candidates: int, max_token_df: int, max_token_df_ratio: float,
    epochs: int, batch_size: int, lr: float, seed: int, use_phonetic: bool = True,
    extra_candidates: list[str] | None = None,
    max_train_entities: int = 20_000,
    candidates: dict[str, list[str]] | None = None,
):
    # ponytail: entity sample sized for a laptop GPU (~1 epoch in minutes);
    # raise max_train_entities on a real GPU box.
    if len(gt) > max_train_entities:
        gt = gt.sample(n=max_train_entities, random_state=seed)
        s1 = s1[s1["entity_id"].isin(set(gt["source1_entity_id"]))]
    truth = ground_truth_to_dict(gt)

    # NOTE: candidates here come from shared.blocking's token-overlap
    # pipeline, which was measured at a 29% recall ceiling on the real
    # training data -- this cross-encoder only ever sees what blocking
    # surfaces. build_pairs_labeled() still adds ground-truth positives even
    # when blocking misses them, so training signal isn't limited by that
    # ceiling, but *inference* candidates (predict_matches) are.
    if candidates is None:
        _log(f"blocking {len(s1)} source1 entities against {len(s2) + len(s3)} other records")
        candidates = block(
            s1, s2, s3, max_candidates=max_candidates,
            max_token_df=max_token_df, max_token_df_ratio=max_token_df_ratio,
            use_phonetic=use_phonetic,
        )
        candidates = load_and_merge_candidates(candidates, extra_candidates, max_candidates)
        _log(f"blocking done, {len(candidates)} candidate lists")
    candidates = {k: v for k, v in candidates.items() if k in truth}

    needed = {cid for ids in candidates.values() for cid in ids} | {m for ids in truth.values() for m in ids}
    s1_records = _records_for(s1)
    other_records = {**_records_for(s2, needed), **_records_for(s3, needed)}

    pairs, labels = build_pairs_labeled(
        candidates, truth, s1_records, other_records,
        max_negatives_per_entity=max_negatives_per_entity, seed=seed,
    )
    _log(f"built {len(pairs)} training pairs ({sum(labels)} positive)")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if len(set(labels)) < 2:
        constant_label = labels[0] if labels else 0
        return _ConstantPairClassifier(constant_label), None

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    device = _device()
    model.to(device)
    _log(f"fine-tuning on {len(pairs)} pairs, device={device}")

    def collate(batch):
        # tokenize a whole batch at once, padded to its longest pair (not max_length)
        texts_a, texts_b = zip(*(build_pair_text(a, b) for (a, b), _ in batch))
        enc = tokenizer(list(texts_a), list(texts_b), truncation=True, padding=True,
                        max_length=DEFAULT_MAX_LENGTH, return_tensors="pt")
        enc["labels"] = torch.tensor([y for _, y in batch], dtype=torch.long)
        return enc

    loader = DataLoader(list(zip(pairs, labels)), batch_size=batch_size, shuffle=True, collate_fn=collate)
    _log(f"starting training: {len(loader)} batches/epoch, {epochs} epochs")

    use_amp = device == "cuda"  # fp16 on tensor cores; MPS/CPU stay fp32
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
        avg_loss = total_loss / max(len(loader), 1)
        _log(f"epoch {epoch + 1}/{epochs}  avg loss={avg_loss:.4f}")

    model.eval()
    return model, tokenizer


def score_pairs(
    model, tokenizer, pairs: list[tuple[dict, dict]],
    batch_size: int = 32, max_length: int = DEFAULT_MAX_LENGTH,
) -> np.ndarray:
    """Score a list of (record_a, record_b) pairs, return P(match) per pair.

    Batches through the model (one forward pass per batch) rather than
    looping row-by-row -- a cross-encoder must score every candidate pair
    individually (unlike approach 3's embed-once bi-encoder), so batching
    here is the main performance lever available.
    """
    if not pairs:
        return np.zeros(0, dtype=np.float32)
    if tokenizer is None:
        # degenerate-training fallback (_ConstantPairClassifier)
        return model.predict_proba(pairs)

    device = _device()
    model.to(device)
    model.eval()
    use_amp = device == "cuda"

    # Batch pairs of similar length together so each batch pads less; results
    # are written back to their original positions.
    texts = [build_pair_text(a, b) for a, b in pairs]
    order = np.argsort([len(a) + len(b) for a, b in texts], kind="stable")
    probs = np.empty(len(pairs), dtype=np.float32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            enc = tokenizer(
                [texts[i][0] for i in idx], [texts[i][1] for i in idx], truncation=True,
                padding=True, max_length=max_length, return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.float()
            probs[idx] = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return probs


def predict_probs(
    model, tokenizer, candidates: dict[str, list[str]], s1, s2, s3, batch_size: int = 256,
    chunk_size: int = 1_000_000,
) -> dict[str, list[tuple[str, float]]]:
    """Score every blocked candidate pair once, in large batches across
    entities (not one tiny forward pass per entity).

    Return dict[s1_entity_id, list[(candidate_id, probability)]].
    """
    needed = {cid for ids in candidates.values() for cid in ids}
    s1_records = _records_for(s1, set(candidates))
    other_records = {**_records_for(s2, needed), **_records_for(s3, needed)}

    scored: dict[str, list[tuple[str, float]]] = {}
    keys, pairs = [], []
    n_done = 0

    def flush():
        nonlocal n_done
        for (s1_id, cid), p in zip(keys, score_pairs(model, tokenizer, pairs, batch_size=batch_size)):
            scored.setdefault(s1_id, []).append((cid, float(p)))
        n_done += len(pairs)
        _log(f"scored {n_done} pairs")
        keys.clear()
        pairs.clear()

    for s1_id, cand_ids in candidates.items():
        rec_a = s1_records.get(s1_id)
        if rec_a is None:
            continue
        for cid in cand_ids:
            rec_b = other_records.get(cid)
            if rec_b is not None:
                keys.append((s1_id, cid))
                pairs.append((rec_a, rec_b))
        if len(pairs) >= chunk_size:
            flush()
    if pairs:
        flush()
    return scored


def apply_threshold(scored: dict[str, list[tuple[str, float]]], threshold: float) -> dict[str, list[str]]:
    matches: dict[str, list[str]] = {}
    for s1_id, pair_scores in scored.items():
        kept = [cid for cid, p in pair_scores if p >= threshold]
        if kept:
            matches[s1_id] = kept
    return matches


def predict_matches(
    model, tokenizer, candidates: dict[str, list[str]], s1, s2, s3,
    threshold: float, batch_size: int = 256,
) -> dict[str, list[str]]:
    """Keep blocked candidates with predicted probability >= threshold.

    Return dict[s1_entity_id, list[matched_entity_id]].
    """
    return apply_threshold(predict_probs(model, tokenizer, candidates, s1, s2, s3, batch_size), threshold)


def local_validate(
    dataset_root: str,
    thresholds: list[float],
    val_fraction: float = 0.2,
    seed: int = 42,
    model_name: str = DEFAULT_MODEL_NAME,
    max_negatives_per_entity: int = 5,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_token_df: int = DEFAULT_MAX_TOKEN_DF,
    max_token_df_ratio: float = DEFAULT_MAX_TOKEN_DF_RATIO,
    epochs: int = 1,
    batch_size: int = 16,
    lr: float = 2e-5,
    use_phonetic: bool = True,
    extra_candidates: list[str] | None = None,
    max_train_entities: int = 20_000,
    max_val_entities: int = 50_000,
    save_model_dir: str | None = None,
    dump_scores: str | None = None,
):
    """Split train_ground_truth.tsv's source1 ids into train/val, fine-tune
    ONLY on the train portion, block+predict on the val portion's source1
    entities, and for each threshold in the sweep print the macro F_0.5 plus
    the blocking recall ceiling (inherited from shared.blocking, not fixed
    by this approach -- see the module docstring)."""
    _log(f"loading dataset from {dataset_root}")
    data = load_split(dataset_root, "train")
    s1, s2, s3, gt = data["source1"], data["source2"], data["source3"], data["ground_truth"]
    _log(f"loaded: s1={len(s1)} s2={len(s2)} s3={len(s3)} gt={len(gt)}")

    train_ids, val_ids = train_val_split(gt, val_fraction=val_fraction, seed=seed)
    train_ids, val_ids = set(train_ids), set(val_ids)

    gt_train = gt[gt["source1_entity_id"].isin(train_ids)]
    if len(gt_train) > max_train_entities:
        gt_train = gt_train.sample(n=max_train_entities, random_state=seed)
    s1_train = s1[s1["entity_id"].isin(set(gt_train["source1_entity_id"]))]
    # ponytail: cross-encoder scoring is ~20 pairs/entity through a
    # transformer; a random val subsample keeps local validation to minutes
    # on a laptop GPU. Scores stay comparable (same val split, random subset).
    val_ids = sorted(val_ids)
    if len(val_ids) > max_val_entities:
        val_ids = random.Random(seed).sample(val_ids, max_val_entities)
    val_ids = set(val_ids)
    s1_val = s1[s1["entity_id"].isin(val_ids)]

    truth_all = ground_truth_to_dict(gt)
    truth_val = {k: v for k, v in truth_all.items() if k in val_ids}

    _log(f"blocking {len(s1_train)} train + {len(s1_val)} val entities")
    all_candidates = block(
        pd.concat([s1_train, s1_val], ignore_index=True), s2, s3, max_candidates=max_candidates,
        max_token_df=max_token_df, max_token_df_ratio=max_token_df_ratio,
        use_phonetic=use_phonetic,
    )
    all_candidates = load_and_merge_candidates(all_candidates, extra_candidates, max_candidates)
    candidates = {k: all_candidates[k] for k in s1_val["entity_id"]}

    model, tokenizer = _train_model_on(
        s1_train, s2, s3, gt_train, model_name, max_negatives_per_entity,
        max_candidates, max_token_df, max_token_df_ratio, epochs, batch_size, lr, seed,
        use_phonetic, extra_candidates,
        max_train_entities=max_train_entities, candidates=all_candidates,
    )
    del all_candidates
    if save_model_dir:
        save_model(save_model_dir, model, tokenizer)
        _log(f"saved model -> {save_model_dir}")

    candidate_sizes = [len(v) for v in candidates.values()]
    avg_candidates = sum(candidate_sizes) / len(candidate_sizes) if candidate_sizes else 0.0
    reachable = sum(
        1 for s1_id, matched in truth_val.items()
        if not matched or matched & set(candidates.get(s1_id, []))
    )
    print(f"Blocking recall ceiling: {reachable}/{len(truth_val)} entities have all/no matches reachable")
    print("  (inherited from shared.blocking's token-overlap pipeline -- measured ~29% on the")
    print("   real training data; this approach scores blocked candidates, it does not fix blocking)")
    print(f"Avg candidates per Source-1 entity: {avg_candidates:.1f} (cap={max_candidates})")

    scored = predict_probs(model, tokenizer, candidates, s1_val, s2, s3)
    if dump_scores:
        # same layout as scripts/decoding_lab.py, so approach 2 and 4 validation
        # scores can be averaged entity by entity
        import pickle
        country = dict(zip(s1_val["entity_id"], s1_val["country"].str.strip().str.lower()))
        with open(dump_scores, "wb") as f:
            pickle.dump({"scored": scored, "candidates": candidates, "truth": truth_val, "country": country},
                        f, protocol=pickle.HIGHEST_PROTOCOL)
    exclusive = exclusive_assignment(scored)
    for threshold in thresholds:
        score = macro_f_beta({sid: set(v) for sid, v in apply_threshold(scored, threshold).items()}, truth_val)
        score_x = macro_f_beta({sid: set(v) for sid, v in apply_threshold(exclusive, threshold).items()}, truth_val)
        print(f"threshold={threshold:.2f}  macro F_0.5={score:.4f}  exclusive={score_x:.4f}")


def main():
    global block
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/04_finetuned_pair_classifier")
    ap.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    ap.add_argument(
        "--threshold", type=float, nargs="+", default=[0.95],
        help="first value -> matching_results.tsv; extra values also written as "
        "matching_results_<t>.tsv from the same scoring pass (0.95 best on local val)",
    )
    ap.add_argument(
        "--max-negatives-per-entity", type=int, default=5,
        help="cap on sampled negative candidates per source1 entity during training",
    )
    ap.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES)
    ap.add_argument("--max-token-df", type=int, default=DEFAULT_MAX_TOKEN_DF)
    ap.add_argument(
        "--max-token-df-ratio", type=float, default=DEFAULT_MAX_TOKEN_DF_RATIO,
        help="effective token-drop cutoff is max(--max-token-df, this fraction * other-pool size)",
    )
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-train-entities", type=int, default=20_000,
        help="S1 entities sampled for fine-tuning (raise on a real GPU)")
    ap.add_argument("--max-val-entities", type=int, default=50_000,
        help="--local-validate only: random val entities scored (cross-encoder scoring is the slow part)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument(
        "--no-phonetic", action="store_true",
        help="disable the Soundex blocking pass (recall net for transliterated names)",
    )
    ap.add_argument(
        "--save-model", default=None,
        help="directory to save_pretrained the fine-tuned cross-encoder so later "
        "runs skip the expensive fine-tune",
    )
    ap.add_argument(
        "--load-model", default=None,
        help="skip training and load a previously --save-model'd directory",
    )
    ap.add_argument(
        "--extra-candidates", nargs="*", default=None,
        help="union one or more external candidate_pairs.tsv files (e.g. from "
        "approach 03's embedding retrieval) into this approach's blocked candidates",
    )
    ap.add_argument(
        "--no-exclusive", action="store_true",
        help="don't restrict each S2/S3 record to its single best-scoring S1 entity",
    )
    ap.add_argument(
        "--local-validate", action="store_true",
        help="sweep thresholds on a held-out split of train/ instead of writing a submission",
    )
    ap.add_argument("--dump-scores", default=None, help="pickle the raw per-pair test scores here")
    ap.add_argument("--candidates-file", nargs="+", default=None,
                    help="candidate_pairs.tsv file(s) to score instead of running retrieval")
    ap.add_argument(
        "--shard", default=None,
        help="i/n: score only Source-1 entities whose crc32(id) %% n == i, so the test set can be "
        "split across machines; merge with scripts/merge_shards.py (exclusive assignment must "
        "run after merging, so pass --dump-scores)",
    )
    ap.add_argument(
        "--retrieval", choices=["token", "char"], default="token",
        help="candidate retrieval: word-token blocking, or char-trigram TF-IDF "
        "(shared/char_blocking.py, robust to the typo noise that token blocking misses)",
    )
    args = ap.parse_args()
    if args.retrieval == "char":
        from shared.char_blocking import char_block_candidates
        block = char_block_candidates

    use_phonetic = not args.no_phonetic

    if args.local_validate:
        local_validate(
            args.dataset_root,
            thresholds=[0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95, 0.97, 0.99],
            model_name=args.model_name,
            max_negatives_per_entity=args.max_negatives_per_entity,
            max_candidates=args.max_candidates, max_token_df=args.max_token_df,
            max_token_df_ratio=args.max_token_df_ratio,
            epochs=args.epochs, max_train_entities=args.max_train_entities,
            max_val_entities=args.max_val_entities, batch_size=args.batch_size, lr=args.learning_rate,
            use_phonetic=use_phonetic, extra_candidates=args.extra_candidates,
            save_model_dir=args.save_model, dump_scores=args.dump_scores,
        )
        return

    if args.load_model:
        model, tokenizer = load_model(args.load_model)
    else:
        model, tokenizer = train_model(
            args.dataset_root, model_name=args.model_name,
            max_negatives_per_entity=args.max_negatives_per_entity,
            max_candidates=args.max_candidates, max_token_df=args.max_token_df,
            max_token_df_ratio=args.max_token_df_ratio,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.learning_rate,
            use_phonetic=use_phonetic, extra_candidates=args.extra_candidates,
            max_train_entities=args.max_train_entities,
        )
        if args.save_model:
            save_model(args.save_model, model, tokenizer)

    data = load_split(args.dataset_root, args.split)
    s1, s2, s3 = data["source1"], data["source2"], data["source3"]
    if args.shard:
        import zlib
        i, n = map(int, args.shard.split("/"))
        s1 = s1[s1["entity_id"].map(lambda e: zlib.crc32(e.encode()) % n == i)]
        print(f"shard {i}/{n}: {len(s1)} Source-1 entities")
    all_s1_ids = list(s1["entity_id"])

    if args.candidates_file:
        # score exactly the candidates another run retrieved (e.g. approach 2's
        # shards), skipping the slow retrieval and keeping the two models'
        # scores on identical pairs so they can be averaged
        from shared.submission import read_id_map
        keep = set(all_s1_ids)
        candidates = {}
        for path in args.candidates_file:
            candidates.update({k: v for k, v in read_id_map(path).items() if k in keep})
        candidates = {k: candidates.get(k, []) for k in all_s1_ids}
    else:
        candidates = block(
            s1, s2, s3, max_candidates=args.max_candidates,
            max_token_df=args.max_token_df, max_token_df_ratio=args.max_token_df_ratio,
            use_phonetic=use_phonetic,
        )
        candidates = load_and_merge_candidates(candidates, args.extra_candidates, args.max_candidates)
    scored = predict_probs(model, tokenizer, candidates, s1, s2, s3)
    out_dir = Path(args.output_dir)
    if args.dump_scores:
        # raw per-pair scores, so decoding changes (thresholds, margin gating)
        # can be re-applied later without another GPU scoring pass
        import pickle
        try:
            with open(args.dump_scores, "wb") as f:
                pickle.dump(scored, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Wrote raw scores -> {args.dump_scores}")
        except Exception as e:  # never lose the submission over the optional dump
            print(f"WARNING: could not dump scores ({e}); continuing to write submission")
    if not args.no_exclusive:
        scored = exclusive_assignment(scored)

    write_candidate_pairs(out_dir / "candidate_pairs.tsv", candidates, all_s1_ids)
    for i, threshold in enumerate(args.threshold):
        matches = apply_threshold(scored, threshold)
        name = "matching_results.tsv" if i == 0 else f"matching_results_{threshold}.tsv"
        write_matching_results(out_dir / name, matches, all_s1_ids)
        n_matched = sum(1 for v in matches.values() if v)
        print(f"threshold={threshold}: {n_matched}/{len(all_s1_ids)} Source-1 entities got >=1 match -> {out_dir / name}")
    print(f"Wrote {out_dir / 'candidate_pairs.tsv'}")


if __name__ == "__main__":
    main()
