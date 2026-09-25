"""Local F_0.5 scoring, matching the challenge's official metric exactly.

F_beta is computed PER Source-1 entity, then macro-averaged across all
Source-1 entities (singletons included). Use this to score your own
train/val split before burning a submission on the portal.
"""
import random

import pandas as pd


def f_beta_for_entity(predicted: set[str], truth: set[str], beta: float = 0.5) -> float:
    if not truth:
        return 1.0 if not predicted else 0.0
    if not predicted:
        return 0.0
    tp = len(predicted & truth)
    precision = tp / len(predicted)
    recall = tp / len(truth)
    if precision == 0 and recall == 0:
        return 0.0
    beta2 = beta ** 2
    return (1 + beta2) * precision * recall / (beta2 * precision + recall)


def macro_f_beta(
    predictions: dict[str, set[str]],
    truth: dict[str, set[str]],
    beta: float = 0.5,
) -> float:
    """predictions/truth: source1_entity_id -> set of matched entity_ids.

    Every source1_entity_id in `truth` must be scored, defaulting to an
    empty prediction if missing (mirrors what the portal would do with an
    incomplete submission, though an incomplete submission is rejected there).
    """
    scores = [
        f_beta_for_entity(predictions.get(sid, set()), truth[sid], beta)
        for sid in truth
    ]
    return sum(scores) / len(scores)


def train_val_split(
    ground_truth: pd.DataFrame, val_fraction: float = 0.2, seed: int = 42
) -> tuple[list[str], list[str]]:
    """Split source1_entity_ids into train/val ids (by ID, not by row copy).

    Use the returned val ids to build a held-out truth dict via
    data_loader.ground_truth_to_dict(ground_truth) filtered to val_ids, and
    make sure your pipeline for the val run only sees train_ids' worth of
    "known" S1 entities where relevant (S2/S3 pools stay shared).
    """
    ids = list(ground_truth["source1_entity_id"])
    rng = random.Random(seed)
    rng.shuffle(ids)
    cut = int(len(ids) * (1 - val_fraction))
    return ids[:cut], ids[cut:]
