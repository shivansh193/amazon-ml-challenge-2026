"""Loading helpers for the Business Entity Resolution dataset.

All source files are tab-separated. Never read them without sep="\t" -
addresses and ID lists contain commas.
"""
from pathlib import Path

import pandas as pd


def load_source(path: str | Path) -> pd.DataFrame:
    """Load one *_source{1,2,3}.tsv file.

    Columns: entity_id, business_name, business_address, country
    """
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def load_ground_truth(path: str | Path) -> pd.DataFrame:
    """Load train_ground_truth.tsv.

    Columns: source1_entity_id, matched_entity_ids (comma-separated, may be empty)
    """
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return df


def ground_truth_to_dict(gt: pd.DataFrame) -> dict[str, set[str]]:
    """source1_entity_id -> set of matched entity_ids (empty set for singletons)."""
    out: dict[str, set[str]] = {}
    for row in gt.itertuples(index=False):
        ids = {i for i in row.matched_entity_ids.split(",") if i}
        out[row.source1_entity_id] = ids
    return out


def load_split(root: str | Path, split: str) -> dict[str, pd.DataFrame]:
    """Load all files for a split ("train" or "test") from the dataset root.

    dataset root is expected to look like:
        <root>/train/train_source1.tsv, train_source2.tsv, train_source3.tsv, train_ground_truth.tsv
        <root>/test/test_source1.tsv, test_source2.tsv, test_source3.tsv
    """
    root = Path(root)
    split_dir = root / split
    data = {
        "source1": load_source(split_dir / f"{split}_source1.tsv"),
        "source2": load_source(split_dir / f"{split}_source2.tsv"),
        "source3": load_source(split_dir / f"{split}_source3.tsv"),
    }
    gt_path = split_dir / f"{split}_ground_truth.tsv"
    if gt_path.exists():
        data["ground_truth"] = load_ground_truth(gt_path)
    return data
