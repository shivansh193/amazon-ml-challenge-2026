"""Write matching_results.tsv / candidate_pairs.tsv in the exact format the
portal expects. Use these helpers so nobody hand-rolls the TSV writing and
trips one of the format rejection rules.
"""
from pathlib import Path

import pandas as pd


def read_id_map(path: str | Path) -> dict[str, list[str]]:
    """Read a matching_results.tsv / candidate_pairs.tsv written by write_id_map
    (columns: source1_entity_id, <any list column>) into dict[s1_id, list[ids]].

    The list column name is whatever write_id_map used (matched_entity_ids or
    candidate_entity_ids) -- this reader is agnostic to it. Empty lists are
    preserved as [], matching how write_id_map emits a blank second column.
    """
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if "source1_entity_id" not in df.columns:
        raise ValueError(f"{path}: missing source1_entity_id column; got {list(df.columns)}")
    list_col = [c for c in df.columns if c != "source1_entity_id"][0]
    out: dict[str, list[str]] = {}
    for s1_id, packed in zip(df["source1_entity_id"], df[list_col]):
        out[str(s1_id)] = [i for i in str(packed).split(",") if i]
    return out


def write_id_map(
    path: str | Path,
    id_map: dict[str, list[str] | set[str]],
    all_source1_ids: list[str],
    id_col: str,
    list_col: str,
) -> None:
    """Generic writer for both matching_results.tsv and candidate_pairs.tsv.

    - Emits exactly one row per id in `all_source1_ids` (fills empty if missing
      from id_map), in that order.
    - De-duplicates each list, drops falsy/empty ids.
    - No quoting; ids joined with a bare comma.
    """
    rows = []
    for s1_id in all_source1_ids:
        ids = id_map.get(s1_id, [])
        deduped = sorted(set(i for i in ids if i))
        rows.append({id_col: s1_id, list_col: ",".join(deduped)})

    df = pd.DataFrame(rows, columns=[id_col, list_col])
    assert df[id_col].is_unique, "duplicate source1_entity_id rows"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def write_matching_results(
    path: str | Path,
    matches: dict[str, list[str] | set[str]],
    all_source1_ids: list[str],
) -> None:
    write_id_map(path, matches, all_source1_ids, "source1_entity_id", "matched_entity_ids")


def write_candidate_pairs(
    path: str | Path,
    candidates: dict[str, list[str] | set[str]],
    all_source1_ids: list[str],
) -> None:
    write_id_map(path, candidates, all_source1_ids, "source1_entity_id", "candidate_entity_ids")


def exclusive_assignment(
    scored: dict[str, list[tuple[str, float]]],
) -> dict[str, list[tuple[str, float]]]:
    """Keep each S2/S3 record only under the S1 entity that scored it highest.

    In train ground truth every matched record belongs to exactly one S1
    entity (7.6M matched ids, zero shared), so a record scored for several
    S1s can be right for at most one of them -- dropping the rest is pure
    precision gain under F_0.5. Apply to above-threshold (or all) scores.
    """
    best: dict[str, tuple[float, str]] = {}
    for s1_id, pairs in scored.items():
        for cid, score in pairs:
            if cid not in best or score > best[cid][0]:
                best[cid] = (score, s1_id)
    return {
        s1_id: kept
        for s1_id, pairs in scored.items()
        if (kept := [(cid, score) for cid, score in pairs if best[cid][1] == s1_id])
    }
