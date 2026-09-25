"""Write matching_results.tsv / candidate_pairs.tsv in the exact format the
portal expects. Use these helpers so nobody hand-rolls the TSV writing and
trips one of the format rejection rules.
"""
from pathlib import Path

import pandas as pd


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
