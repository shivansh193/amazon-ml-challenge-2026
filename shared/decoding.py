"""Margin-gated decoding (route R3).

`exclusive_assignment()` in shared/submission.py keeps each S2/S3 record under
the S1 entity that scored it highest, however close the runner-up was.
docs/DATA_PATTERNS_REPORT.md #3 measured that 61.2% of sampled singletons have
an exact-name "twin" elsewhere with a different address, so a record that fits
two S1 entities almost equally well is common here. Under F_0.5's 2x precision
weight, abstaining on that coin flip is usually cheaper than guessing.

The margin is taken per RECORD (its best S1 vs its second-best S1), not per S1
entity: an S1 entity routinely has several true matches (one in S2, one in S3,
...) that all score high, so a margin between an entity's own candidates would
make it abstain on exactly its most confident matches.
"""


def margin_gated_assignment(
    scored: dict[str, list[tuple[str, float]]],
    min_margin: float = 0.05,
) -> dict[str, list[tuple[str, float]]]:
    """Like exclusive_assignment(), but a record is dropped entirely when its
    best S1 score beats its second-best S1 score by less than `min_margin`.

    Returns the same shape as exclusive_assignment(), so apply the global
    threshold afterwards exactly as before. min_margin=0 reproduces
    exclusive_assignment() (ties aside).
    """
    by_record: dict[str, list[tuple[float, str]]] = {}
    for s1_id, pairs in scored.items():
        for cid, score in pairs:
            by_record.setdefault(cid, []).append((score, s1_id))

    keep: dict[str, str] = {}
    for cid, cands in by_record.items():
        cands.sort(reverse=True)
        if len(cands) > 1 and cands[0][0] - cands[1][0] < min_margin:
            continue
        keep[cid] = cands[0][1]

    return {
        s1_id: kept
        for s1_id, pairs in scored.items()
        if (kept := [(cid, score) for cid, score in pairs if keep.get(cid) == s1_id])
    }
