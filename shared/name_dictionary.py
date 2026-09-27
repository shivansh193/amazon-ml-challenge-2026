"""Native-script -> English name tokens, learned from the training ground truth.

Source-2/3 names in an Indic script are word-by-word transliterations of the
entity's English name ("गुड इम्पेक्स प्राइवेट लिमिटेड" = "Good Impex Private
Limited"), and 536k of 536k training pairs have equal token counts. Aligning
them by position gives a 1.3k-token dictionary that rebuilds the exact English
name for 92% of held-out Indic records and covers 96% of test Indic tokens --
where anyascii only gives a phonetic approximation ("imphraastrkchar").

Nothing is hand-written: the dictionary comes from whichever ground truth the
run trains on (the train portion only, when validating).
"""
import collections
import re

import pandas as pd

NON_LATIN = re.compile(r"[^\x00-ɏ\s\W\d]")
TOKEN_SPLIT = re.compile(r"[\s,.()\[\]&-]+")


def _tokens(s: str) -> list[str]:
    return [t for t in TOKEN_SPLIT.split(s.lower()) if t]


def learn_name_dictionary(sources: list[pd.DataFrame], ground_truth: pd.DataFrame) -> dict[str, str]:
    names: dict[str, str] = {}
    for df in sources:
        names.update(zip(df["entity_id"], df["business_name"]))
    votes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for s, m in zip(ground_truth["source1_entity_id"], ground_truth["matched_entity_ids"]):
        english = _tokens(names.get(s, ""))
        for r in filter(None, m.split(",")):
            native = names.get(r, "")
            if not NON_LATIN.search(native):
                continue
            toks = _tokens(native)
            if len(toks) == len(english):
                for n, e in zip(toks, english):
                    if NON_LATIN.search(n):
                        votes[n][e] += 1
    return {n: c.most_common(1)[0][0] for n, c in votes.items()}


def install(sources: list[pd.DataFrame], ground_truth: pd.DataFrame) -> int:
    """Learn the dictionary and make normalize_name(_series) apply it."""
    from shared import text_utils
    dic = learn_name_dictionary(sources, ground_truth)
    text_utils.set_name_dictionary(dic)
    return len(dic)
