"""Label-free retrieval recall per country: for sampled Source-1 entities, find
"easy" records independently of our retrieval (same first house number, the
entity's longest street word in the address, name token-set >= 80) and report
the share that the candidate file contains and the matching file accepts.

    python scripts/research/easy_recall.py output/.../candidate_pairs.tsv output/.../matching_results.tsv
"""
import collections
import random
import re
import sys

import pandas as pd
from rapidfuzz import fuzz

sys.path.insert(0, '.')
from shared.submission import read_id_map  # noqa: E402
from shared.text_utils import normalize_name  # noqa: E402

N = 4000
_WORD = re.compile(r'[a-zà-ÿ]{5,}')


def first_num(a):
    m = re.search(r'\d+', a)
    return m.group(0).lstrip('0') if m else None


s1 = pd.read_csv('dataset/test/test_source1.tsv', sep='\t', dtype=str, keep_default_na=False)
C = read_id_map(sys.argv[1])
M = {s: set(v) for s, v in read_id_map(sys.argv[2]).items()}
out = collections.Counter()
for country in ('US', 'India', 'France'):
    ids = s1[s1.country == country]
    ids = ids.sample(n=N, random_state=0)
    keys = {}
    for e, n, a in zip(ids.entity_id, ids.business_name, ids.business_address):
        num = first_num(a)
        words = sorted(_WORD.findall(a.lower().split(',')[0] if ',' in a else a.lower()), key=len)
        if num and words:
            keys[e] = (num, words[-1], normalize_name(n))
    by_num = collections.defaultdict(list)
    for e, (num, w, nn) in keys.items():
        by_num[num].append((e, w, nn))
    recs = pd.concat([pd.read_csv(f'dataset/test/test_source{i}.tsv', sep='\t', dtype=str,
                                  keep_default_na=False) for i in (2, 3)])
    recs = recs[recs.country == country]
    for r, n, a in zip(recs.entity_id, recs.business_name, recs.business_address):
        num = first_num(a)
        if not num or num not in by_num:
            continue
        al = a.lower()
        for e, w, nn in by_num[num]:
            if w in al and fuzz.token_set_ratio(nn, normalize_name(n)) >= 80:
                out[(country, 'easy')] += 1
                out[(country, 'retrieved')] += r in C.get(e, ())
                out[(country, 'accepted')] += r in M.get(e, ())
    del recs
    e = out[(country, 'easy')]
    print(f"{country}: easy pairs {e}, retrieved {out[(country, 'retrieved')] / e:.3f}, "
          f"accepted {out[(country, 'accepted')] / e:.3f}", flush=True)
