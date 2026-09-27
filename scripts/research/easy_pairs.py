"""Label-free France calibration: "easy" pairs (same first house number,
address token-set >= 80, name token-set >= 80) are near-certain matches.
Check that on labelled validation, then compare how often a submission accepts
easy pairs per country on test -- a country the model under-matches shows a
lower acceptance rate on pairs that should be trivial.
"""
import collections, pickle, re, sys
import pandas as pd
from rapidfuzz import fuzz
sys.path.insert(0, '.')
from shared.text_utils import normalize_name, normalize_address
from shared.submission import read_id_map

_NUM = re.compile(r'\d+')


_cache = {}


def _norm(e, rec):
    v = _cache.get(e)
    if v is None:
        n, a, c = rec
        x = normalize_address(a, c.lower()) if a.strip() else ''
        nums = _NUM.findall(x)
        v = _cache[e] = (x, nums[0].lstrip('0') if nums else None, None, n)
    return v


def easy(s, rs, r, rr):
    x, hx, _, n1 = _norm(s, rs)
    y, hy, _, n2 = _norm(r, rr)
    if hx is None or hx != hy:
        return False
    return fuzz.token_set_ratio(x, y) >= 80 and fuzz.token_set_ratio(normalize_name(n1), normalize_name(n2)) >= 80


def load(split):
    recs = {}
    for f in ['source1', 'source2', 'source3']:
        df = pd.read_csv(f'dataset/{split}/{split}_{f}.tsv', sep='\t', dtype=str, keep_default_na=False)
        for e, n, a, c in df.itertuples(index=False): recs[e] = (n, a, c)
    return recs


mode = sys.argv[1]
if mode == 'val':
    d = pickle.load(open(sys.argv[2], 'rb')); sc, tr = d['scored'], d['truth']
    recs = load('train')
    gt = pd.read_csv('dataset/train/train_ground_truth.tsv', sep='\t', dtype=str, keep_default_na=False)
    owner = {}
    for s, m in zip(gt.source1_entity_id, gt.matched_entity_ids):
        for r in filter(None, m.split(',')): owner[r] = s
    st = collections.Counter()
    for s, v in sc.items():
        c = recs[s][2]
        for r, p in v:
            if easy(s, recs[s], r, recs[r]):
                st[(c, 'easy')] += 1; st[(c, 'true')] += owner.get(r) == s; st[(c, 'acc0.5')] += p >= 0.5; st[(c, 'acc0.8')] += p >= 0.8
    for c in ('US', 'India'):
        e = st[(c, 'easy')]; print(c, 'easy pairs', e, 'precision', round(st[(c, 'true')] / e, 4), 'accepted@0.5', round(st[(c, 'acc0.5')] / e, 4), '@0.8', round(st[(c, 'acc0.8')] / e, 4))
else:
    cand, match = sys.argv[2], sys.argv[3]
    recs = load('test')
    C = read_id_map(cand); M = {s: set(v) for s, v in read_id_map(match).items()}
    st = collections.Counter()
    import random
    by_c = collections.defaultdict(list)
    for s in C: by_c[recs[s][2]].append(s)
    rnd = random.Random(0)
    pick = [s for c, ids in by_c.items() for s in rnd.sample(ids, min(30000, len(ids)))]
    for s in pick:
        v = C[s]; c = recs[s][2]
        for r in v:
            if easy(s, recs[s], r, recs[r]):
                st[(c, 'easy')] += 1; st[(c, 'acc')] += r in M.get(s, ())
    for c in ('US', 'India', 'France'):
        e = st[(c, 'easy')]; print(c, 'easy pairs', e, 'accepted', round(st[(c, 'acc')] / max(e, 1), 4))
