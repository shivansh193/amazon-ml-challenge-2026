"""Simulate deterministic rules on top of approach 2 v4 validation scores.

Rule I: Indic-script names translated word-by-word with a dictionary learned
from training pairs (excluding the validation slice), matched by exact
normalized name; ties broken by address overlap.
Rule A: records whose normalized address equals exactly one S1 entity's.
Test-like: a record whose true owner is outside the slice is dropped from the
model's predictions (its owner would win it on test), but a rule assignment of
such a record, or of an unowned record, counts as a false positive.
"""
import collections, pickle, re, sys
import pandas as pd
sys.path.insert(0, '.')
from shared.text_utils import normalize_name, normalize_name_series, normalize_address_series
from shared.eval import macro_f_beta

SP = sys.argv[1]; V4 = sys.argv[2]; THR = 0.5
votes = pickle.load(open(SP + 'indic_votes.pkl', 'rb'))
dic = {y: c.most_common(1)[0][0] for y, c in votes.items()}
d = pickle.load(open(V4, 'rb')); tr, sc = d['truth'], d['scored']
val = set(tr)
dfs = {f: pd.read_csv(f'dataset/train/train_{f}.tsv', sep='\t', dtype=str, keep_default_na=False)
       for f in ['source1', 'source2', 'source3']}
owner = {}
gt = pd.read_csv('dataset/train/train_ground_truth.tsv', sep='\t', dtype=str, keep_default_na=False)
for s, m in zip(gt.source1_entity_id, gt.matched_entity_ids):
    for r in filter(None, m.split(',')): owner[r] = s
nonlat = re.compile(r'[^\x00-\u024f\s\W\d]')
def trans(n):
    return ''.join(dic.get(p.lower(), p) if nonlat.search(p) else p for p in re.split(r'(\s+)', n))

# baseline exclusive assignment
best = {}
for s, pairs in sc.items():
    for r, p in pairs:
        if p >= THR and p > best.get(r, (None, -1))[1]: best[r] = (s, p)
base = collections.defaultdict(set)
for r, (s, p) in best.items():
    if owner.get(r) in val or owner.get(r) is None: base[s].add(r)
print('base test-like', macro_f_beta(base, tr))

s1 = dfs['source1']; recs = pd.concat([dfs['source2'], dfs['source3']])
s1['nn'] = normalize_name_series(s1.business_name)
s1['na'] = normalize_address_series(s1.business_address, s1.country)
num = lambda s: set(re.findall(r'\d+', s))
# Rule I
idx = collections.defaultdict(list)
for e, nn, na, c in zip(s1.entity_id, s1.nn, s1.na, s1.country): idx[(c, nn)].append((e, na))
ind = recs[recs.business_name.str.contains(nonlat)]
ind_na = normalize_address_series(ind.business_address, ind.country)
ruleI = {}
for r, n, c, na in zip(ind.entity_id, ind.business_name, ind.country, ind_na):
    cands = idx.get((c, normalize_name(trans(n))), [])
    if not cands: continue
    at = set(na.split())
    e = max(cands, key=lambda x: (len(set(x[1].split()) & at), len(num(x[1]) & num(na))))[0]
    ruleI[r] = e
# Rule A
lat = recs[(recs.business_address.str.strip() != '')]
lat_na = normalize_address_series(lat.business_address, lat.country)
aidx = collections.defaultdict(list)
for e, na, c in zip(s1.entity_id, s1.na, s1.country):
    if na and num(na): aidx[(c, na)].append(e)
ruleA = {}
for r, c, na in zip(lat.entity_id, lat.country, lat_na):
    cs = aidx.get((c, na))
    if cs and len(cs) == 1: ruleA[r] = cs[0]

pickle.dump({'I': ruleI, 'A': ruleA}, open(SP + 'rules_val.pkl', 'wb'))
allbest = set(best)
for nm, rule in (('I', ruleI), ('A', ruleA)):
    b = collections.Counter()
    for r, e in rule.items():
        if e not in val: continue
        o = owner.get(r)
        k = 'correct' if o == e else ('unowned' if o is None else ('owner_out' if o not in val else 'wrong_in'))
        b[(k, r in allbest)] += 1
    print(nm, 'breakdown (kind, model-assigned)', dict(b), flush=True)
def apply(rule, name, override=False):
    pred = collections.defaultdict(set, {k: set(v) for k, v in base.items()})
    assigned = {r for v in pred.values() for r in v}
    add = ok = 0
    for r, e in rule.items():
        if e not in val: continue
        if r in assigned:
            if not override: continue
            for v in pred.values(): v.discard(r)
        pred[e].add(r); add += 1; ok += owner.get(r) == e
    print(name, 'added', add, 'correct', ok, 'F', round(macro_f_beta(pred, tr), 5))
    return pred
apply(ruleI, 'ruleI'); apply(ruleI, 'ruleI-override', True)
apply(ruleA, 'ruleA')
both = {**ruleA, **ruleI}; apply(both, 'I+A')
