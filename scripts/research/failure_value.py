"""Value of fixing each failure category: counterfactual F0.5 gain on the v4
validation slice (test-like: records owned outside the slice are ignored).

A missed true pair (never retrieved, or scored below threshold) is put in one
category; "fixing" a category adds all its pairs to the predictions. False
positives are categorized and removed the same way.
"""
import collections, pickle, re, sys
import pandas as pd
from rapidfuzz import fuzz
sys.path.insert(0, '.')
from shared.text_utils import normalize_name, normalize_address
from shared.eval import macro_f_beta

V4 = sys.argv[1]; THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
d = pickle.load(open(V4, 'rb')); tr, sc = d['truth'], d['scored']
val = set(tr)
recs = {}
for f in ['source1', 'source2', 'source3']:
    df = pd.read_csv(f'dataset/train/train_{f}.tsv', sep='\t', dtype=str, keep_default_na=False)
    for e, n, a, c in df.itertuples(index=False): recs[e] = (n, a, c)
owner = {r: s for s, t in tr.items() for r in t}
nonlat = re.compile(r'[^\x00-\u024f\s\W\d]')
num = lambda s: set(re.findall(r'\d+', s))

best = {}
for s, pairs in sc.items():
    for r, p in pairs:
        if p > best.get(r, (None, -1))[1]: best[r] = (s, p)
pred = collections.defaultdict(set)
for r, (s, p) in best.items():
    if p >= THR and (owner.get(r) in val or r not in owner): pred[s].add(r)
# records owned outside the slice never appear in owner (truth is slice-only),
# so an unowned-looking record may belong to an outside entity: keep only
# predictions of records that ARE owned in-slice or that are true noise is
# unknowable here -> test-like approximation: drop predicted records not owned in-slice
pred = collections.defaultdict(set, {s: {r for r in v if r in owner} for s, v in pred.items()})
base = macro_f_beta(pred, tr)
print(f'base (test-like, thr {THR}) {base:.4f}')

def cat(s, r, retrieved):
    n1, a1, c = recs[s]; n2, a2, _ = recs[r]
    if nonlat.search(n2): k = 'indic_script'
    elif not a2.strip(): 
        k = 'noaddr'
    else:
        ns = fuzz.token_set_ratio(normalize_name(n1), normalize_name(n2))
        an = normalize_address(a1, c.lower()); bn = normalize_address(a2, c.lower())
        same_no = bool(num(an) & num(bn)); asim = fuzz.token_set_ratio(an, bn)
        if '.' in n2 and ' ' not in n2.strip(): k = 'domain_name'
        elif ns >= 85: k = 'name_close' + ('+addr_close' if asim >= 70 else '+addr_far')
        elif ns >= 50: k = 'name_partial' + ('+addr_close' if asim >= 70 else '+addr_far')
        else: k = 'name_unrelated' + ('+addr_close' if asim >= 70 else '+addr_far')
    return f"{c}:{k}:{'rejected' if retrieved else 'missed'}"

groups = collections.defaultdict(list)
for s, t in tr.items():
    cs = dict(sc.get(s, []))
    for r in t:
        if r in pred[s]: continue
        groups[cat(s, r, r in cs)].append((s, r))
fp = collections.defaultdict(list)
for s, v in pred.items():
    for r in v:
        if owner[r] != s: fp[f'{recs[s][2]}:fp_wrong_entity'].append((s, r))
rows = []
for k, pairs in groups.items():
    p2 = collections.defaultdict(set, {s: set(v) for s, v in pred.items()})
    for s, r in pairs: p2[s].add(r)
    rows.append((macro_f_beta(p2, tr) - base, k, len(pairs)))
for k, pairs in fp.items():
    p2 = collections.defaultdict(set, {s: set(v) for s, v in pred.items()})
    for s, r in pairs: p2[s].discard(r)
    rows.append((macro_f_beta(p2, tr) - base, k, len(pairs)))
for g, k, n in sorted(rows, reverse=True):
    print(f'{g:+.4f}  {n:6}  {k}')
pickle.dump({'groups': dict(groups), 'fp': dict(fp)}, open(V4 + '.failures.pkl', 'wb'))
