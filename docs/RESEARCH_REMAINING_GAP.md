# Research: what closes the remaining gap (27 Sep, ~06:00-06:50 IST)

Scope (cut by the lead mid-task): Q1 scorer loss and Q2 India, with a Kaggle
script for Q3 and short notes on Q4/Q5. All numbers are macro F_0.5.
**MEASURED** means computed here (the method is given). **PROJECTED** means
arithmetic on measured numbers (the arithmetic is shown).

## Recommended build order

1. **Approach 2 features, in `Featurizer`.** Legal form from the raw name
   (F1), name-token rarity from a per-country pool DF computed on the pool
   being matched (F2), unmatched-token IDF (F3), skeleton similarity (F4),
   fuzzy house numbers (F5), raw-name ratios. MEASURED together: +0.0305 at
   production settings (0.8853 -> 0.9158). Records need a `raw_name`
   field. Retrain on max_df 0.03 candidates.
2. **Approach 4 text.** Keep the legal suffix in the text (or append the
   legal form), and set `max_length` 64 -> 96 (13% of India pairs are
   truncated). This is the only way the cross-encoder can see F1's signal.
   Not measurable locally.
3. **Stack** approach 4's probability with the new approach 2 features, or
   average the two, tuned on validation. It needs approach 4 validation
   scores dumped.
4. **Landmark regex fix (F6)**, only after a retrieval oracle check with
   `dump_retrieval_misses.py`, because it changes shared normalization.
5. Skip per-country thresholds and entity-context features (MEASURED flat).

Scripts (all new, under `scripts/research/`, nothing in `shared/` or
`approaches/` changed):

| Script | What it does |
|---|---|
| `loss_decomposition.py` | splits lost F_0.5 into false positives / retrieved-but-rejected / never retrieved, per country |
| `sample_failures.py` | samples failing pairs from a decoding-lab pickle and attaches raw text (streams the TSVs) |
| `scorer_harness.py` | round 1: base 17 features + numfuzzy / rarity / skeleton on `feature_lab_cache.pkl` |
| `scorer_harness2.py` | round 2: + legal form / unmatched-token IDF / entity context; `ROUND3=1` adds raw-name ratios and 1000-tree runs |
| `dump_retrieval_misses.py` | **Kaggle-ready, not run**: max_df 0.03 top-40 + targeted passes, dumps still-missed true pairs with raw text |

Harness protocol, same as `feature_lab.py`: 1.2M candidate pairs of 60k
validation entities (v1 retrieval: max_df 0.01, top-20). Split is entity-level
half/half. XGBoost (400 trees, depth 6, lr 0.1, cuda) trains on one half.
Evaluation uses exclusive assignment on the other half, best threshold of
0.4-0.9. Base 17 features score **0.8837** on this harness. The production
v3 model scores 0.8815 on the Kaggle run.

---

## 0. Where the loss is (MEASURED, approach 2 v3 validation scores, 60k entities, threshold 0.70, exclusive)

`python scripts/research/loss_decomposition.py decoding_lab_scores_char_v3.pkl 0.7`.
Sequential counterfactuals: first drop all false positives, then add every
retrieved true record, then add the never-retrieved ones. The three parts sum
to the total loss.

| | F0.5 | false positives | retrieved but rejected | never retrieved (max_df 0.01) |
|---|---|---|---|---|
| all (points of the whole set) | 0.8815 | 0.0238 | 0.0440 | 0.0508 |
| India, within-country | 0.8348 | 0.0350 | 0.0500 | 0.0802 |
| US, within-country | 0.9127 | 0.0162 | 0.0399 | 0.0311 |

- Precision loss is **0.024**, much more than the 0.4% false-positive
  singletons suggest. Most false positives are extra records attached to
  non-singleton entities (pair precision is 0.964 overall, India 0.944).
- Rejected true pairs by score: 0.2-0.5 holds 11.6k, 0.5-0.70 holds 4.4k,
  below 0.2 holds 3.2k. Only 309 were lost to exclusivity, so exclusivity is
  not the problem.
- **India's gap to the US (0.078)** splits into retrieval +0.049,
  false positives +0.019 and rejections +0.010. At max_df 0.03 most of the
  retrieval part should close (0.858 -> 0.930 pair recall overall; there is
  no per-country figure yet, and `dump_retrieval_misses.py` gives one).
- **Per-country thresholds do nothing.** MEASURED on the harness:
  +0.0001 to +0.0003 in every variant. Drop the idea.

## 1. Categories of failing pairs (MEASURED on a random sample: 120 pairs per country per bucket, raw text, auto-categorized with normalized-text rules)

Retrieved-but-rejected true pairs:

| Category | US | India | Example |
|---|---|---|---|
| A. Record has an empty address; name matches (score stuck at ~0.49) | **42%** | 22% | `Carina Bickley Elite Keystone` vs `CARINA BICKLEY ELITE KEYSTONE` / (no address), 0.49 |
| B. Indic-script name, address matches | - | **26%** | `My Constructions Private Limited` vs `माय कंस्ट्रक्शंस प्राइवेट लिमिटेड`, same shop address, 0.20 |
| D. Name matches, house number damaged by noise | **40%** | 22% | `1219 Garden Drive` vs `219 GARDEN DRIVE` (0.42); `2201 10th Street` vs `2453 TENTH ST` (0.43); `5220` vs `522` |
| F. Name words dropped, added or reordered | 3% | 12% | `Sagacious Refrigerations Pvt Ltd` vs `Ltd Sagacious Pvt Center` (0.08) |
| C. Name replaced by a random word, address matches | 7% | 8% | `Fern Broxson Solid, Inc.` vs `Kelonexumbra`, same address (0.10) |
| G. Both similar (model just under the threshold) | 9% | 8% | |

False positives (predicted but wrong):

| Category | US | India | Example |
|---|---|---|---|
| G. Near-duplicate distractor: same address, name differs by legal form, one word or a typo | 25% | 27% | `Little Massage! P.C.` (true: `Little Mgssace! P.C.`) vs FP `Little Massage! Co`; `Builders College` true `...CORPORATION`, FP `...L.L.P.` |
| C. Different business at the same address | 25% | 16% | `Pendergrass Resources` vs FP `Foote Resources`, `617 Whitni Cir` |
| F. Name perturbed (one word swapped) | 22% | 22% | `Jhansi Value Private Limited` vs FP `Jhansi Care Pvt. Ltd` |
| D. Same name, different house or unit number | 21% | 15% | `Merola Butcher Atlantic Property` 39013 vs FP 39016 |
| B. Indic-script name | - | 17% | `Shivam Marketing` vs FP `शिवम मार्केटिंग इंडस्ट्रीज` (an extra word, "Industries") |

Reading: the generator makes **distractors by perturbing a true record**:
it swaps the legal form, swaps one name word, or changes a unit or house
number. It also makes **true records noisy in the same ways**: it drops a
house-number digit, adds words like "Center"/"Service"/"Smt", and
transliterates. Both sides use the same kinds of edits, so only fine-grained
signals separate them. The biggest one was being thrown away (finding 1).

---

## Findings, ranked by measured gain

### F1. Legal form is the strongest distractor signal, and normalization deletes it. MEASURED +0.013 by itself on top of round 1

- **Evidence.** `normalize_name` strips LLC/Inc/Corp/PC/Co/Pvt Ltd before
  both the approach 2 features and the approach 4 cross-encoder text
  (`build_pair_text` uses `normalize_records` names). Reading the legal form
  from the RAW name (`scorer_harness2.legal_form`: LLC, LLP, Inc, Corp, PC,
  Co, LP, Pvt Ltd, Ltd, Trust), a **conflict** (both sides have a form and
  they differ) occurs in **5.0% of true pairs vs 23.1% of candidate
  negatives** (MEASURED over all 1.2M harness pairs).
- **Gain (MEASURED, harness).** Round 1 (0.8941) + legal = **0.9071
  (+0.0130)**. India +0.0117, US +0.0138. Empty-address pairs: recall
  0.378 -> 0.562 at about the same precision (0.777 -> 0.757).
- **Fix.** Approach 2: two features, `legal_form_match` (1 same, 0
  conflict, 0.5 unknown) and `record_has_legal_form`, computed from
  `business_name` before normalization. Keep the legal-form regex generic
  (the French EURL/SASU/SA/SARL are already in `LEGAL_SUFFIXES` and can
  join the list; nothing country-keyed). **Approach 4: feed a name that keeps
  the suffix.** Lowercase and transliterate, but don't strip suffixes (or
  append `| form: llc`). The cross-encoder currently cannot see this signal
  at all.
- **Cost.** Approach 2: about 30 lines in `Featurizer.build_features`. The
  records need a `raw_name` field, and `_normalize_record` must keep it.
  Approach 4: change `build_pair_text` and its record builder, then retrain
  (a Kaggle GPU run).
- **Risk.** The legal-form regex is English/Indian-centric. On France the
  forms are SARL/SAS/EURL/SA/SCI, so the feature mostly reads "unknown"
  (0.5) there unless those forms are in the list, and they are generic
  suffix strings, not country rules. Low risk otherwise.

### F2. Name-token rarity: name-only matches need to know how distinctive the name is. MEASURED +0.0066 alone

- **Evidence.** Category A (empty-address records) is 42% of US and 22% of
  India rejections, and those pairs score a flat ~0.49. The model has no way
  to tell "Carina Bickley Elite Keystone" (unique) from "Cozy Cafe" (common).
- **Features (`scorer_harness.py`).** IDF-weighted name Jaccard, the max
  IDF of a shared token, the log count of pool records with exactly this
  normalized name, and the total IDF of the S1 name. DF was computed over the
  harness's 0.8M candidate records, a proxy for the full pool.
- **Gain (MEASURED).** 0.8837 -> **0.8903 (+0.0066)**. India +0.0078, US
  +0.0058.
- **Fix.** Compute token DF and the exact-name count per country over the
  S2+S3 pool being matched (already normalized in `char_block_candidates` /
  `predict_probs`; one Counter pass). **On test, compute them on the test
  pool.** That is unsupervised and uses only provided data, and it is what
  makes the feature work for France (French tokens get French DFs).
- **Cost.** About 40 lines plus one pass over the pool names. Risk: the
  train-time DF has to come from the same kind of pool as test (the full
  train pool for training, the test pool for test).

### F3. Unmatched-token IDF (the swapped-word distractor). MEASURED +0.0050 alone

- IDF mass of name tokens with no fuzzy (ratio >= 80) partner on the other
  side, once per side. It targets "Jhansi **Care**" vs "Jhansi **Value**".
- Round 1 + unmatched = 0.8991 (+0.0050). It stacks with legal (see
  the combined row).
- Cost: small. The per-pair Python loop took ~25 s for 1.2M pairs locally.

### F4. Consonant-skeleton similarity (transliterated Indic names and state names). MEASURED +0.0037 alone, India +0.0073

- **Evidence.** Category B is 26% of India rejections and 17% of India false
  positives. anyascii gives `maay knstrkshns praaivett limitedd` for "My
  Constructions Private Limited". Native-script state names in addresses
  (`महाराष्ट्र` -> `mhaaraassttr`) also break address-token features for a
  large share of India S2/S3 records.
- **Feature (`scorer_harness.skeleton`).** Per token: map c/q/k/x->k,
  z->s, v->w, j->g, ph->f, sh->s. Keep the first letter, drop vowels and
  h, collapse repeats. Then token_set/token_sort on skeleton names and
  token_set on skeleton addresses. It is language-agnostic: no script or
  country tables.
- **Gain (MEASURED).** 0.8837 -> 0.8874 (+0.0037). India 0.8299 -> 0.8372
  (+0.0073), US +0.0013.

### F5. Fuzzy house numbers. MEASURED +0.0016 alone

- **Evidence.** Category D is 40% of US and 22% of India rejections. The noise
  drops or changes a digit (`1219`/`219`, `2225`/`2223`, `21413`/`1413`,
  `1455`/`455`), but distractors perturb numbers too (`39013`/`39016`
  is a false positive), so it cuts both ways.
- **Feature.** Normalized Levenshtein similarity of the first numbers, the
  share of numbers with an edit-distance-1 partner, and whether either of
  the first two numbers is fuzzily present.
- +0.0016 (India +0.0019, US +0.0015). Small but real. Cheap.

### Combined (MEASURED, harness)

| Variant | F0.5 | India | US |
|---|---|---|---|
| base 17 (400 trees, depth 6) | 0.8837 | 0.8299 | 0.9195 |
| + numfuzzy + rarity + skeleton (round 1) | 0.8941 | 0.8454 | 0.9266 |
| round 1 + legal | 0.9071 | 0.8571 | 0.9404 |
| round 1 + legal + unmatched + context | **0.9122** | **0.8638** | **0.9445** |
| round 1 + legal + unmatched (round 2, no context) | 0.9119 | 0.8636 | 0.9440 |
| round 2 + raw-name ratios (ratio / token_set / token_sort on lowercased raw names) | 0.9149 | 0.8699 | 0.9449 |
| base 17 + legal only | 0.8970 | 0.8426 | 0.9332 |
| **base 17 @ production params (1000 trees, depth 8, lr 0.05)** | 0.8853 | 0.8319 | 0.9208 |
| **round 2 + raw-name @ production params** | **0.9158** | **0.8711** | **0.9455** |

At production XGBoost settings the full new set adds **+0.0305**
(India +0.039, US +0.025). India's gap to the US narrows from 0.089 to
0.074. The raw-name ratios add +0.0030 (India +0.0063): they carry what
normalization strips (legal suffix, honorifics, brackets, script).

The entity-context features (similarity gap to the entity's best
candidate, and how many near-exact-name candidates it has) add +0.0007
alone: noise, consistent with the earlier gap-to-best dead end.

**Projected effect on the final pipeline.** On v1 top-20 candidates
(oracle ~0.937), approach 2 goes from 0.885 to 0.916. That is 97.7% of the
oracle, up from 94.5%. It is also above approach 4 v1's 0.9095, although
that run had different candidates (top-20 plus targeted passes), so the
comparison is rough. PROJECTED: if the same 97.7% held on max_df 0.03
top-40 + passes (oracle 0.981), approach 2 would land near 0.958
(0.977 x 0.981). Treat that as optimistic, since wider candidate lists add
harder negatives. For approach 4 the gain is not additive. F1's signal (legal form)
and the landmark fix (F6) are invisible to the cross-encoder today because
of normalization, so they should carry over when approach 4's input text
keeps them. Rarity (F2) is a pool statistic a cross-encoder cannot learn
from one pair, so it only enters through a stack (F7).

### F6. Landmark stripping deletes the rest of 10% of India addresses (MEASURED frequency; gain NOT measured)

- `LANDMARK_PATTERN = \b(near|opp|opposite|behind|next to)\b.*` removes
  everything to the **end of the string**. On the sample's raw text, it
  fires on **10.2% of India addresses** (0.2% of US) and removes **63% of
  the address characters** on average. That includes city and state:
  `C/O.Ambani Ceramic Industries, 8A, N.H. Opp.G.E.B. Feeder, Lalpar,
  Morbi, Rajkot, Gujarat` becomes `c oambani ceramic industries 8a nh`.
- The damage reaches retrieval (char trigrams use the normalized address),
  the approach 2 address features and the approach 4 text.
- **Fix.** Strip only up to the next comma: `\b(near|opp|opposite|behind|next to)\b[^,]*`.
  The regex runs on the raw lowercased address before the punctuation strip,
  so commas are still there.
- **Gain.** Not measured: it changes normalization, so the harness cache
  would need a rebuild. PROJECTED direction is positive for India only.
  Because it touches `shared/text_utils.py`, which retrieval also uses,
  validate it with the retrieval oracle run (`dump_retrieval_misses.py`
  prints recall and oracle) before adopting it.

### F7. Approach 4 input: truncation and what it cannot see

- **Truncation (MEASURED, DistilBERT tokenizer on 480 sampled true pairs).**
  At `DEFAULT_MAX_LENGTH = 64`, **13.3% of India pairs are truncated** (US
  0%). India's median is 51 tokens, p90 67; everything fits at 96 (0.4%
  over). Fix: `max_length=96`. Padding is per batch, so the cost only lands
  on India-heavy batches. Gain not measurable locally.
- **Cannot learn from a single pair:** rarity of the name (F2), and how many
  other candidates share the address (co-located businesses, category C
  false positives). This is the case for **stacking**: feed approach 4's
  probability as a feature into an XGBoost with the new approach 2 features
  (or average the two with a tuned weight). It needs approach 4 validation
  scores dumped for the same entities (FINAL_DAY_PLAN step 4). Not measured.

### F8. Things measured flat (don't build)

- Per-country thresholds: +0.0001 to +0.0003 (MEASURED, every harness
  variant).
- Entity-context / gap-to-best features: +0.0007 (MEASURED).
- Loss to exclusivity: 309 of 19.5k rejected true pairs (MEASURED).

---

## Q3. Retrieval misses (script only)

`scripts/research/dump_retrieval_misses.py` is Kaggle-ready (same data
mounts as `measure_char_variants.py`). It runs max_df 0.03, top-40 main pass
+ both targeted passes on a 20k validation sample, prints pair recall and
oracle F_0.5 (they should match 0.9495 / 0.9810), and writes
`retrieval_misses.tsv` with raw text for every still-missed true pair. It
reuses `_char_topk`, so memory is like char-variants. Budget ~1h on Kaggle
CPU.

Seen locally at max_df 0.01 (older `failures.txt` plus this sample):
domain-style names against empty addresses (`truekrishna.com`, `riup.com`),
Indic-script names, and random-word names whose only link is the address.
F6 (landmark stripping) is a likely extra cause for India.

## Q4. France / unseen country (short note)

- Measured earlier: leave-one-country-out costs 0.022-0.064.
- Of the new features, **rarity (F2), skeleton (F4), numfuzzy (F5) and
  unmatched (F3) are all country-agnostic**. F2 and F3 in particular adapt
  to France automatically when DF is computed on the test pool. The
  legal-form list needs the French forms included as generic suffixes.
- A harness leave-one-country-out run with the new features was not done
  (out of scope after the cut). It's a 5-minute follow-up: train on the US
  half, test on India, compare base vs new.
- Self-training on high-confidence test matches: technically it uses only
  provided data (test inputs, no labels), but "use only the provided
  training data" can be read as forbidding training on test.
  **Judgment call for the team.** The unsupervised pool statistics in F2
  are the safer version of the same idea.

## Q5. Singletons / precision

False-positive singletons: 355 of 60k entities (0.6%) at 0.70. They cost
0.0035-0.006 of F_0.5 (MEASURED, R0 and the decomposition). The larger
precision loss is **false positives inside non-singleton entities: 0.024
total**, which is what F1/F3 attack. The singleton share alone doesn't justify
a dedicated fix.
