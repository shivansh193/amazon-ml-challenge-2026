# Identifier Signals Report — Embedded Phone/Postal/Domain Mining
Fresh-eyes analysis of route R2 ("do high-precision identifier fields give near-exact matches usable as blocking keys/features"). Schema check first: `train_source1/2/3.tsv` and `train_ground_truth.tsv` only expose `entity_id, business_name, business_address, country` — there is **no separate** phone/website/postal_code column. So this report asks whether phone numbers, postal/PIN codes, or website domains appear **embedded as substrings** inside `business_name` / `business_address`, and if so how precise they are.
## Methodology
- Built an exact-match Union-Find over the full `train_ground_truth.tsv` (9874017 entities registered) — two entities are the 'same real business' iff they land in the same Union-Find cluster. This gives ground truth for **every** pair, not just source1-anchored ones.
- Extracted candidate identifiers from the **full corpus** (source1 2,206,821 + source2 5,034,616 + source3 5,285,603 rows = 12,527,040 rows total), not a sample:
  - **Phone-like**: classic 3-3-4 digit grouping (optional parens/separators/ext) OR any bare contiguous run of 7-15 digits, searched in `business_name` + `business_address`.
  - **Postal/PIN-like**: US 5-digit ZIP / ZIP+4 for `country==US` rows, India 6-digit PIN for `country==India` rows (both patterns tried for anything else), searched in `business_address` only.
  - **Domain-like**: `[a-z0-9-]+\.(com|in|org|net|co|biz|info)` (optionally `www.`-prefixed), searched anywhere inside `business_name` (matches both a fully domain-style name and a domain embedded alongside other text, e.g. `"Optimal Digital Center | www.optimaldi.com"`).
- **Recall side (a)**: reused the exact stratified sample recipe from `docs/DATA_PATTERNS_REPORT.md` — 1600 US + 1600 India source1 entities with >=1 ground-truth match, expanded to all their true pairs — and measured what fraction share an exact extracted token per type.
- **Precision / "gate" side (b)** — the number the team actually needs: built an inverted index token -> entity_ids across the full corpus for each type. For every token shared by >=2 entities, sampled entity pairs (capped at 40 entities / 60 pairs per token to bound runtime on generic tokens) and checked via the Union-Find clusters whether the colliding entities are actually the same real business (true match) or unrelated (false match). This directly measures: **if you blocked/matched purely on "shares this token", what precision would you get?**
## Headline finding (read this first)
- **Phone-like digit runs**: collision precision on the full corpus = **50.93%** true-match rate among pairs that share the same extracted token (13,287 true / 12,804 false out of 26,091 sampled colliding pairs across 4,968 distinct colliding tokens). Recall: 0.0% of US true pairs and 0.1% of India true pairs share this token type at all.
- **Postal/PIN codes**: collision precision on the full corpus = **16.42%** true-match rate among pairs that share the same extracted token (226,665 true / 1,153,881 false out of 1,380,546 sampled colliding pairs across 42,414 distinct colliding tokens). Recall: 8.3% of US true pairs and 0.0% of India true pairs share this token type at all.
- **Domain-style substrings**: collision precision on the full corpus = **8.29%** true-match rate among pairs that share the same extracted token (18,138 true / 200,747 false out of 218,885 sampled colliding pairs across 41,651 distinct colliding tokens). Recall: 0.0% of US true pairs and 0.0% of India true pairs share this token type at all.

**Gate verdict**: a teammate proposed "only pursue keys that are near-100% precise on train." See the Recommendation section at the end for which (if any) identifier type clears that bar.

## Phone-like digit runs (7-15 digits, from name + address)
- **Coverage**: 54,079 of 12,527,040 total records (0.43%) contain at least one extracted phone token. 42,618 distinct tokens found; 4,968 of those are shared by >=2 entities (a collision, i.e. a candidate blocking match).
- **Recall on true pairs**: US 0/5832 (0.0%), India 6/5859 (0.1%) of real ground-truth pairs share an exact phone token.
- **Collision precision (the gate)**: **50.93%** (13,287 true-match pairs / 12,804 false-match pairs, 26,091 pairs sampled). Of the 4,968 colliding tokens: 2,571 are 'pure' (every colliding pair sampled was a true match), 961 are 'pure false' (every colliding pair was unrelated businesses), 1,436 are mixed (token collides across both true and false matches — an unsafe blocking key on its own).

**Example true pairs sharing this token:**
- `Gujarat International Pvt Ltd` (India) vs `Gujarat Pvt Ltd Center` (India) — shared token(s): ['0020615']
- `Gold Hospitality Private Limited` (India) vs `Gold Hospitality Private | www.goldhospi.com` (India) — shared token(s): ['15092005']
- `Gold Hospitality Private Limited` (India) vs `Gold Hospitality Private (Limited)` (India) — shared token(s): ['15092005']

**Example FALSE-match collisions (same token, different real businesses):**
- token `0215375` — `Priyanka Quarry Private Limited` (10, P.L.S. Nagar, Ext 2, Chinniyampalay Am, Cbe, 13/G/0215375, Coimbatore, Tamil Nadu, India) vs `PRIYANKA QUARRY VENTURES PRIVATE LIMITED` (##31, P.L.S. NAGAR, EXT 2, CHINNIYAMPALAY AM, CBE, 13/G/0215375, COIMBATORE, Tamil Nadu, India)
- token `0215375` — `Priyanka Quarry Private Limited` (10, P.L.S. Nagar, Ext 2, Chinniyampalay Am, Cbe, 13/G/0215375, Coimbatore, Tamil Nadu, India) vs `Priyanka Quarry Overseas Private Ltd` (31, P.l.s. Nagar, Ext 2, Chinniyampalay Am, Cbe, 13/G/0215375, Coimbatore, தமிழ்நாடு, India)
- token `0215375` — `PRIYANKA QUARRY VENTURES PRIVATE LIMITED` (##31, P.L.S. NAGAR, EXT 2, CHINNIYAMPALAY AM, CBE, 13/G/0215375, COIMBATORE, Tamil Nadu, India) vs `Priyanka Quarry Overseas Private Ltd` (31, P.l.s. Nagar, Ext 2, Chinniyampalay Am, Cbe, 13/G/0215375, Coimbatore, தமிழ்நாடு, India)
- token `1612027` — `Remote (India) Teleservices Associates` (C/O Abdul Ahad Molla, Sr No 1612027 Vill&Po - Nimpith, Ps Jaynagar, Southparaganas, Parganas South, West Bengal, India) vs `Remote (India) Investments Associates` (West Bengal, 46 C/O ABDUL AHAD MOLLA, SR NO 1612027 VILL&PO - NIMPITH, PS JAYNAGAR, SOUTHPARAGANAS, India)

## Postal/PIN codes (5-digit US ZIP / 6-digit India PIN, from address)
- **Coverage**: 793,594 of 12,527,040 total records (6.34%) contain at least one extracted postal token. 52,107 distinct tokens found; 42,414 of those are shared by >=2 entities (a collision, i.e. a candidate blocking match).
- **Recall on true pairs**: US 484/5832 (8.3%), India 0/5859 (0.0%) of real ground-truth pairs share an exact postal token.
- **Collision precision (the gate)**: **16.42%** (226,665 true-match pairs / 1,153,881 false-match pairs, 1,380,546 pairs sampled). Of the 42,414 colliding tokens: 6,148 are 'pure' (every colliding pair sampled was a true match), 7,050 are 'pure false' (every colliding pair was unrelated businesses), 29,216 are mixed (token collides across both true and false matches — an unsafe blocking key on its own).

**Example true pairs sharing this token:**
- `Foot & Ankle Colonial Care Corp` (US) vs `Foot & Ankle Care Corp Center` (US) — shared token(s): ['25709']
- `Foot & Ankle Colonial Care Corp` (US) vs `Foot & Ankle Colonial Care` (US) — shared token(s): ['25709']
- `Foot & Ankle Colonial Care Corp` (US) vs `Foot & Ankle Colonial Care Córp` (US) — shared token(s): ['25709']

**Example FALSE-match collisions (same token, different real businesses):**
- token `17560` — `Prime Money` (17560 Ellis Road, Tahlequah, OK, US) vs `Peterson Construction` (17560 Hobbs Road, Washington County, VA, US)
- token `17560` — `Prime Money` (17560 Ellis Road, Tahlequah, OK, US) vs `Cornerstone Group` (17560 Kieth Harrow Boulevard, Houston, TX, US)
- token `17560` — `Prime Money` (17560 Ellis Road, Tahlequah, OK, US) vs `Great Project Associates` (17560 Waterman Lane, Marana, AZ, US)
- token `17560` — `Prime Money` (17560 Ellis Road, Tahlequah, OK, US) vs `Greta's Atlantic Couture` (17560 32nd Avenue, Plymouth, MN, US)

## Domain-style substrings (from business_name)
- **Coverage**: 400,510 of 12,527,040 total records (3.20%) contain at least one extracted domain token. 303,132 distinct tokens found; 41,651 of those are shared by >=2 entities (a collision, i.e. a candidate blocking match).
- **Recall on true pairs**: US 0/5832 (0.0%), India 0/5859 (0.0%) of real ground-truth pairs share an exact domain token.
- **Collision precision (the gate)**: **8.29%** (18,138 true-match pairs / 200,747 false-match pairs, 218,885 pairs sampled). Of the 41,651 colliding tokens: 12,771 are 'pure' (every colliding pair sampled was a true match), 25,149 are 'pure false' (every colliding pair was unrelated businesses), 3,731 are mixed (token collides across both true and false matches — an unsafe blocking key on its own).

**Example FALSE-match collisions (same token, different real businesses):**
- token `prprivate.com` — `prprivate.com` (ROYAL ARCHID SECOND FLOR, GITGUJARI 4/8 CORNER, RAJKOT, Gujarat, India) vs `*** PRPRIVATE.COM` (PLOT NO.95, PHASE-III, ROAD NO.72, PRASHASAN NAGAR JUBULEE HILLS, HYDERABAD, తెలంగాణ, India)
- token `prprivate.com` — `prprivate.com` (ROYAL ARCHID SECOND FLOR, GITGUJARI 4/8 CORNER, RAJKOT, Gujarat, India) vs `prprivate.com` (DOOR NO 1208 12TH FLOOR, LUCKNOW  HQ REGION, GHAZIABAD, उत्तर प्रदेश, India)
- token `prprivate.com` — `prprivate.com` (ROYAL ARCHID SECOND FLOR, GITGUJARI 4/8 CORNER, RAJKOT, Gujarat, India) vs `M/s prprivate.com` (C-251 VISHRAM NAGAR, NEAR WATER TANK, NAGPUR, Maharashtra, India)
- token `prprivate.com` — `prprivate.com` (ROYAL ARCHID SECOND FLOR, GITGUJARI 4/8 CORNER, RAJKOT, Gujarat, India) vs `M/s prprivate.com` (PLOT NO 414/4 JOLAD ENCLAVE KESHWAPURE NEAR SBI MAIN BRANCH, DHARWAD, DHARWAR, Karnataka, India)

## Caveats
- Phone-like extraction is deliberately permissive (any bare 7-15 digit run). This means it also catches non-phone numeric noise (e.g. a street number immediately adjacent to a ZIP with only a space between them, or a concatenated ID). That inflates the false-collision rate for `phone` beyond what a stricter phone-only regex would show; a stricter pattern (only classic separated 3-3-4 groupings) would likely have higher precision but much lower recall/coverage.
- Postal/PIN codes are, by design, shared by many *unrelated* businesses in the same area — a shared ZIP/PIN alone was never expected to be high precision; it is included here mainly to quantify exactly how bad it is as a standalone key.
- Precision numbers for tokens with a large collision list are computed on a random sample (cap 400 entities stored per token, 60 pairs checked per token) rather than exhaustively, to keep runtime to a few minutes; this is an estimate, not an exact count, for very generic tokens.
- Union-Find clusters come directly from `train_ground_truth.tsv`; an entity with no ground-truth edges at all is its own singleton cluster, so any collision involving it is correctly counted as a false match unless the other side is also that same singleton (impossible for two distinct entity_ids).

## Recommendation
Highest collision precision observed: **phone** at 50.93%. See per-type sections above for the exact numbers and the mixed-token counts, which matter more than the aggregate precision for a hard-gate decision (a type with many 'mixed' tokens is not safe to use as a hard blocking key even if its aggregate precision looks decent, since the mixture is invisible at match time).
