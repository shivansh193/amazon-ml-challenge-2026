# Data Patterns Report — Train Ground Truth Mining

Fresh-eyes analysis of raw source1/2/3 records behind `train_ground_truth.tsv`,
looking for concrete, rule-extractable noise patterns the current
`shared/text_utils.py` / `shared/blocking.py` normalization misses. Read
`shared/text_utils.py` and `shared/blocking.py` before this report — findings
below reference their actual functions and constants directly.

## Methodology

- Loaded `train_ground_truth.tsv` (2,206,821 rows), `train_source1.tsv`
  (2,206,821 rows) fully, and `train_source2.tsv` / `train_source3.tsv`
  (5,034,616 + 5,285,603 rows) fully, indexed by `entity_id` for O(1) lookup.
- Stratified sample: 1,600 US + 1,600 India source1 entities (random, seeded)
  drawn from the 2,083,574 non-singleton entities, expanded to **all** of
  their ground-truth matches → **11,701 real true-positive pairs** (5,859 US,
  5,842 India), each resolved to its actual raw `business_name` /
  `business_address` / `country` from source1 and source2/source3.
- For every pair, ran the actual `normalize_name()` / `normalize_address()`
  from `shared/text_utils.py` (not a reimplementation), then checked whether
  the two records share **any** signal blocking currently uses: an exact
  normalized token (name+address, ≥3 chars, matching `_explode_name_tokens` /
  `_explode_address_word_tokens`), a shared numeric address token (≥4 digits,
  matching `_explode_digit_tokens`), or a shared Soundex code
  (`soundex()`, matching `_explode_phonetic_tokens`). Call this "naive
  handled" — see the important caveat below.
- Separately mined the full 11,701-pair sample programmatically for DBA
  markers, domain-style names, digit/letter confusables, dotted legal
  suffixes, and address-abbreviation gaps (regex/token-diff scans), and
  pulled raw examples for manual inspection.
- Sampled 500 singleton source1 entities (empty `matched_entity_ids`) and
  checked for exact normalized-name+country lookalikes elsewhere in the
  source2/3 pool, to characterize false-positive risk.

## Headline / recall-ceiling finding (read this first)

**"Naive handled" rate across all 11,701 true-positive pairs: 99.74%** (US
99.95%, India 99.52%). Only **31 of 11,701 pairs (0.26%) share literally zero
normalized token/digit/Soundex signal.**

This is a strong signal that **normalization coverage is very likely NOT the
main driver of the team's measured ~76% blocking recall ceiling.** Almost
every true match already has *some* raw signal available to the blocking
join today. The gap between "99.7% have a signal" and "76% actually get
retrieved" is much more consistent with the **document-frequency cap**
(`DEFAULT_MAX_TOKEN_DF=200` / `DEFAULT_MAX_TOKEN_DF_RATIO=0.0005`) and the
**per-entity `max_candidates=20` cap** in `shared/blocking.py` dropping or
crowding out true matches that share only common tokens — this is reinforced
by two findings below (state-name tokens currently uncapped and extremely
common; 61% of singletons have a same-name "twin" in a different city, i.e.
generic business names are common enough to crowd a top-20 list). **Recommend
prioritizing the concrete normalization fixes below (cheap, high-confidence),
but do not expect them alone to close the recall-ceiling gap — also
re-examine the token document-frequency cutoff and top-K candidate ranking
against generic/common tokens.** This is an honest negative result on the
report's original hypothesis (that missing normalization coverage explains
most of the gap): coverage gaps exist and are worth fixing (below), but they
explain a small slice of the 24-point recall gap, not most of it.

## Prioritized concrete patterns

### 1. US/India state names missing from `ADDRESS_ABBREVIATIONS` — by far the highest-frequency gap
**Estimated frequency: 45.5% of US pairs, 28.7% of India pairs (~37% overall)** — measured by
counting pairs where one side's address has a 2-letter state code and the
other has the spelled-out state name, with no overlap otherwise on that
token.

`ADDRESS_ABBREVIATIONS` in `shared/text_utils.py` currently has only street
suffixes (rd, st, ave, ...) and compass directions (n/s/e/w). It has **zero**
US state postal codes or Indian state codes.

Examples (raw address text):
- `2932 Cornwall Road, Unit APARTMENT 2, Dundalk, MD` vs `Cornwall Road, Unit Apartment 2, Dundalk, Maryland`
- `1326 17, Rockland, NY` vs `1326 17, Rockland, New York`
- `1300 Main Street, AZ, Snowflake` vs `##1300 Main St, Snowflake, Arizona`
- `Pl.No. 32, ..., Krishnagiri, Dharmapuri, Tamil Nadu` vs `Pl.no. 32, Krishnagiri, Dharmapuri, TN`
- `C/O Rohit Mohan Tiwari ..., Lucknow, Uttar Pradesh` vs `H.no ##929 ..., Lucknow, UP`

**Fix**: add all 50 US states + DC (`"md": "maryland", "ny": "new york", "tx": "texas", ...`)
and the common Indian state/UT codes (`"ka": "karnataka", "hr": "haryana",
"gj": "gujarat", "rj": "rajasthan", "tn": "tamil nadu", "wb": "west bengal",
"mh": "maharashtra", "dl": "delhi", "kl": "kerala", "ap": "andhra pradesh",
"ts"/"tg": "telangana", "up": "uttar pradesh", "mp": "madhya pradesh", "pb":
"punjab", "hp": "himachal pradesh", "jh": "jharkhand", "as": "assam", "od"/"or":
"odisha", "ga": "goa", "cg": "chhattisgarh", "br": "bihar", "uk": "uttarakhand"`)
to `ADDRESS_ABBREVIATIONS`. This is a pure dictionary addition, no logic
change, and is the single highest-ROI fix found in this investigation.

### 2. Native-script (non-Latin) business names on source2/3 for India — high frequency, needs a real fix (not just a tweak)
**Estimated frequency: 24.2% of India pairs (16% overall).**

Root cause (a real bug, not just missing coverage): `_clean()` in
`text_utils.py` does `re.sub(r"[^\w\s]", " ", t)`. Python's regex `\w` does
**not** include Unicode combining marks (category `Mn`) — but Devanagari,
Gujarati, Bengali, Kannada, Telugu, etc. all rely on combining vowel signs
(matras) and the virama to join letters into legible words. Stripping them
shatters every Indic-script name into disconnected single characters:

- `नॉर्थ इन्वेस्टमेंट प्राइवेट लिमिटेड` ("North Investment Private Limited") normalizes to
  `न र थ इन व स टम ट प र इव ट ल म ट ड` — completely destroyed, no token or Soundex signal survives.
- `భారత్ టెక్ ...` / `భారత్ Tech` style pairs and Gujarati/Bengali/Kannada/Telugu equivalents show
  the identical shattering (see raw examples: `आदित्य बिल्डर्स प्राइवेट लिमिटेड`,
  `ಆನಂದ್ ಪ್ರಾಪರ್ಟೀಸ್ ಪ್ರೈವೇಟ್ ಲಿಮಿಟೆಡ್`, `লাইফ বিজনেস এলএলপি`).

Even without the shattering bug, `soundex()` cannot help across scripts: its
`_SOUNDEX_DIGITS` table only maps `a-z`, so any non-ASCII character produces
an empty code — a Devanagari name will never Soundex-match its Latin
transliteration.

Net effect: for roughly a quarter of India's positive pairs, the **name**
field currently contributes literally zero matching signal on one side; only
whatever English-language tokens survive in the **address** field (place
names, digits) currently rescue these pairs from blocking, and nothing helps
if address content is also native-script (state names appear in native
script too, e.g. `गुजरात`, `మహారాష్ట్ర`, `ಕರ್ನಾಟಕ` — this is part of why finding
#1's Indian-state fix should stay Latin-script-scoped and not assume it
covers these).

**Fix**:
- **Immediate, cheap**: pre-strip Unicode combining marks (`unicodedata.combining(ch) != 0`)
  *before* the `[^\w\s]` punctuation regex, so Indic script words stay intact as
  words (fixes same-script matching, stops the active data-corruption bug).
- **Real fix for cross-script recall**: transliterate native-script tokens to
  a Latin approximation before tokenizing/Soundexing (a small ITRANS/ISO-15919
  mapping table, or a library such as `indic-transliteration`/`ai4bharat`
  covers Devanagari/Gujarati/Bengali/Kannada/Telugu/Malayalam/Tamil — all seen
  in this sample). Without this, expect the name field to stay useless for
  this ~24% India slice regardless of other normalization work — it is a
  distinct fix from the abbreviation/typo patterns below.

### 3. Business-name collisions — a precision risk, not a blocking gap
**Estimated frequency: 61.2% of a 500-singleton sample had an exact
normalized-name+country match elsewhere in source2/3 with a completely
different address.**

This isn't a normalization problem — it's a real entity-resolution hazard:
common short business names repeat across many unrelated small businesses in
different cities/states, and ground truth correctly keeps them as distinct
singletons. Examples:
- `Vanguard` (Athens, TN) — an unrelated "Vanguard Inc." exists in Massapequa Park, NY;
  another unrelated "Vanguard Incorporated" in South Elgin, IL.
- `Safe Industrial Company` (Siloam Springs, AR) — unrelated "Safe Industrial" entities
  in Mosinee, WI and Durham, NC.
- `Life Finance Private Limited` (Allahabad, UP) — unrelated "Life Finance" entities in
  West Bengal, Maharashtra, and Kerala.
- `Pioneer Insurance Group` (Elmira, OR) — unrelated entities in Surprise, AZ; a different
  Elmira, OR one 1 street-number off; and one in Chicago, IL.
- `Happy Tattoo LLC` (Fall River, MA) — unrelated matches in Eastlake OH, McConnelsville OH,
  Marianna FL.

**Implication**: given F_0.5's 2x precision weighting, any matching approach
that lets name similarity alone carry a candidate to "match" (without a hard
or near-hard geographic-agreement gate — city/state token overlap, not just
same country) will pay dearly here. This also plausibly explains part of why
approach 3 (embedding retrieval, name/address jointly embedded but scored on
cosine similarity without a learned decision rule) has worse precision
despite better recall. Recommend a required minimum address-token-overlap (or
explicit state/city match) feature/gate downstream of blocking, independent
of name similarity score.

### 4. Domain-style business names (concatenated URL as the name field)
**Estimated frequency: 4.3% of pairs.**

The "other" side's `business_name` is literally the true name with spaces
removed plus a domain suffix — sometimes with legal-suffix words dropped,
sometimes with the words visibly **reordered inside the concatenation**:
- `Castle Express Tactical Inc` vs `castleexpresstactical.com`
- `Urgent Care Best Medicine LLC` vs `Urgentcarebest.Com`
- `Optimal Infrastructure Digital` vs `optimalinfrastructuredigital.com` (also `Optimal Digital Center | www.optimaldi.com` for another candidate)
- `Swaraj Projects Private Limited` vs `privateprojectsswaraj.com` (word order scrambled: private+projects+swaraj)
- `Saurav Industries (India) Private Limited` vs `sauravindustriesindia.com`

Today these tokenize into one giant unsplittable "word" that shares nothing
with the properly-spaced name — this is currently in the "handled" bucket
only because the *address* field carries the pairs (when it does).

**Fix**: add a `strip_domain_style(name)` step: detect
`^(www\.)?[a-z0-9-]+\.(com|in|org|net|co|biz|info)$` (after stripping a
leading `M/s`/`www.` and any trailing `| ...` fragment), strip the TLD, and
instead of word-tokenizing the remainder, compare it by containment
(normalize the *other* side's name to a no-space, no-punctuation alphanumeric
blob and check substring/high character-overlap against the domain blob,
order-insensitive) rather than through the normal token-overlap path.

### 5. Digit/letter "confusable" character substitutions in names
**Estimated frequency: 2.9% of pairs.**

Systematic, not random, substitution of digits for their letter lookalikes
inside otherwise-normal name/address tokens — reads like a deliberately
injected noise generator (1↔l/i, 0↔o, 5↔s):
- `C1ear` / `Clear` — `WX Clear Pimco Co` vs `WX WX C1ear Pimco Co`
- `Vi1lanueva` / `Villanueva`, `Wi1liams` / `Williams`, `Kenda1l` / `Kendall`
- `K0walsky` / `Kowalsky`, `M0rtgage` / `Mortgage`, `0ffice` / `Office`, `Illin0is` / `Illinois`
- `Panne1l` / `Pannell`, `ke1ly` / `Kelly`, `Puh1` / `Puhl`
- `5araga` / `Saratoga` (address)

This defeats both exact-token matching AND `soundex()` — Soundex requires the
first character be alphabetic (`t[0].isalpha()`) and its digit map only
covers a-z, so a token like `c1ear` either fails the check entirely or codes
completely differently from `clear`.

**Fix**: add a pre-tokenization "de-leetify" pass — for any alnum token that
mixes ≥1 letter and ≥1 digit and is length ≥3, generate a variant substituting
`{0→o, 1→l, 1→i, 5→s, 3→e, 4→a, 7→t, 8→b}` and run normalization/Soundex on
**both** the original and the de-leetified variant (keep both so real
alphanumeric content like unit/suite numbers embedded in a name isn't
silently destroyed).

### 6. Dotted legal-suffix abbreviations not stripped (`L.L.C.`, `P.C.`, `L.P.`)
**Estimated frequency: 2.2% of pairs contain a dotted-letter suffix; a
further 1.7% contain trailing "P.C."/"PC" specifically (not in
`LEGAL_SUFFIXES` at all).**

Root cause: `_clean()` replaces every `.` with a space *before*
`normalize_name()`'s suffix-stripping loop runs its `n.endswith(" " + suffix)`
check. `"L.L.C."` becomes three separate one-letter tokens `"l l c"`, which
never matches the literal `" llc"` suffix string the stripper looks for —
leaving a dangling `"l l c"` (or `"c"`) at the end of the normalized name that
the correctly-stripped other side (`"LLC"` → cleanly removed) doesn't have:
- `Allyson's Fitness, LLC` vs `ALLYSON'S FITNESS, L.L.C.`
- `Foot & Ankle Physicians LLC` vs `L.L.C. Foot & Ankle Physicians` (also note: prefix position, not just suffix)
- `EPG Illinois LLC` vs `EPG Illinois-L.L.C.`
- `Pulido Fortress L.L.C.` vs `Pulido Fortress [L.L.C.]`
- `United World P.C.` vs `United Wórld P.C.` — "P.C." (Professional Corporation) isn't in `LEGAL_SUFFIXES` at all, dotted or not.

**Fix**: before `_clean()`'s general punctuation strip, collapse
single-letter-dot runs (regex `\b(?:[A-Za-z]\.){1,4}` → concatenate the
letters, e.g. `"L.L.C."` → `"LLC"`, `"P.C."` → `"PC"`) so the existing
suffix list can catch them; also add `"pc"`, `"lp"`, `"plc"` to
`LEGAL_SUFFIXES`. Separately note the `Foot & Ankle Physicians LLC` /
`L.L.C. Foot & Ankle Physicians` example above — the suffix occasionally
appears as a **prefix**, which the current suffix-only stripper (checks
`endswith` only) will never catch; consider also checking/stripping a
leading suffix token.

### 7. "Private Ltd" (two-word phrase) not recognized as a suffix
**Estimated frequency: 2.2% of pairs.**

`LEGAL_SUFFIXES` has `"private limited"` and `"pvt ltd"` but not
`"private ltd"`. The single-pass stripper therefore matches only the trailing
`"ltd"` and leaves a dangling `"private"`:
- `Technology Developers Private Limited` normalizes fully to `technology developers`,
  but `TECHNOLOGY DEVELOPERS PRIVATE LTD` only strips to `technology developers private`.
- `Big Technologies Private Limited` vs `Big Technologies Private` (same gap, extreme case: word dropped entirely on one side).

**Fix**: add `"private ltd"` to `LEGAL_SUFFIXES`. Also consider changing the
stripping loop to iterate to a fixed point (loop until no suffix matches)
rather than a single pass — cheap insurance against any future stacked
suffix case.

### 8. DBA / "trading as" synthetic noise prefix
**Estimated frequency: 1.4% of pairs** (US only in this sample).

The "other" side's name is a random, meaningless-looking generated string
followed by a DBA-style marker, then the real matching name:
- `Innovative Marine Partners Inc` vs `Cirazeta D.B.A. Innovative Marine Partners Inc`
- `Ear Nose & Throat Keystone Physicians Corp` vs `Vantageonyxevo d/b/a Ear Nose & Throat Keystone Physicians Corp`
- `Rev It Up Tattoo Inc` vs `Onyxorbi DBA: Rev It Up Tattoo Inc`
- `US Choice Properties Inc` vs `Miralum DBA: US Choice Properties Inc`
- `A H Reese Digitalbridge` vs `Synciradrex trading as A H Reese Digitalbridge`

The fake prefixes (`Cirazeta`, `Vantageonyxevo`, `Onyxorbi`, `Miralum`,
`Nyladelta`, `Jaxquo`, `Synariasyn One`, `Brixorbi`, `Synciradrex`) look
synthetically generated — this reads as a deliberately injected, enumerable
noise type per the problem statement's "DBA/trade names" category, not
organic data.

**Fix**: add a regex split on
`\b(?:d\.?\s*/?\s*b\.?\s*/?\s*a\.?|trading as|formerly known as|f/k/a|also known as|aka)\b`
(case-insensitive) and, when it matches, generate two name candidates (text
before / after the marker) for downstream comparison instead of one — in
every example observed here the true name was the suffix half, but a
general implementation should try both halves since the marker's position
relative to fake-vs-real text isn't guaranteed.

### 9. Short numeric address tokens (1-3 digits) dropped from blocking entirely
**Estimated frequency: 31% of pairs share a 3-digit numeric address token that
today contributes nothing to blocking.**

`shared/blocking.py`'s `_explode_address_word_tokens` explicitly excludes
digit tokens (routes them to the separate digit pass), and
`_explode_digit_tokens` requires `MIN_DIGIT_TOKEN_LEN=4`. Plot/door/survey
numbers in Indian addresses, and building numbers generally, are very often
1-3 digits (`Plot No. 32`, `Survey No-225`, `147/148`, `H.No 32`) — these
currently fall into neither pass and are silently dropped. Most of these
pairs still have other overlapping signal today (this is why it doesn't show
up as a "not handled" case), but it's a real, sizeable, free source of
additional blocking signal for the harder cases where it would matter most.

**Fix**: lower `MIN_DIGIT_TOKEN_LEN` to 2, or add a second, separately-capped
digit pass for length 2-3 (short numbers repeat far more than long ones, so
this pass needs its own tighter `max_token_df`/pairing with a co-occurring
place-name token to avoid candidate-set bloat — mirror how
`_explode_address_word_tokens` already gets combined into one joint IDF pool
with name tokens rather than joined alone).

### 10. Minor: literal placeholder tokens in addresses ("N/A", "null", "None")
**Estimated frequency: 3.4% of pairs.** Example: `628 King Avenue, Waukomis,
OK` vs `628 King Aevnue, Waukomis, Oklahoma, N/A`; another example literally
has the string `null` as a trailing "city" value. These are pure noise tokens
today — harmless to blocking recall (they don't collide with real content)
but worth a one-line strip (`n/a`, `na`, `null`, `none`, `nil`) as cheap
address hygiene, similar to how `LANDMARK_PATTERN` already strips filler.

## Near-miss review (handled bucket)

Among the 11,670 "naive handled" pairs, only 1,488 (12.8%) rely on exactly
one signal type in isolation (`text_overlap` only, no digit/Soundex
backup); the large majority (10,180, 87%) have multiple independent
overlapping signals. Only 2 pairs in the whole sample were rescued
*exclusively* by Soundex. **We did not find a distinct new "barely caught"
pattern beyond what's already covered above** — the state-abbreviation fix
(#1) in particular should convert a meaningful slice of today's "exactly one
common word" pairs into much more robustly multi-signal matches, since state
names are common trailing address tokens.

## Negative results (looked, didn't find much)

- **Word-order transposition** did not show up as a distinct blocking-recall
  problem — bag-of-tokens/set-overlap blocking is inherently order-invariant,
  so a scrambled `"Saurav Limited (India) Private Industries"` vs
  `"Saurav Industries (India) Private Limited"` still blocks fine on shared
  tokens. It *could* still hurt a position-sensitive similarity metric in
  approach 1's rule-based scoring — worth a quick check there, but it is not
  a normalization-layer fix.
- **Missing address components** alone did not show up as a standalone
  driver of the not-handled bucket — of the 31 truly zero-signal pairs found,
  essentially all were attributable to the native-script name issue (#2), not
  to one side simply lacking address detail.
- **Generic organic typos** (random single-character edits) did not surface
  as a large *additional* category beyond what Soundex is already designed to
  catch and beyond the specific digit/letter-confusable pattern in #5 — we
  did not find evidence that tuning Soundex further (e.g. Double Metaphone)
  would move the needle much on this dataset; the typo noise here looks more
  like the deliberately-injected leetspeak substitutions in #5 than free-form
  human typos.

## Summary table (by estimated frequency)

| # | Pattern | Est. frequency | Fix effort |
|---|---------|----------------|------------|
| 1 | US/India state abbreviations missing | 45.5% US / 28.7% India | Trivial (dict addition) |
| 9 | Short (1-3 digit) address numbers dropped | 31% | Small (lower a constant / add a pass) |
| 2 | Native-script India names shattered/unmatchable | 24.2% India | Medium (Unicode fix) / Large (transliteration) |
| 3 | Generic-name business collisions (precision risk) | 61% of singletons | Modeling change, not normalization |
| 10 | Literal "N/A"/"null" placeholder tokens | 3.4% | Trivial |
| 4 | Domain-style concatenated names | 4.3% | Small (regex + containment match) |
| 5 | Digit/letter confusable substitutions | 2.9% | Small (substitution table) |
| 6 | Dotted legal suffixes (L.L.C., P.C.) not stripped | 2.2% (+1.7% PC alone) | Small (pre-clean regex + suffix list) |
| 7 | "Private Ltd" phrase not in suffix list | 2.2% | Trivial (dict addition) |
| 8 | DBA/trading-as synthetic prefix | 1.4% | Small (regex split) |
