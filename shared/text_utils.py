"""Text normalization shared across approaches that work on raw name/address
strings (currently approach 1; approach 2's feature engineering can reuse
this too instead of re-deriving its own normalization).

Fixes below reference docs/DATA_PATTERNS_REPORT.md's numbered findings
(mined from real train_ground_truth.tsv pairs) directly.
"""
import re
import unicodedata

try:
    from anyascii import anyascii as _anyascii
except ImportError:  # pragma: no cover - exercised only if the dep is missing
    _anyascii = None

LEGAL_SUFFIXES = [
    "private limited", "private ltd", "pvt ltd", "pte ltd",
    "limited", "ltd", "incorporated", "inc", "corporation", "corp",
    "llc", "llp", "plc", "lp", "pc", "co", "company", "gmbh", "sarl", "sas", "pvt",
    # French legal forms (test-only country): EURL/SASU/SA/SCI are all common
    # in test S2/S3 names
    "eurl", "sasu", "sa", "sci", "snc",
]

ADDRESS_ABBREVIATIONS = {
    "rd": "road", "st": "street", "ave": "avenue", "blvd": "boulevard",
    "apt": "apartment", "bldg": "building", "fl": "floor", "flr": "floor",
    "ln": "lane", "dr": "drive", "ct": "court", "pl": "place",
    "hwy": "highway", "sq": "square", "ste": "suite",
    "n": "north", "s": "south", "e": "east", "w": "west",
    # more USPS street suffixes seen in failing validation pairs ("260 FOREST
    # TRL" vs "260 Forest Trail", "Windy Pt"); none collide with a state code
    "trl": "trail", "pt": "point", "pkwy": "parkway", "cir": "circle",
    "ter": "terrace", "ctr": "center", "twp": "township", "expy": "expressway",
    "rte": "route", "hts": "heights", "jct": "junction", "lk": "lake",
    "mtn": "mountain", "plz": "plaza", "rdg": "ridge", "vly": "valley",
    "vlg": "village", "xing": "crossing", "frwy": "freeway", "tpke": "turnpike",
    "crk": "creek", "cv": "cove", "gdn": "garden", "mdw": "meadow", "sta": "station",
}

# State/province codes only mean something for the country they belong to:
# applied country-blind, US codes turned the French "de la" into "delaware
# louisiana" (France appears only in the test set). Country is an open set
# (problem statement), so these apply to records labelled with a country
# seen in training, and any other country -- France or unseen ones -- gets
# only the generic normalization above. Keyed by the normalized country label.
# docs/DATA_PATTERNS_REPORT.md #1: 45.5% of US and 28.7% of India
# ground-truth pairs have a code on one side and the spelled-out name on the
# other. "fl" and "ct" stay floor/court in the generic dict above (pre-existing
# signals), so Florida/Connecticut aren't expanded. TN/GA/OR mean different
# states per country (Tennessee/Tamil Nadu, Georgia/Goa, Oregon/Odisha).
COUNTRY_SPECIFIC_ADDRESS_ABBREVIATIONS = {
    "us": {
        "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas",
        "ca": "california", "co": "colorado", "de": "delaware", "ga": "georgia",
        "hi": "hawaii", "id": "idaho", "il": "illinois", "in": "indiana",
        "ia": "iowa", "ks": "kansas", "ky": "kentucky", "la": "louisiana",
        "me": "maine", "md": "maryland", "ma": "massachusetts", "mi": "michigan",
        "mn": "minnesota", "ms": "mississippi", "mo": "missouri", "mt": "montana",
        "ne": "nebraska", "nv": "nevada", "nh": "new hampshire", "nj": "new jersey",
        "nm": "new mexico", "ny": "new york", "nc": "north carolina",
        "nd": "north dakota", "oh": "ohio", "ok": "oklahoma", "or": "oregon",
        "pa": "pennsylvania", "ri": "rhode island", "sc": "south carolina",
        "sd": "south dakota", "tn": "tennessee", "tx": "texas", "ut": "utah",
        "vt": "vermont", "va": "virginia", "wa": "washington", "wv": "west virginia",
        "wi": "wisconsin", "wy": "wyoming", "dc": "district of columbia",
    },
    "india": {
        "ka": "karnataka", "hr": "haryana", "gj": "gujarat", "rj": "rajasthan",
        "tn": "tamil nadu", "wb": "west bengal", "mh": "maharashtra", "dl": "delhi",
        "kl": "kerala", "ap": "andhra pradesh", "ts": "telangana", "tg": "telangana",
        "up": "uttar pradesh", "mp": "madhya pradesh", "pb": "punjab",
        "hp": "himachal pradesh", "jh": "jharkhand", "as": "assam", "ga": "goa",
        "or": "odisha", "cg": "chhattisgarh", "br": "bihar", "uk": "uttarakhand",
    },
}

# One alternation pass instead of one regex pass per abbreviation: with ~85
# entries the per-entry loop was ~92% of address normalization time (~20 min
# over the 12.5M-record pool). Equivalent because no expansion is itself a key.
def _alternation(words) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, words), key=len, reverse=True)) + r")\b")


_ADDRESS_ABBR_RE = _alternation(ADDRESS_ABBREVIATIONS)
_COUNTRY_ABBR_RES = {c: _alternation(m) for c, m in COUNTRY_SPECIFIC_ADDRESS_ABBREVIATIONS.items()}

# Noise pads numbers with leading zeros ("004789 Sandra Ln" for "4789 Sandra
# Lane", "Khasra No. 02145/3/2" for "2145/3/2"), which breaks exact digit
# matching -- the strongest address signal. "0" alone is left as is.
_LEADING_ZEROS_RE = re.compile(r"\b0+(\d)")

# Literal placeholder tokens that carry no address signal
# (docs/DATA_PATTERNS_REPORT.md #10).
PLACEHOLDER_PATTERN = re.compile(r"\bn\s*/\s*a\b|\b(?:null|none|nil)\b", re.IGNORECASE)

# landmark-style filler that carries no matching signal ("near sbi atm", "opp city mall")
# Only up to the next comma: ".*" deleted everything after the landmark,
# including city and state, on 11% of Indian addresses ("46/1106,
# Dhanalakshmi Road, Near Amani Auditorium, Kannur, Kerala" kept only
# "46 1106 dhanalakshmi road").
LANDMARK_PATTERN = re.compile(r"\b(?:near|opp|opposite|behind|next to)\b[^,]*")

# Legal form read from the RAW name -- normalize_name strips it, but the
# data's distractors are mostly near-copies with the form swapped: a form
# conflict is in 0.4% of true candidate pairs vs 16.2% of false ones.
LEGAL_FORMS = [
    ("llc", r"l\.?\s*l\.?\s*c\.?"), ("llp", r"l\.?\s*l\.?\s*p\.?"), ("inc", r"inc\.?|incorporated"),
    ("corp", r"corp\.?|corporation"), ("pc", r"p\.\s*c\.?|pc"), ("co", r"co\.?|company"),
    ("lp", r"l\.?\s*p\.?"), ("pvtltd", r"(?:pvt\.?|private)\s*(?:ltd\.?|limited)"),
    ("ltd", r"ltd\.?|limited"), ("trust", r"trust"),
]
_LEGAL_FORM_RES = [(k, re.compile(r"(?:^|[\s\[\(,])(?:" + p + r")(?:\]|\)|,|\s|$)")) for k, p in LEGAL_FORMS]


def legal_form(raw_name: str):
    """First legal form found in a raw (un-normalized) business name, or None."""
    n = raw_name.lower()
    for k, rx in _LEGAL_FORM_RES:
        if rx.search(n):
            return k
    return None

STOPWORD_TOKENS = {"the", "and", "of", "a", "an", "in", "at"}

# Devanagari/Bengali/Gujarati/etc. combining marks (matras, virama) are not
# part of Python's \w -- _clean()'s [^\w\s] strip below would otherwise
# replace them with a space and shatter every Indic word into disconnected
# single letters (docs/DATA_PATTERNS_REPORT.md #2). This is a safety net for
# when anyascii is unavailable or leaves stray marks behind; anyascii
# (below) is the primary, more complete fix.
_COMBINING_MARKS_PATTERN = re.compile(
    "[" + "".join(
        f"\\u{cp:04x}" for cp in range(0x0300, 0x0370)  # combining diacritics
    ) + "".join(
        f"\\u{cp:04x}" for cp in range(0x0900, 0x0E00)  # Indic block combining marks live in here
        if unicodedata.category(chr(cp)) in ("Mn", "Mc")
    ) + "]"
)

_NON_ASCII_RE = re.compile(r"[^\x00-\x7f]")

# The numero sign ("N°19", "nº 5") is a house-number prefix in many
# languages; transliteration turns "°" into "deg" and glues it to the number
# ("ndeg19"), losing the number as a token. Drop the marker before a digit,
# and any other degree/ordinal sign.
_NUMERO_RE = re.compile(r"\bn\s*[°º]\s*(?=\d)", re.IGNORECASE)
_DEGREE_RE = re.compile(r"[°º]")

# Collapse dotted single-letter abbreviations ("L.L.C." -> "LLC", "P.C." ->
# "PC") BEFORE the general punctuation strip turns each "." into a
# word-breaking space (docs/DATA_PATTERNS_REPORT.md #6) -- otherwise
# "L.L.C." becomes three separate one-letter tokens that never match the
# literal "llc" suffix string LEGAL_SUFFIXES looks for.
_DOTTED_ABBR_RE = re.compile(r"\b(?:[a-zA-Z]\.){1,4}")

# DBA / "trading as" synthetic noise prefix (docs/DATA_PATTERNS_REPORT.md #8):
# "Cirazeta D.B.A. Innovative Marine Partners Inc" -- the real name is the
# suffix half in every example found in the report's sample.
_DBA_MARKER_RE = re.compile(
    r"\b(?:d\.?\s*/?\s*b\.?\s*/?\s*a\.?|trading\s+as|formerly\s+known\s+as|f/k/a|also\s+known\s+as|aka)\b",
    re.IGNORECASE,
)

# Domain-style name field (the business name replaced by a bare URL,
# docs/DATA_PATTERNS_REPORT.md #4): strip the www./M/s wrapper, the TLD, and
# any trailing "| ..." fragment, leaving the glued alphanumeric blob. Doesn't
# restore word boundaries (order inside the blob is sometimes scrambled) but
# removes URL noise that otherwise pollutes character-level similarity.
_DOMAIN_STYLE_RE = re.compile(
    r"^(?:m/s\.?\s*|www\.)*([a-z0-9-]+)\.(?:com|in|org|net|co|biz|info)(?:\s*\|.*)?$",
    re.IGNORECASE,
)

_SOUNDEX_DIGITS = {
    **dict.fromkeys("bfpv", "1"),
    **dict.fromkeys("cgjkqsxz", "2"),
    **dict.fromkeys("dt", "3"),
    "l": "4",
    **dict.fromkeys("mn", "5"),
    "r": "6",
}
_SOUNDEX_SKIP = set("hw")        # same-code consonants separated by h/w collapse
_SOUNDEX_VOWELS = set("aeiouy")  # vowels separate: the same code is emitted twice

# Digit/letter "confusable" substitutions (docs/DATA_PATTERNS_REPORT.md #5):
# deliberately injected noise, not organic typos -- "1" is used for both "l"
# and "i" in different examples, so both variants are generated.
_LEET_MAPS = [
    str.maketrans({"0": "o", "1": "l", "5": "s", "3": "e", "4": "a", "7": "t", "8": "b"}),
    str.maketrans({"0": "o", "1": "i", "5": "s", "3": "e", "4": "a", "7": "t", "8": "b"}),
]


def soundex(token: str) -> str:
    """American Soundex phonetic key (4 chars: letter + 3 digits).

    Used for phonetic blocking keys in shared/blocking.py -- catches
    transliteration/typo name variants ("krishna"/"krisna" -> k625,
    "smith"/"smyth" -> s530) that exact-token blocking misses entirely.
    Returns "" for tokens with no usable letters (e.g. pure digits); callers
    should drop those.
    """
    t = token.lower()
    if not t or not t[0].isalpha():
        return ""
    first, prev = t[0], _SOUNDEX_DIGITS.get(t[0], "")
    codes = []
    for ch in t[1:]:
        if ch in _SOUNDEX_SKIP:
            continue
        if ch in _SOUNDEX_VOWELS:
            prev = ""
            continue
        code = _SOUNDEX_DIGITS.get(ch, "")
        if code and code != prev:
            codes.append(code)
        prev = code
    return (first + "".join(codes) + "000")[:4]


def deleetify_variants(token: str) -> list[str]:
    """De-leetify a token that mixes letters and digits (e.g. "c1ear" ->
    "clear", "vi1lanueva" -> "villanueva") -- see docs/DATA_PATTERNS_REPORT.md
    #5. Returns [] for tokens too short or that don't mix letter+digit, so
    callers can skip them cheaply. Callers should keep BOTH the original and
    any returned variant (as separate token/soundex candidates) so real
    alphanumeric content (e.g. a unit number embedded in a name) isn't
    silently destroyed.
    """
    if len(token) < 3:
        return []
    has_digit = any(c.isdigit() for c in token)
    has_alpha = any(c.isalpha() for c in token)
    if not (has_digit and has_alpha):
        return []
    variants = {token.translate(m) for m in _LEET_MAPS}
    variants.discard(token)
    return sorted(variants)


def strip_domain_style(name: str) -> str:
    """If `name` is literally a domain (optionally with an M/s./www. prefix
    or a trailing "| ..." fragment), strip the wrapper and TLD (see
    docs/DATA_PATTERNS_REPORT.md #4). Returns `name` unchanged otherwise.
    """
    m = _DOMAIN_STYLE_RE.match(name.strip())
    return m.group(1) if m else name


def domain_name_matches(name: str, other_name: str) -> bool:
    """True if one side is a domain-style name (see strip_domain_style)
    whose glued alphanumeric blob contains, or is contained by, the other
    side's name with spaces/punctuation removed (docs/DATA_PATTERNS_REPORT.md
    #4 -- word order inside the blob is sometimes scrambled relative to the
    real name, e.g. "privateprojectsswaraj.com" for "Swaraj Projects Private
    Limited", so containment rather than exact-token overlap is what
    recovers these). This is a scoring-time/feature helper for approaches
    that want it -- normal token-overlap blocking can't express a containment
    match, so it is not wired into shared/blocking.py.
    """
    stripped_name, stripped_other = strip_domain_style(name), strip_domain_style(other_name)
    if stripped_name == name and stripped_other == other_name:
        return False  # neither side is domain-style
    domain_blob = re.sub(r"[^a-z0-9]", "", (stripped_name if stripped_name != name else stripped_other).lower())
    other_blob = re.sub(r"[^a-z0-9]", "", (other_name if stripped_name != name else name).lower())
    if not domain_blob or not other_blob:
        return False
    return other_blob in domain_blob or domain_blob in other_blob


def geo_agreement(address_a: str, address_b: str, country: str | None = None) -> bool:
    """True if two RAW addresses share at least one normalized address word
    token (length >= 3) -- a cheap geographic-agreement signal.

    docs/DATA_PATTERNS_REPORT.md #3: 61% of a sampled singletons had an exact
    normalized-name "twin" elsewhere with a COMPLETELY different address
    (e.g. "Vanguard" in Athens TN vs unrelated "Vanguard Inc." in Massapequa
    Park NY) -- under F_0.5's 2x precision weight, letting name similarity
    alone decide a match is a real precision hazard. This is a plain helper
    for an approach's own scoring/decision code to use as a gate alongside
    name similarity; it is not wired into any approach automatically.
    """
    tokens_a = {t for t in normalize_address(address_a, country).split() if len(t) >= 3}
    tokens_b = {t for t in normalize_address(address_b, country).split() if len(t) >= 3}
    return bool(tokens_a & tokens_b)


def _dba_suffix(name: str) -> str:
    """Split off a DBA/trading-as/aka marker and keep the suffix half (the
    real business name in every example found -- docs/DATA_PATTERNS_REPORT.md
    #8). Returns `name` unchanged if no marker is found or the suffix is empty.
    """
    parts = _DBA_MARKER_RE.split(name, maxsplit=1)
    if len(parts) >= 2 and parts[1].strip():
        return parts[1].strip()
    return name


def _transliterate(text: str) -> str:
    """Best-effort ASCII transliteration of any non-ASCII script (Indic
    scripts, accented Latin, etc.) via `anyascii` -- see
    docs/DATA_PATTERNS_REPORT.md #2. No-op if the library isn't installed or
    on any failure; this must never crash the shared normalization path.
    """
    if _anyascii is None or not text:
        return text
    try:
        return _anyascii(text)
    except Exception:
        return text


_NAME_DICTIONARY: dict[str, str] = {}
_NAME_TOKEN_RE = re.compile(r"[^\s,.()\[\]&-]+")


def set_name_dictionary(dictionary: dict[str, str]) -> None:
    """Install a learned native-script -> English token map (see
    shared/name_dictionary.py); normalize_name(_series) and translate_name
    apply it before transliteration."""
    global _NAME_DICTIONARY
    _NAME_DICTIONARY = dict(dictionary)


def translate_name(name: str) -> str:
    if not _NAME_DICTIONARY or not name or not _NON_ASCII_RE.search(name):
        return name
    return _NAME_TOKEN_RE.sub(lambda m: _NAME_DICTIONARY.get(m.group(0).lower(), m.group(0)), name)


def _clean(text: str) -> str:
    t = text.lower().strip()
    t = _DEGREE_RE.sub(" ", _NUMERO_RE.sub("", t))
    if _NON_ASCII_RE.search(t):
        t = _transliterate(t).lower()
    t = _COMBINING_MARKS_PATTERN.sub("", t)
    t = _DOTTED_ABBR_RE.sub(lambda m: m.group(0).replace(".", ""), t)
    t = t.replace("&", " and ")
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def normalize_name(name: str) -> str:
    n = strip_domain_style(translate_name(name))
    n = _dba_suffix(n)
    n = _clean(n)
    for suffix in LEGAL_SUFFIXES:
        if n.endswith(" " + suffix):
            n = n[: -(len(suffix) + 1)].strip()
        if n.startswith(suffix + " "):
            n = n[len(suffix) + 1:].strip()
    return n


def normalize_address(address: str, country: str | None = None) -> str:
    a = LANDMARK_PATTERN.sub("", address.lower()).strip()
    a = PLACEHOLDER_PATTERN.sub(" ", a)
    a = _LEADING_ZEROS_RE.sub(r"\1", _clean(a))
    overrides = COUNTRY_SPECIFIC_ADDRESS_ABBREVIATIONS.get((country or "").strip().lower(), {})
    tokens = [overrides.get(tok) or ADDRESS_ABBREVIATIONS.get(tok, tok) for tok in a.split()]
    return " ".join(tokens)


def tokenize(text: str, min_len: int = 3) -> list[str]:
    return [t for t in text.split() if len(t) >= min_len and t not in STOPWORD_TOKENS]


def _transliterate_series(s):
    """Vectorized-ish _transliterate() for a pandas Series -- skips the
    (Python-level, per-value) transliteration call entirely for values with
    no non-ASCII characters (the overwhelming majority at real scale), and
    computes it once per unique remaining value (mirrors how soundex() is
    computed over unique tokens in shared/blocking.py)."""
    if _anyascii is None:
        return s
    non_ascii = s.str.contains(_NON_ASCII_RE, regex=True, na=False)
    if not non_ascii.any():
        return s
    uniq = s[non_ascii].unique()
    mapping = {v: _transliterate(v) for v in uniq}
    return s.where(~non_ascii, s.map(mapping))


def _strip_domain_style_series(names):
    extracted = names.str.strip().str.extract(_DOMAIN_STYLE_RE, expand=True)[0]
    return extracted.where(extracted.notna(), names)


def _dba_suffix_series(names):
    has_marker = names.str.contains(_DBA_MARKER_RE, regex=True, na=False)
    if not has_marker.any():
        return names
    subset = names[has_marker]
    parts = subset.str.split(_DBA_MARKER_RE, n=1, regex=True)
    suffixes = parts.apply(lambda p: p[1].strip() if len(p) >= 2 and p[1].strip() else None)
    replacement = suffixes.where(suffixes.notna(), subset)
    return names.where(~has_marker, replacement)


def normalize_name_series(names):
    """Vectorized equivalent of normalize_name() for a pandas Series.

    At millions-of-rows scale, a Python-level .apply(normalize_name) is far
    slower than pandas' vectorized .str methods -- use this for bulk
    preprocessing, and normalize_name() for one-off/scoring-time calls.
    """
    import re as _re

    if _NAME_DICTIONARY:
        non_ascii = names.str.contains(_NON_ASCII_RE, regex=True, na=False)
        if non_ascii.any():
            uniq = names[non_ascii].unique()
            names = names.where(~non_ascii, names.map({v: translate_name(v) for v in uniq}))
    s = _strip_domain_style_series(names)
    s = _dba_suffix_series(s)
    s = s.str.lower().str.strip()
    s = s.str.replace(_NUMERO_RE, "", regex=True).str.replace(_DEGREE_RE, " ", regex=True)
    s = _transliterate_series(s).str.lower()
    s = s.str.replace(_COMBINING_MARKS_PATTERN, "", regex=True)
    s = s.str.replace(_DOTTED_ABBR_RE, lambda m: m.group(0).replace(".", ""), regex=True)
    s = s.str.replace("&", " and ", regex=False)
    s = s.str.replace(r"[^\w\s]", " ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    for suffix in LEGAL_SUFFIXES:
        end_pattern = r"\s" + _re.escape(suffix) + r"$"
        s = s.str.replace(end_pattern, "", regex=True)
        start_pattern = r"^" + _re.escape(suffix) + r"\s"
        s = s.str.replace(start_pattern, "", regex=True)
    return s


def normalize_address_series(addresses, countries=None):
    """Vectorized equivalent of normalize_address() for a pandas Series.

    `countries` (an aligned Series, optional) resolves state codes that mean
    a different place depending on country -- see
    COUNTRY_SPECIFIC_ADDRESS_ABBREVIATIONS.
    """
    a = addresses.str.lower().str.replace(LANDMARK_PATTERN, "", regex=True).str.strip()
    a = a.str.replace(PLACEHOLDER_PATTERN, " ", regex=True)
    a = a.str.replace(_NUMERO_RE, "", regex=True).str.replace(_DEGREE_RE, " ", regex=True)
    a = _transliterate_series(a).str.lower()
    a = a.str.replace(_COMBINING_MARKS_PATTERN, "", regex=True)
    a = a.str.replace(_DOTTED_ABBR_RE, lambda m: m.group(0).replace(".", ""), regex=True)
    a = a.str.replace("&", " and ", regex=False)
    a = a.str.replace(r"[^\w\s]", " ", regex=True)
    a = a.str.replace(r"\s+", " ", regex=True).str.strip()
    a = a.str.replace(_LEADING_ZEROS_RE, r"\1", regex=True)
    # country overrides first, matching normalize_address(): "st" must become
    # "saint" for France before the generic pass turns it into "street"
    if countries is not None:
        norm_countries = countries.astype(str).str.strip().str.lower()
        for country_key, overrides in COUNTRY_SPECIFIC_ADDRESS_ABBREVIATIONS.items():
            mask = (norm_countries == country_key).to_numpy()
            if not mask.any():
                continue
            a = a.copy()
            a[mask] = a[mask].str.replace(
                _COUNTRY_ABBR_RES[country_key], lambda m, o=overrides: o[m.group(0)], regex=True,
            )
    return a.str.replace(_ADDRESS_ABBR_RE, lambda m: ADDRESS_ABBREVIATIONS[m.group(0)], regex=True)
