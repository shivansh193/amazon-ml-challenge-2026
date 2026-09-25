"""Text normalization shared across approaches that work on raw name/address
strings (currently approach 1; approach 2's feature engineering can reuse
this too instead of re-deriving its own normalization).
"""
import re

LEGAL_SUFFIXES = [
    "private limited", "pvt ltd", "pte ltd",
    "limited", "ltd", "incorporated", "inc", "corporation", "corp",
    "llc", "llp", "co", "company", "gmbh", "sarl", "sas", "pvt",
]

ADDRESS_ABBREVIATIONS = {
    "rd": "road", "st": "street", "ave": "avenue", "blvd": "boulevard",
    "apt": "apartment", "bldg": "building", "fl": "floor", "flr": "floor",
    "ln": "lane", "dr": "drive", "ct": "court", "pl": "place",
    "hwy": "highway", "sq": "square", "ste": "suite",
    "n": "north", "s": "south", "e": "east", "w": "west",
}

# landmark-style filler that carries no matching signal ("near sbi atm", "opp city mall")
LANDMARK_PATTERN = re.compile(r"\b(near|opp|opposite|behind|next to)\b.*")

STOPWORD_TOKENS = {"the", "and", "of", "a", "an", "in", "at"}


def _clean(text: str) -> str:
    t = text.lower().strip()
    t = t.replace("&", " and ")
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def normalize_name(name: str) -> str:
    n = _clean(name)
    for suffix in LEGAL_SUFFIXES:
        if n.endswith(" " + suffix):
            n = n[: -(len(suffix) + 1)].strip()
    return n


def normalize_address(address: str) -> str:
    a = LANDMARK_PATTERN.sub("", address.lower()).strip()
    a = _clean(a)
    tokens = [ADDRESS_ABBREVIATIONS.get(tok, tok) for tok in a.split()]
    return " ".join(tokens)


def tokenize(text: str, min_len: int = 3) -> list[str]:
    return [t for t in text.split() if len(t) >= min_len and t not in STOPWORD_TOKENS]


def normalize_name_series(names):
    """Vectorized equivalent of normalize_name() for a pandas Series.

    At millions-of-rows scale, a Python-level .apply(normalize_name) is far
    slower than pandas' vectorized .str methods -- use this for bulk
    preprocessing, and normalize_name() for one-off/scoring-time calls.
    """
    import re as _re

    s = names.str.lower().str.strip()
    s = s.str.replace("&", " and ", regex=False)
    s = s.str.replace(r"[^\w\s]", " ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    for suffix in LEGAL_SUFFIXES:
        pattern = r"\s" + _re.escape(suffix) + r"$"
        s = s.str.replace(pattern, "", regex=True)
    return s


def normalize_address_series(addresses):
    """Vectorized equivalent of normalize_address() for a pandas Series."""
    a = addresses.str.lower().str.replace(LANDMARK_PATTERN, "", regex=True).str.strip()
    a = a.str.replace("&", " and ", regex=False)
    a = a.str.replace(r"[^\w\s]", " ", regex=True)
    a = a.str.replace(r"\s+", " ", regex=True).str.strip()
    # expand abbreviations token-by-token (still vectorized: one regex pass per abbrev)
    for abbr, full in ADDRESS_ABBREVIATIONS.items():
        a = a.str.replace(rf"\b{abbr}\b", full, regex=True)
    return a
