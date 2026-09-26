"""Dependency-free smoke tests for eval.py / submission.py, so the harness is
verified before the real dataset arrives. Run with:

    python -m shared.tests
"""
import tempfile
from pathlib import Path

from shared.eval import f_beta_for_entity, macro_f_beta
from shared.submission import write_matching_results
from shared.text_utils import (
    deleetify_variants,
    domain_name_matches,
    geo_agreement,
    normalize_address,
    normalize_address_series,
    normalize_name,
    normalize_name_series,
    soundex,
    strip_domain_style,
)


def test_f_beta_for_entity():
    # perfect match
    assert f_beta_for_entity({"a", "b"}, {"a", "b"}) == 1.0
    # correct singleton
    assert f_beta_for_entity(set(), set()) == 1.0
    # false positive on a true singleton -> 0
    assert f_beta_for_entity({"a"}, set()) == 0.0
    # missed everything -> 0
    assert f_beta_for_entity(set(), {"a"}) == 0.0
    # partial: matches the worked example in the problem statement
    score = f_beta_for_entity({"S2-00047", "S2-00193", "S3-00812"}, {"S2-00047", "S3-00812"})
    assert abs(score - 0.714) < 0.001, score


def test_macro_f_beta():
    truth = {"s1": {"a"}, "s2": set()}
    predictions = {"s1": {"a"}, "s2": set()}
    assert macro_f_beta(predictions, truth) == 1.0

    predictions_bad = {"s1": set(), "s2": {"x"}}
    assert macro_f_beta(predictions_bad, truth) == 0.0


def test_write_matching_results_covers_all_ids_and_dedupes():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "matching_results.tsv"
        write_matching_results(
            path,
            matches={"S1-1": ["S2-1", "S2-1", "S3-1"]},  # dup on purpose
            all_source1_ids=["S1-1", "S1-2"],  # S1-2 has no predicted matches
        )
        text = path.read_text()
        lines = text.strip().split("\n")
        assert lines[0] == "source1_entity_id\tmatched_entity_ids"
        rows = dict(line.split("\t") if "\t" in line else (line, "") for line in lines[1:])
        assert rows["S1-2"] == ""
        assert set(rows["S1-1"].split(",")) == {"S2-1", "S3-1"}


def test_soundex():
    # classic Soundex reference values
    assert soundex("robert") == "r163"
    assert soundex("rupert") == "r163"
    # transliteration/typo variants collapse to the same key
    assert soundex("krishna") == soundex("krisna")
    assert soundex("smith") == soundex("smyth")
    # same code across h/w collapses, across vowels repeats
    assert soundex("ashcraft") == "a261"
    # no usable letters -> empty key, callers drop it
    assert soundex("78432") == ""
    assert soundex("") == ""
    # always 4 chars
    assert len(soundex("lee")) == 4


def test_read_id_map_and_merge_round_trip():
    """read_id_map + merge_candidates: base-first, dedupe, cap per entity."""
    from shared.blocking import merge_candidates
    from shared.submission import read_id_map, write_candidate_pairs

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate_pairs.tsv"
        write_candidate_pairs(
            path, {"S1-1": ["S2-1"], "S1-2": []}, ["S1-1", "S1-2"],
        )
        loaded = read_id_map(path)
        assert loaded == {"S1-1": ["S2-1"], "S1-2": []}, loaded

    # base ordering preserved, extras appended and deduped
    merged = merge_candidates({"S1-1": ["S2-9"], "S1-2": []}, loaded, max_candidates=20)
    assert merged["S1-1"] == ["S2-9", "S2-1"], merged
    assert merged["S1-2"] == [], merged
    assert set(merged.keys()) == {"S1-1", "S1-2"}, set(merged.keys())

    # hard cap is honored even when extras overflow
    big_extras = {f"S-{i}" for i in range(50)}
    capped = merge_candidates({"S1-1": []}, {"S1-1": list(big_extras)}, max_candidates=20)
    assert len(capped["S1-1"]) == 20, capped


def test_capped_join_chunking_matches_single_pass():
    import random
    import pandas as pd
    from shared.blocking import _capped_join

    rng = random.Random(0)
    toks = [f"t{i}" for i in range(15)]

    def frame(prefix, n):
        rows = [(f"{prefix}{i}", tok, rng.choice(["in", "us"]))
                for i in range(n) for tok in rng.sample(toks, 3)]
        return pd.DataFrame(rows, columns=["entity_id", "token", "country"])

    s1, other = frame("A", 40), frame("B", 200)
    args = (s1, other, 50, 5, 0.0)
    whole = _capped_join(*args, max_join_rows=10**12)
    chunked = _capped_join(*args, max_join_rows=1)
    assert len(whole) > 0
    as_set = lambda df: set(map(tuple, df.to_numpy()))
    assert as_set(chunked) == as_set(whole), (len(chunked), len(whole))


def test_exclusive_assignment_keeps_each_record_under_its_best_s1():
    from shared.submission import exclusive_assignment

    scored = {
        "A": [("x", 0.9), ("y", 0.4)],
        "B": [("x", 0.7), ("z", 0.8)],
        "C": [("y", 0.6)],
    }
    out = exclusive_assignment(scored)
    assert out == {"A": [("x", 0.9)], "B": [("z", 0.8)], "C": [("y", 0.6)]}, out
    assert exclusive_assignment({}) == {}


def test_state_abbreviation_expansion_matches_spelled_out():
    """docs/DATA_PATTERNS_REPORT.md #1."""
    a = normalize_address("2932 Cornwall Road, Unit APARTMENT 2, Dundalk, MD", "us")
    b = normalize_address("Cornwall Road, Unit Apartment 2, Dundalk, Maryland", "us")
    assert "maryland" in a.split() and "maryland" in b.split(), (a, b)
    a = normalize_address("Pl.no. 32, Krishnagiri, Dharmapuri, UP", "india")
    b = normalize_address("Pl.No. 32, Krishnagiri, Dharmapuri, Uttar Pradesh", "india")
    assert a == b, (a, b)


def test_state_code_disambiguated_by_country():
    """TN means Tennessee in the US, Tamil Nadu in India -- docs/DATA_PATTERNS_REPORT.md #1."""
    us = normalize_address("123 Main St, Nashville, TN", "us")
    india = normalize_address("Pl.no. 32, Krishnagiri, Dharmapuri, TN", "india")
    assert "tennessee" in us.split() and "tamil" in india.split(), (us, india)
    # base ADDRESS_ABBREVIATIONS pass must NOT resolve these without a country
    unknown = normalize_address("123 Main St, Somewhere, TN")
    assert "tn" in unknown.split(), unknown


def test_native_script_name_survives_as_one_intact_token():
    """docs/DATA_PATTERNS_REPORT.md #2 -- was shattering into single letters."""
    n = normalize_name("नॉर्थ इन्वेस्टमेंट")
    assert " " not in n.strip() or len(n.split()) <= 3, n
    assert len(n) > 3, n


def test_business_name_collisions_flagged_by_geo_agreement():
    """docs/DATA_PATTERNS_REPORT.md #3: same name, different city -> no address overlap."""
    assert not geo_agreement("100 Main St, Athens, TN", "5 Elm Ave, Massapequa Park, NY", "us")
    assert geo_agreement("100 Main St, Athens, TN", "200 Oak Rd, Athens, TN", "us")


def test_domain_style_name_stripped_and_matched_by_containment():
    """docs/DATA_PATTERNS_REPORT.md #4."""
    assert strip_domain_style("castleexpresstactical.com") == "castleexpresstactical"
    assert strip_domain_style("Castle Express Tactical Inc") == "Castle Express Tactical Inc"
    assert domain_name_matches("Castle Express Tactical Inc", "castleexpresstactical.com")
    assert not domain_name_matches("Castle Express Tactical Inc", "Unrelated Business LLC")


def test_deleetify_recovers_digit_letter_confusables():
    """docs/DATA_PATTERNS_REPORT.md #5."""
    assert "clear" in deleetify_variants("c1ear")
    assert "villanueva" in [v.lower() for v in deleetify_variants("Vi1lanueva")]
    assert deleetify_variants("ab") == []  # too short
    assert deleetify_variants("hello") == []  # no digit


def test_dotted_legal_suffixes_stripped_prefix_and_suffix():
    """docs/DATA_PATTERNS_REPORT.md #6."""
    assert normalize_name("Allyson's Fitness, LLC") == normalize_name("ALLYSON'S FITNESS, L.L.C.")
    assert normalize_name("Foot & Ankle Physicians LLC") == normalize_name("L.L.C. Foot & Ankle Physicians")
    assert normalize_name("United World") == normalize_name("United World P.C.")


def test_private_ltd_suffix_recognized():
    """docs/DATA_PATTERNS_REPORT.md #7."""
    assert normalize_name("Technology Developers Private Limited") == normalize_name("TECHNOLOGY DEVELOPERS PRIVATE LTD")


def test_dba_marker_keeps_real_suffix_name():
    """docs/DATA_PATTERNS_REPORT.md #8."""
    assert normalize_name("Cirazeta D.B.A. Innovative Marine Partners Inc") == normalize_name("Innovative Marine Partners Inc")
    assert normalize_name("Onyxorbi DBA: Rev It Up Tattoo Inc") == normalize_name("Rev It Up Tattoo Inc")


def test_short_digit_address_tokens_join_the_word_pool():
    """docs/DATA_PATTERNS_REPORT.md #9."""
    import pandas as pd
    from shared.blocking import _explode_address_word_tokens

    records = pd.DataFrame({
        "entity_id": ["A"], "country": ["india"], "address": ["plot 32 krishnagiri"],
    })
    tokens = set(_explode_address_word_tokens(records)["token"])
    assert "32" in tokens, tokens
    # a long digit token must still be excluded here (handled by the digit pass)
    records2 = pd.DataFrame({
        "entity_id": ["A"], "country": ["us"], "address": ["1234 main street"],
    })
    tokens2 = set(_explode_address_word_tokens(records2)["token"])
    assert "1234" not in tokens2, tokens2


def test_placeholder_tokens_stripped_from_address():
    """docs/DATA_PATTERNS_REPORT.md #10."""
    a = normalize_address("628 King Avenue, Waukomis, Oklahoma, N/A")
    assert "n" not in a.split() and "a" not in a.split() and "na" not in a.split(), a
    b = normalize_address("628 King Avenue, Waukomis, Oklahoma, null")
    assert "null" not in b.split(), b


def test_unseen_country_gets_generic_normalization_only():
    """Country is an open set; the test set has a country (France) absent from
    train. State codes of train countries must not leak into other countries'
    text: country-blind, US codes turned "DE LA" into "delaware louisiana"."""
    for country in ("france", "some-unseen-country", None):
        a = normalize_address("246 A BD. DE LA RÉPUBLIQUE, Dunkerque", country).split()
        assert "delaware" not in a and "louisiana" not in a, (country, a)
        assert {"de", "la", "republique"} <= set(a), (country, a)
    assert "maryland" in normalize_address("Cornwall Road, Dundalk, MD", "us").split()
    assert "karnataka" in normalize_address("Indiranagar, Bangalore, KA", "india").split()


def test_numero_sign_keeps_house_number():
    """"N°19" transliterated to "ndeg19", losing the number as a token."""
    assert normalize_address("N°19 R DAUZATS, BORDEAUX").split()[0] == "19"
    assert normalize_address("nº 5 Main St").split()[0] == "5"


def test_more_legal_forms_stripped():
    assert normalize_name("Rue Maternelle EURL") == normalize_name("Rue Maternelle") == "rue maternelle"
    assert normalize_name("Centre Hospitalier Saint Gin SASU") == "centre hospitalier saint gin"


def test_leading_zeros_stripped_from_address_numbers():
    """Real train pair: "4789 Sandra Lane" vs "004789 Sandra Ln"."""
    assert normalize_address("4789 Sandra Lane, MN", "us").split()[0] == "4789"
    assert normalize_address("004789 Sandra Ln, Minnesota", "us").split()[0] == "4789"
    assert "2145" in normalize_address("Khasra No. 02145/3/2, Neemuch", "india").split()
    assert normalize_address("0 main st").split()[0] == "0"


def test_char_blocking_retrieves_typo_that_word_blocking_misses():
    """Real noise pattern: "Cfusotm" for "Custom", zero-padded house number.
    The typo'd record shares only common words with its S1 entity."""
    import pandas as pd
    from shared.blocking import block_candidates
    from shared.char_blocking import char_block_candidates

    cols = ["entity_id", "business_name", "business_address", "country"]
    s1 = pd.DataFrame([("A", "Richey Custom Express LLC", "4789 Sandra Lane, White Bear Lake, MN", "US")], columns=cols)
    fillers = [(f"f{i}", f"Express Delivery {i}", "Main Street, St Paul, Minnesota", "US") for i in range(60)]
    s2 = pd.DataFrame([("r", "Richey Cfusotm Expres LLC", "004789 Sandra Ln, Minnesota", "US")] + fillers, columns=cols)
    s3 = pd.DataFrame(columns=cols)

    chars = char_block_candidates(s1, s2, s3, max_candidates=1)
    assert chars["A"] == ["r"], chars


def test_char_blocking_targeted_passes_for_missing_address_and_indic_name():
    """Real misses: "GILLI SOILEAU MUNIYIELD LLC" with an empty address, and a
    Devanagari name at the S1 entity's exact address. With k=1 the main
    name+address pass prefers a same-address or same-name distractor; the
    targeted passes add the true record."""
    import pandas as pd
    from shared.char_blocking import char_block_candidates

    cols = ["entity_id", "business_name", "business_address", "country"]
    s1 = pd.DataFrame([
        ("A", "Gilli Soileau Muniyield LLC", "6611 29th Avenue, Kenosha, WI", "US"),
        ("B", "Bombay Investment Pvt Ltd", "E-287, Greater Kailash, New Delhi", "India"),
    ], columns=cols)
    s2 = pd.DataFrame([
        ("rA", "GILLI SOILEAU MUNIYIELD LLC", "", "US"),
        ("dA", "Kenosha Hardware", "6611 29th Avenue, Kenosha, WI", "US"),
        ("rB", "बॉम्बे इन्वेस्टमेंट प्रा. लि.", "E-287, Greater Kailash, New Delhi", "India"),
        ("dB", "Bombay Investment Pvt Ltd", "E-287, Greater Kailash, New Delhi", "India"),
    ], columns=cols)
    s3 = pd.DataFrame(columns=cols)

    main_only = char_block_candidates(s1, s2, s3, max_candidates=1, extra_k=0)
    assert main_only == {"A": ["dA"], "B": ["dB"]}, main_only
    both = char_block_candidates(s1, s2, s3, max_candidates=1, extra_k=1)
    assert "rA" in both["A"] and "rB" in both["B"], both


def test_reverse_pass_recovers_record_crowded_out_by_forward_cap():
    """Forward ranking for A prefers n1 (shares A's rare name word "widgets");
    the true record r only shares A's address words, which are common on the
    record side. Ranked from r's side, A is clearly r's best S1 entity."""
    import pandas as pd
    from shared.blocking import block_candidates

    cols = ["entity_id", "business_name", "business_address", "country"]
    s1 = pd.DataFrame([
        ("A", "zephyr widgets", "oak lane", "US"),
        ("C", "zephyr widgets", "pine road", "US"),
    ], columns=cols)
    s2 = pd.DataFrame(
        [("n1", "zephyr widgets", "pine road", "US"), ("r", "zephyr", "oak lane", "US")]
        + [(f"f{i}", f"filler{i}", "oak lane", "US") for i in range(5)],
        columns=cols,
    )
    s3 = pd.DataFrame(columns=cols)

    forward = block_candidates(s1, s2, s3, max_candidates=1, use_phonetic=False)
    assert forward["A"] == ["n1"], forward
    both = block_candidates(s1, s2, s3, max_candidates=1, use_phonetic=False, reverse_top_k=1)
    assert both["A"] == ["r"], both


def test_name_address_row_and_series_normalization_agree():
    """The vectorized *_series functions duplicate _clean()'s logic rather
    than calling it (required for real-scale performance) -- this guards
    against the two paths drifting apart on any of the fixes above."""
    import pandas as pd

    names = pd.Series([
        "Allyson's Fitness, LLC", "L.L.C. Foot & Ankle Physicians",
        "castleexpresstactical.com", "Cirazeta D.B.A. Innovative Marine Partners Inc",
        "नॉर्थ इन्वेस्टमेंट",
        "TECHNOLOGY DEVELOPERS PRIVATE LTD",
    ])
    row_wise = [normalize_name(n) for n in names]
    vectorized = list(normalize_name_series(names))
    assert row_wise == vectorized, list(zip(row_wise, vectorized))

    addresses = pd.Series([
        "2932 Cornwall Road, Unit APARTMENT 2, Dundalk, MD",
        "Pl.no. 32, Krishnagiri, Dharmapuri, TN",
        "628 King Avenue, Waukomis, Oklahoma, N/A",
        "004789 Sandra Ln, Minnesota, ST PAUL",
        "246 A BD. DE LA RÉPUBLIQUE, St Etienne, R DAUZATS",
    ])
    countries = pd.Series(["us", "india", "us", "us", "france"])
    row_wise_a = [normalize_address(a, c) for a, c in zip(addresses, countries)]
    vectorized_a = list(normalize_address_series(addresses, countries))
    assert row_wise_a == vectorized_a, list(zip(row_wise_a, vectorized_a))


if __name__ == "__main__":
    test_f_beta_for_entity()
    test_macro_f_beta()
    test_write_matching_results_covers_all_ids_and_dedupes()
    test_soundex()
    test_read_id_map_and_merge_round_trip()
    test_capped_join_chunking_matches_single_pass()
    test_exclusive_assignment_keeps_each_record_under_its_best_s1()
    test_state_abbreviation_expansion_matches_spelled_out()
    test_state_code_disambiguated_by_country()
    test_native_script_name_survives_as_one_intact_token()
    test_business_name_collisions_flagged_by_geo_agreement()
    test_domain_style_name_stripped_and_matched_by_containment()
    test_deleetify_recovers_digit_letter_confusables()
    test_dotted_legal_suffixes_stripped_prefix_and_suffix()
    test_private_ltd_suffix_recognized()
    test_dba_marker_keeps_real_suffix_name()
    test_short_digit_address_tokens_join_the_word_pool()
    test_placeholder_tokens_stripped_from_address()
    test_unseen_country_gets_generic_normalization_only()
    test_numero_sign_keeps_house_number()
    test_more_legal_forms_stripped()
    test_leading_zeros_stripped_from_address_numbers()
    test_char_blocking_retrieves_typo_that_word_blocking_misses()
    test_char_blocking_targeted_passes_for_missing_address_and_indic_name()
    test_reverse_pass_recovers_record_crowded_out_by_forward_cap()
    test_name_address_row_and_series_normalization_agree()
    print("all shared/tests.py checks passed")
