"""
Analyze whether phone numbers, postal/PIN codes, or website domains appear
EMBEDDED as substrings inside `business_name` / `business_address` (there is
no separate phone/website/postal_code column in this dataset), and if so how
precise they'd be as a hard blocking key / feature.

Methodology mirrors docs/DATA_PATTERNS_REPORT.md:
  - Union-Find over train_ground_truth.tsv gives an exact "same real entity"
    cluster id for every entity_id that appears in ground truth.
  - Extract candidate phone / postal / domain substrings from source1/2/3
    business_name + business_address (full corpus, not just a sample).
  - Build inverted indices token -> [entity_ids]. For every token shared by
    >=2 entities, check via the Union-Find clusters whether the sharing
    entities are actually the same real business (true match) or not (would
    be a FALSE positive if this token were used as a hard blocking key).
  - Separately, on a stratified true-pair sample (same recipe as
    DATA_PATTERNS_REPORT.md: 1600 US + 1600 India source1 entities with a
    match, expanded to all their true pairs), measure what fraction of real
    true pairs actually share each token type at all (recall side).

Runs in a few minutes on CPU. Writes docs/IDENTIFIER_SIGNALS_REPORT.md.
"""
import csv
import os
import random
import re
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "dataset", "train")
OUT_MD = os.path.join(ROOT, "docs", "IDENTIFIER_SIGNALS_REPORT.md")

random.seed(1234)

# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------
# Phone-like: classic 3-3-4 grouping (optionally parenthesized area code, with
# separators -, ., space, and an optional 1-4 digit extension), OR any bare
# contiguous run of 7-15 digits (no separators). Deliberately permissive per
# task spec ("sequences of 7-15 digits, possibly with separators").
PHONE_RE = re.compile(
    r"(?<!\d)(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?:[-.\s]?\d{1,4})?|\d{7,15})(?!\d)"
)

POSTAL_US_RE = re.compile(r"(?<!\d)\d{5}(?:-\d{4})?(?!\d)")
POSTAL_IN_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")

DOMAIN_RE = re.compile(
    r"\b(?:www\.)?[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:com|in|org|net|co|biz|info)\b",
    re.IGNORECASE,
)

MAX_ENTITIES_PER_TOKEN_STORE = 400  # cap memory for very common tokens (reservoir-ish)
MAX_PAIRS_PER_TOKEN_CHECKED = 60    # cap pairwise collision checks per token


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Union-Find over ground truth (exact "same real business" clusters)
# ---------------------------------------------------------------------------
class UnionFind:
    __slots__ = ("parent",)

    def __init__(self):
        self.parent = {}

    def find(self, x):
        parent = self.parent
        if x not in parent:
            parent[x] = x
            return x
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def build_union_find(gt_path):
    uf = UnionFind()
    n_rows = 0
    n_true_pairs_total = 0
    with open(gt_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        for row in reader:
            n_rows += 1
            if len(row) < 2 or not row[0]:
                continue
            s1_id = row[0]
            matched = row[1].split(",") if row[1] else []
            matched = [m for m in matched if m]
            if not matched:
                continue
            for m in matched:
                uf.union(s1_id, m)
                n_true_pairs_total += 1
            if n_rows % 500000 == 0:
                log(f"  union-find: {n_rows} GT rows processed")
    log(f"Union-Find built: {n_rows} GT rows, {n_true_pairs_total} S1<->S2/S3 edges, "
        f"{len(uf.parent)} entities registered")
    return uf


# ---------------------------------------------------------------------------
# Load a source file (entity_id, business_name, business_address, country)
# ---------------------------------------------------------------------------
def load_source(path):
    ids, names, addrs, countries = [], [], [], []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        idx = {c: i for i, c in enumerate(header)}
        for row in reader:
            try:
                ids.append(row[idx["entity_id"]])
                names.append(row[idx["business_name"]] if idx["business_name"] < len(row) else "")
                addrs.append(row[idx["business_address"]] if idx["business_address"] < len(row) else "")
                countries.append(row[idx["country"]] if idx["country"] < len(row) else "")
            except IndexError:
                ids.append(row[0] if row else "")
                names.append("")
                addrs.append("")
                countries.append("")
    return ids, names, addrs, countries


def extract_phone_tokens(text):
    if not text:
        return set()
    out = set()
    for m in PHONE_RE.findall(text):
        digits = re.sub(r"\D", "", m)
        if 7 <= len(digits) <= 15:
            out.add(digits)
    return out


def extract_postal_tokens(addr, country):
    if not addr:
        return set()
    out = set()
    c = (country or "").strip().lower()
    if c == "us":
        for m in POSTAL_US_RE.findall(addr):
            out.add(m)
    elif c == "india":
        for m in POSTAL_IN_RE.findall(addr):
            out.add(m)
    else:
        for m in POSTAL_US_RE.findall(addr):
            out.add(m)
        for m in POSTAL_IN_RE.findall(addr):
            out.add(m)
    return out


def extract_domain_tokens(name):
    if not name:
        return set()
    out = set()
    for m in DOMAIN_RE.findall(name):
        pass
    for m in DOMAIN_RE.finditer(name):
        tok = m.group(0).lower()
        if tok.startswith("www."):
            tok = tok[4:]
        out.add(tok)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    log("Building Union-Find over ground truth...")
    uf = build_union_find(os.path.join(DATA_DIR, "train_ground_truth.tsv"))

    sources = {}
    for label, fname in [("S1", "train_source1.tsv"), ("S2", "train_source2.tsv"), ("S3", "train_source3.tsv")]:
        log(f"Loading {fname}...")
        sources[label] = load_source(os.path.join(DATA_DIR, fname))
        log(f"  {len(sources[label][0])} rows loaded")

    # entity_id -> tokens per type, entity_id -> (source_label, name, addr, country)
    entity_tokens = {}  # entity_id -> {'phone': set, 'postal': set, 'domain': set}
    entity_meta = {}    # entity_id -> (source_label, name, addr, country)

    inv_index = {
        "phone": defaultdict(list),
        "postal": defaultdict(list),
        "domain": defaultdict(list),
    }

    log("Extracting identifier-like substrings from all 3 sources...")
    for label, (ids, names, addrs, countries) in sources.items():
        n = len(ids)
        for i in range(n):
            eid = ids[i]
            name = names[i]
            addr = addrs[i]
            country = countries[i]
            phone = extract_phone_tokens(name) | extract_phone_tokens(addr)
            postal = extract_postal_tokens(addr, country)
            domain = extract_domain_tokens(name)
            if not phone and not postal and not domain:
                continue
            entity_tokens[eid] = {"phone": phone, "postal": postal, "domain": domain}
            entity_meta[eid] = (label, name, addr, country)
            for tok in phone:
                lst = inv_index["phone"][tok]
                if len(lst) < MAX_ENTITIES_PER_TOKEN_STORE:
                    lst.append(eid)
            for tok in postal:
                lst = inv_index["postal"][tok]
                if len(lst) < MAX_ENTITIES_PER_TOKEN_STORE:
                    lst.append(eid)
            for tok in domain:
                lst = inv_index["domain"][tok]
                if len(lst) < MAX_ENTITIES_PER_TOKEN_STORE:
                    lst.append(eid)
            if (i + 1) % 1000000 == 0:
                log(f"  {label}: {i+1}/{n} rows extracted (elapsed {time.time()-t0:.0f}s)")
    log(f"Extraction done. entities with >=1 token: {len(entity_tokens)} "
        f"(elapsed {time.time()-t0:.0f}s)")

    for typ in ("phone", "postal", "domain"):
        n_tokens = len(inv_index[typ])
        n_entities_with = sum(1 for e in entity_tokens.values() if e[typ])
        log(f"  {typ}: {n_tokens} distinct tokens, {n_entities_with} entities carrying >=1")

    # -----------------------------------------------------------------
    # (a) Recall side: stratified true-pair sample, same recipe as
    #     DATA_PATTERNS_REPORT.md (1600 US + 1600 India source1 entities
    #     with a match, expanded to all true pairs).
    # -----------------------------------------------------------------
    log("Building stratified true-pair sample (recall side)...")
    gt_path = os.path.join(DATA_DIR, "train_ground_truth.tsv")
    s1_meta = {eid: (name, addr, country) for eid, (label, name, addr, country) in entity_meta.items() if label == "S1"}
    # Need country for ALL s1 entities (not just those with tokens) to stratify sampling correctly.
    s1_ids, s1_names, s1_addrs, s1_countries = sources["S1"]
    s1_country_by_id = dict(zip(s1_ids, s1_countries))

    us_candidates = []
    india_candidates = []
    with open(gt_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            if len(row) < 2 or not row[1]:
                continue
            s1_id = row[0]
            c = (s1_country_by_id.get(s1_id) or "").strip().lower()
            if c == "us":
                us_candidates.append((s1_id, row[1]))
            elif c == "india":
                india_candidates.append((s1_id, row[1]))

    random.shuffle(us_candidates)
    random.shuffle(india_candidates)
    SAMPLE_N = 1600
    us_sample = us_candidates[:SAMPLE_N]
    india_sample = india_candidates[:SAMPLE_N]
    log(f"  US candidates: {len(us_candidates)}, sampled {len(us_sample)}; "
        f"India candidates: {len(india_candidates)}, sampled {len(india_sample)}")

    def build_true_pairs(sample):
        pairs = []
        for s1_id, matched_str in sample:
            for m in matched_str.split(","):
                if m:
                    pairs.append((s1_id, m))
        return pairs

    us_pairs = build_true_pairs(us_sample)
    india_pairs = build_true_pairs(india_sample)
    all_true_pairs = [(p, "US") for p in us_pairs] + [(p, "India") for p in india_pairs]
    log(f"  Total true pairs in sample: {len(all_true_pairs)} ({len(us_pairs)} US, {len(india_pairs)} India)")

    def shares_token(eid_a, eid_b, typ):
        ta = entity_tokens.get(eid_a, {}).get(typ, set())
        tb = entity_tokens.get(eid_b, {}).get(typ, set())
        return bool(ta & tb)

    recall_counts = {"phone": {"US": 0, "India": 0}, "postal": {"US": 0, "India": 0}, "domain": {"US": 0, "India": 0}}
    recall_examples = {"phone": [], "postal": [], "domain": []}
    for (a, b), country_group in all_true_pairs:
        for typ in ("phone", "postal", "domain"):
            if shares_token(a, b, typ):
                recall_counts[typ][country_group] += 1
                if len(recall_examples[typ]) < 5:
                    ma = entity_meta.get(a)
                    mb = entity_meta.get(b)
                    shared = entity_tokens[a][typ] & entity_tokens[b][typ]
                    recall_examples[typ].append((a, b, ma, mb, shared))

    # -----------------------------------------------------------------
    # (b) Precision / false-collision side: for tokens shared by >=2
    #     entities, use Union-Find clusters to check true-match rate.
    # -----------------------------------------------------------------
    log("Computing collision precision per identifier type (this is the 'gate')...")
    collision_stats = {}
    collision_fp_examples = {"phone": [], "postal": [], "domain": []}
    collision_tp_examples = {"phone": [], "postal": [], "domain": []}

    for typ in ("phone", "postal", "domain"):
        n_true_match_pairs = 0
        n_false_match_pairs = 0
        n_tokens_checked = 0
        n_tokens_pure_true = 0
        n_tokens_pure_false = 0
        n_tokens_mixed = 0
        for tok, eids in inv_index[typ].items():
            if len(eids) < 2:
                continue
            n_tokens_checked += 1
            # dedup (in case same entity produced token twice, shouldn't happen)
            uniq_eids = list(dict.fromkeys(eids))
            if len(uniq_eids) > 40:
                # very common token (e.g. a generic 5-digit ZIP): sample pairs
                sample_eids = random.sample(uniq_eids, 40)
            else:
                sample_eids = uniq_eids
            pairs_checked_this_token = 0
            token_true = 0
            token_false = 0
            for i in range(len(sample_eids)):
                if pairs_checked_this_token >= MAX_PAIRS_PER_TOKEN_CHECKED:
                    break
                for j in range(i + 1, len(sample_eids)):
                    if pairs_checked_this_token >= MAX_PAIRS_PER_TOKEN_CHECKED:
                        break
                    a, b = sample_eids[i], sample_eids[j]
                    if a == b:
                        continue
                    same_cluster = uf.find(a) == uf.find(b)
                    pairs_checked_this_token += 1
                    if same_cluster:
                        n_true_match_pairs += 1
                        token_true += 1
                        if len(collision_tp_examples[typ]) < 4:
                            collision_tp_examples[typ].append((tok, a, b, entity_meta.get(a), entity_meta.get(b)))
                    else:
                        n_false_match_pairs += 1
                        token_false += 1
                        if len(collision_fp_examples[typ]) < 6:
                            collision_fp_examples[typ].append((tok, a, b, entity_meta.get(a), entity_meta.get(b)))
            if token_true and not token_false:
                n_tokens_pure_true += 1
            elif token_false and not token_true:
                n_tokens_pure_false += 1
            elif token_true and token_false:
                n_tokens_mixed += 1
        total_pairs = n_true_match_pairs + n_false_match_pairs
        precision = (n_true_match_pairs / total_pairs) if total_pairs else float("nan")
        collision_stats[typ] = {
            "n_tokens_with_collision": n_tokens_checked,
            "n_pairs_checked": total_pairs,
            "n_true_match_pairs": n_true_match_pairs,
            "n_false_match_pairs": n_false_match_pairs,
            "precision": precision,
            "n_tokens_pure_true": n_tokens_pure_true,
            "n_tokens_pure_false": n_tokens_pure_false,
            "n_tokens_mixed": n_tokens_mixed,
        }
        log(f"  {typ}: {n_tokens_checked} colliding tokens, {total_pairs} pairs sampled, "
            f"precision={precision:.4f} ({n_true_match_pairs} true / {n_false_match_pairs} false)")

    # -----------------------------------------------------------------
    # Write report
    # -----------------------------------------------------------------
    log("Writing report...")
    lines = []
    lines.append("# Identifier Signals Report — Embedded Phone/Postal/Domain Mining\n")
    lines.append(
        "Fresh-eyes analysis of route R2 (\"do high-precision identifier fields give "
        "near-exact matches usable as blocking keys/features\"). Schema check first: "
        "`train_source1/2/3.tsv` and `train_ground_truth.tsv` only expose "
        "`entity_id, business_name, business_address, country` — there is **no separate** "
        "phone/website/postal_code column. So this report asks whether phone numbers, "
        "postal/PIN codes, or website domains appear **embedded as substrings** inside "
        "`business_name` / `business_address`, and if so how precise they are.\n"
    )
    lines.append("## Methodology\n")
    lines.append(
        "- Built an exact-match Union-Find over the full `train_ground_truth.tsv` "
        f"({len(uf.parent)} entities registered) — two entities are the 'same real "
        "business' iff they land in the same Union-Find cluster. This gives ground truth "
        "for **every** pair, not just source1-anchored ones.\n"
        "- Extracted candidate identifiers from the **full corpus** (source1 "
        f"{len(sources['S1'][0]):,} + source2 {len(sources['S2'][0]):,} + source3 "
        f"{len(sources['S3'][0]):,} rows = {sum(len(s[0]) for s in sources.values()):,} rows total), not a sample:\n"
        "  - **Phone-like**: classic 3-3-4 digit grouping (optional parens/separators/ext) "
        "OR any bare contiguous run of 7-15 digits, searched in `business_name` + "
        "`business_address`.\n"
        "  - **Postal/PIN-like**: US 5-digit ZIP / ZIP+4 for `country==US` rows, India "
        "6-digit PIN for `country==India` rows (both patterns tried for anything else), "
        "searched in `business_address` only.\n"
        "  - **Domain-like**: `[a-z0-9-]+\\.(com|in|org|net|co|biz|info)` (optionally "
        "`www.`-prefixed), searched anywhere inside `business_name` (matches both a fully "
        "domain-style name and a domain embedded alongside other text, e.g. "
        "`\"Optimal Digital Center | www.optimaldi.com\"`).\n"
        "- **Recall side (a)**: reused the exact stratified sample recipe from "
        "`docs/DATA_PATTERNS_REPORT.md` — 1600 US + 1600 India source1 entities with >=1 "
        "ground-truth match, expanded to all their true pairs — and measured what fraction "
        "share an exact extracted token per type.\n"
        "- **Precision / \"gate\" side (b)** — the number the team actually needs: built an "
        "inverted index token -> entity_ids across the full corpus for each type. For every "
        "token shared by >=2 entities, sampled entity pairs (capped at 40 entities / 60 "
        "pairs per token to bound runtime on generic tokens) and checked via the Union-Find "
        "clusters whether the colliding entities are actually the same real business (true "
        "match) or unrelated (false match). This directly measures: **if you blocked/matched "
        "purely on \"shares this token\", what precision would you get?**\n"
    )

    lines.append("## Headline finding (read this first)\n")
    for typ, label in [("phone", "Phone-like digit runs"), ("postal", "Postal/PIN codes"), ("domain", "Domain-style substrings")]:
        cs = collision_stats[typ]
        us_r = recall_counts[typ]["US"]
        in_r = recall_counts[typ]["India"]
        us_pct = 100.0 * us_r / max(1, len(us_pairs))
        in_pct = 100.0 * in_r / max(1, len(india_pairs))
        lines.append(
            f"- **{label}**: collision precision on the full corpus = "
            f"**{cs['precision']*100:.2f}%** true-match rate among pairs that share the same "
            f"extracted token ({cs['n_true_match_pairs']:,} true / {cs['n_false_match_pairs']:,} "
            f"false out of {cs['n_pairs_checked']:,} sampled colliding pairs across "
            f"{cs['n_tokens_with_collision']:,} distinct colliding tokens). Recall: "
            f"{us_pct:.1f}% of US true pairs and {in_pct:.1f}% of India true pairs share this "
            f"token type at all.\n"
        )

    lines.append(
        "\n**Gate verdict**: a teammate proposed \"only pursue keys that are near-100% "
        "precise on train.\" See the Recommendation section at the end for which (if any) "
        "identifier type clears that bar.\n"
    )

    # Detailed sections per type
    type_titles = {
        "phone": "Phone-like digit runs (7-15 digits, from name + address)",
        "postal": "Postal/PIN codes (5-digit US ZIP / 6-digit India PIN, from address)",
        "domain": "Domain-style substrings (from business_name)",
    }
    for typ in ("phone", "postal", "domain"):
        cs = collision_stats[typ]
        lines.append(f"\n## {type_titles[typ]}\n")
        n_entities_with = sum(1 for e in entity_tokens.values() if e[typ])
        lines.append(
            f"- **Coverage**: {n_entities_with:,} of "
            f"{sum(len(s[0]) for s in sources.values()):,} total records "
            f"({100.0*n_entities_with/sum(len(s[0]) for s in sources.values()):.2f}%) contain "
            f"at least one extracted {typ} token. {len(inv_index[typ]):,} distinct tokens found; "
            f"{cs['n_tokens_with_collision']:,} of those are shared by >=2 entities (a "
            "collision, i.e. a candidate blocking match).\n"
        )
        lines.append(
            f"- **Recall on true pairs**: US {recall_counts[typ]['US']}/{len(us_pairs)} "
            f"({100.0*recall_counts[typ]['US']/max(1,len(us_pairs)):.1f}%), India "
            f"{recall_counts[typ]['India']}/{len(india_pairs)} "
            f"({100.0*recall_counts[typ]['India']/max(1,len(india_pairs)):.1f}%) of real "
            f"ground-truth pairs share an exact {typ} token.\n"
        )
        lines.append(
            f"- **Collision precision (the gate)**: **{cs['precision']*100:.2f}%** "
            f"({cs['n_true_match_pairs']:,} true-match pairs / {cs['n_false_match_pairs']:,} "
            f"false-match pairs, {cs['n_pairs_checked']:,} pairs sampled). Of the "
            f"{cs['n_tokens_with_collision']:,} colliding tokens: {cs['n_tokens_pure_true']:,} "
            f"are 'pure' (every colliding pair sampled was a true match), "
            f"{cs['n_tokens_pure_false']:,} are 'pure false' (every colliding pair was "
            f"unrelated businesses), {cs['n_tokens_mixed']:,} are mixed (token collides across "
            "both true and false matches — an unsafe blocking key on its own).\n"
        )
        if recall_examples[typ]:
            lines.append("\n**Example true pairs sharing this token:**\n")
            for a, b, ma, mb, shared in recall_examples[typ][:3]:
                if ma and mb:
                    lines.append(
                        f"- `{ma[1]}` ({ma[3]}) vs `{mb[1]}` ({mb[3]}) — shared token(s): "
                        f"{sorted(shared)[:3]}\n"
                    )
        if collision_fp_examples[typ]:
            lines.append("\n**Example FALSE-match collisions (same token, different real businesses):**\n")
            for tok, a, b, ma, mb in collision_fp_examples[typ][:4]:
                if ma and mb:
                    lines.append(
                        f"- token `{tok}` — `{ma[1]}` ({ma[2]}, {ma[3]}) vs "
                        f"`{mb[1]}` ({mb[2]}, {mb[3]})\n"
                    )

    lines.append("\n## Caveats\n")
    lines.append(
        "- Phone-like extraction is deliberately permissive (any bare 7-15 digit run). This "
        "means it also catches non-phone numeric noise (e.g. a street number immediately "
        "adjacent to a ZIP with only a space between them, or a concatenated ID). That inflates "
        "the false-collision rate for `phone` beyond what a stricter phone-only regex would "
        "show; a stricter pattern (only classic separated 3-3-4 groupings) would likely have "
        "higher precision but much lower recall/coverage.\n"
        "- Postal/PIN codes are, by design, shared by many *unrelated* businesses in the same "
        "area — a shared ZIP/PIN alone was never expected to be high precision; it is included "
        "here mainly to quantify exactly how bad it is as a standalone key.\n"
        "- Precision numbers for tokens with a large collision list are computed on a random "
        f"sample (cap {MAX_ENTITIES_PER_TOKEN_STORE} entities stored per token, "
        f"{MAX_PAIRS_PER_TOKEN_CHECKED} pairs checked per token) rather than exhaustively, to "
        "keep runtime to a few minutes; this is an estimate, not an exact count, for very "
        "generic tokens.\n"
        "- Union-Find clusters come directly from `train_ground_truth.tsv`; an entity with no "
        "ground-truth edges at all is its own singleton cluster, so any collision involving it "
        "is correctly counted as a false match unless the other side is also that same "
        "singleton (impossible for two distinct entity_ids).\n"
    )

    lines.append("\n## Recommendation\n")
    best_typ = max(collision_stats, key=lambda t: (collision_stats[t]["precision"] if collision_stats[t]["n_pairs_checked"] else -1))
    lines.append(
        f"Highest collision precision observed: **{best_typ}** at "
        f"{collision_stats[best_typ]['precision']*100:.2f}%. See per-type sections above for "
        "the exact numbers and the mixed-token counts, which matter more than the aggregate "
        "precision for a hard-gate decision (a type with many 'mixed' tokens is not safe to use "
        "as a hard blocking key even if its aggregate precision looks decent, since the mixture "
        "is invisible at match time).\n"
    )

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.writelines(lines)

    log(f"Report written to {OUT_MD}")
    log(f"Total elapsed: {time.time()-t0:.0f}s")

    # Console summary (ASCII-safe, no raw non-ASCII printed)
    print("\n=== SUMMARY ===")
    for typ in ("phone", "postal", "domain"):
        cs = collision_stats[typ]
        print(f"{typ}: precision={cs['precision']*100:.2f}% "
              f"(true={cs['n_true_match_pairs']}, false={cs['n_false_match_pairs']}, "
              f"tokens_with_collision={cs['n_tokens_with_collision']}) | "
              f"recall US={recall_counts[typ]['US']}/{len(us_pairs)} "
              f"India={recall_counts[typ]['India']}/{len(india_pairs)}")


if __name__ == "__main__":
    main()
