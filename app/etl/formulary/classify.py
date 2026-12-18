"""Formulary classification rules — pure functions, no file reading.

Everything the build decides about one sales line lives here, so it can be unit-tested
without HCG's workbooks:

  category(code)          first digit of MATERIALCODE: 1 Onco Drugs, 2 Other Drugs,
                          3 Consumables. NOT HCG's 'Onco/Non Onco' column: for Aug-26 it
                          labels 151 onco codes (4,310 lines) as Non Onco. NOT the Item
                          Master's Material type either (HCG does not use it since Jul-26).
  formulary_class(flag, cat)
                          the same month's Item Master: FORMULARY + Category, NON
                          FORMULARY, OUT OF FORMULARY, or NOT IN MASTER. Reproduces HCG's
                          'FY 26-27 - CATEGORY' column on 100% of lines in Jun, Jul and Aug.
  formulary_group(cls)    A formulary (incl. FORMULARYCONSUMABLE, HCG's rule), B out of
                          formulary, C non formulary, X not classified.
  resolve_payer_id(...)   a month whose sales carry PAYER1ID (from Aug-26): CASH for a blank
                          payer, else (unit, PAYER1ID) -> the payer master's CUSTOMERID, then
                          AGREEMENTID at the same unit (never by name, never across units): its
                          'Payer Category Type' bucket and 'Payer Group Mapping' group; no match
                          -> NOT IN PAYER MASTER, kept visible.
  resolve_payer(...)      a month without PAYER1ID (Jun/Jul-26), HCG's name method: CASH
                          (blank payer), else payer_overrides.csv, else the Payer Master's
                          'Final after Discussion' value of the FIRST row with that
                          CUSTOMERNAME (HCG's lookup), else CASH(TPA) and reported.
  pooled_pct / mean_pct   compliance = A / (A + B); C is excluded. Always a ratio of sums.

The category names are the app's own (app/core/data_access.CATEGORIES), so the existing
Category filter and resolve_category keep working on the formulary tables.
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping, Optional, Sequence

ONCO = "Onco Drugs"
OTHER = "Other Drugs"
CONSUMABLES = "Consumables"
UNCLASSIFIED = "Unclassified"
DRUG_CATEGORIES = (ONCO, OTHER)
CATEGORY_BY_DIGIT = {"1": ONCO, "2": OTHER, "3": CONSUMABLES}
# Display labels, and the API's Segment keys for the two drug categories.
SEGMENT_LABEL = {ONCO: "Onco", OTHER: "Non-Onco", CONSUMABLES: "Consumables"}
SEGMENT_KEY = {ONCO: "onco", OTHER: "non-onco"}

FORMULARY = "FORMULARY"
NON_FORMULARY = "NON FORMULARY"
OUT_OF_FORMULARY = "OUT OF FORMULARY"
NOT_IN_MASTER = "NOT IN MASTER"
# Category spellings HCG fixed between masters (Jun 'OPD-R' became Jul 'R-OPD'; 'P-0PD'
# has a zero). Canonicalised so a class means the same thing in every month.
CATEGORY_TYPOS = {"OPD-R": "R-OPD", "P-0PD": "P-OPD"}
# Scheme views: restricted / preferred brands as billed to GOV payers.
RESTRICTED_CLASSES = ("FORMULARYR", "FORMULARYR-OPD")
PREFERRED_CLASSES = ("FORMULARYP",)
# HCG's Category letters on FORMULARY items (after CATEGORY_TYPOS), and what a brand rule
# can say about a class x payer x patient type: a breach of HCG's guidelines, a figure HCG
# watches, or information until HCG confirms the rule.
LETTERS = ("P", "P-SCH", "SCH", "R", "R-OPD", "OPD", "P-OPD", "SCH-OPD", "CONSUMABLE")
VERDICTS = ("breach", "watch", "info")

CASH, CASH_TPA, GOV = "CASH", "CASH(TPA)", "GOV"
PAYER_BUCKETS = (CASH, CASH_TPA, GOV)              # the brand rules' and the name method's vocabulary
NOT_IN_PAYER_MASTER = "NOT IN PAYER MASTER"
# Every bucket a line can land in, in the payer splits' order.
ALL_PAYER_BUCKETS = (*PAYER_BUCKETS, NOT_IN_PAYER_MASTER)
# Payer groups the build writes itself (HCG's 'Payer Group Mapping' gives the others).
CASH_GROUP = "Cash"
NOT_IN_MASTER_GROUP = "Not in payer master"
NO_ID_GROUP = "Group not available (no payer id)"
# Their API keys' second part (payer_group_key); any other group is a slug of HCG's wording.
FIXED_GROUP_SLUGS = {CASH_GROUP: "cash", NOT_IN_MASTER_GROUP: "not-in-master", NO_ID_GROUP: "no-id"}
# How a line's payer was found (formulary_payers.payer_match, the validation report).
MATCH_CASH = "cash"
MATCH_CUSTOMER = "customer_id"
MATCH_AGREEMENT = "agreement_id"
MATCH_NO_ID = "no_id"
MATCH_UNKNOWN_ID = "unknown_id"
MATCH_CATEGORY_NA = "category_na"
MATCH_CATEGORY_AMBIGUOUS = "category_ambiguous"
MATCH_NAME_OVERRIDE = "name_override"
MATCH_NAME_MASTER = "name_master"
MATCH_NAME_UNMATCHED = "name_unmatched"
MATCH_LABELS = {
    MATCH_CASH: "Cash bill", MATCH_CUSTOMER: "Payer id", MATCH_AGREEMENT: "Agreement id at the unit",
    MATCH_NO_ID: "Credit bill without a payer id", MATCH_UNKNOWN_ID: "Payer id not in the master at this unit",
    MATCH_CATEGORY_NA: "Category #N/A in the payer master",
    MATCH_CATEGORY_AMBIGUOUS: "Two categories in the payer master, none chosen",
    MATCH_NAME_OVERRIDE: "By name (payer_overrides.csv)", MATCH_NAME_MASTER: "By name (no payer id this month)",
    MATCH_NAME_UNMATCHED: "By name, not found (counted as TPA, HCG's rule)",
}
# A payer name holding a person's name (a title followed by a name), on norm_text: published
# payer names are company names, so such a name is withheld (mask_payer_name).
PERSON_TITLE_RE = re.compile(r"(?:^|[^A-Z])(?:DR|MR|MRS|MS|PROF)\.?\s+[A-Z]")
MASKED_PAYER_NAME = "{group} payer {payer_id} (name withheld)"

# Excel error cells as the two readers return them: openpyxl gives the error text,
# pyxlsb gives the BIFF12 error byte in hex ('0x2a' is #N/A). Plus HCG's own 'N/A'.
EXCEL_ERRORS = frozenset({
    "#N/A", "#VALUE!", "#REF!", "#DIV/0!", "#NAME?", "#NUM!", "#NULL!", "#GETTING_DATA",
    "0X0", "0X7", "0XF", "0X17", "0X1D", "0X24", "0X2A", "0X2B", "N/A",
})

_WS = re.compile(r"\s+")           # str patterns: \s includes the non-breaking space
_TRAILING_ZEROS = re.compile(r"\.0+$")
_PERIOD = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def norm_text(v) -> str:
    """Collapse whitespace (incl. non-breaking spaces), trim, upper. '' for None."""
    if v is None:
        return ""
    return _WS.sub(" ", str(v)).strip().upper()


def is_error_value(v) -> bool:
    return isinstance(v, str) and v.strip().upper() in EXCEL_ERRORS


def is_blank(v) -> bool:
    """Blank in any of the ways the HIS and HCG write it: None, '', spaces, 'Blank',
    'Blank ' — and Excel error cells."""
    if v is None:
        return True
    if isinstance(v, float) and v != v:        # NaN
        return True
    s = norm_text(v)
    return s in ("", "BLANK") or s in EXCEL_ERRORS


def norm_code(v) -> Optional[str]:
    """Material / doctor codes: 101313.0, '101313.0', ' 101313 ' -> '101313'."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, float):
        if v != v:
            return None
        if v.is_integer():
            v = int(v)
    s = _TRAILING_ZEROS.sub("", str(v).strip())
    if not s or is_error_value(s):
        return None
    return s


def category(code) -> str:
    c = norm_code(code)
    return CATEGORY_BY_DIGIT.get(c[:1], UNCLASSIFIED) if c else UNCLASSIFIED


def is_drug(cat: Optional[str]) -> bool:
    return cat in DRUG_CATEGORIES


def segment_label(cat: Optional[str]) -> Optional[str]:
    return SEGMENT_LABEL.get(cat)


def canonical_category(cat) -> str:
    c = norm_text(cat)
    return CATEGORY_TYPOS.get(c, c)


def formulary_class(flag, cat=None) -> str:
    """Class of an item from its master row. flag None = code not in that month's master."""
    if flag is None:
        return NOT_IN_MASTER
    f = norm_text(flag)
    if f == FORMULARY:
        return FORMULARY + canonical_category(cat)
    if f in (NON_FORMULARY, OUT_OF_FORMULARY):
        return f
    raise ValueError(f"unknown formulary flag {flag!r}")


def rule_class(cls) -> Optional[str]:
    """A class as a brand-rules file may write it -> the published formulary_class, or None
    when it is not one: 'FORMULARYR-OPD', 'formularyopd-r' -> 'FORMULARYR-OPD'."""
    c = norm_text(cls)
    if c in (OUT_OF_FORMULARY, NON_FORMULARY):
        return c
    if c.startswith(FORMULARY):
        letter = canonical_category(c[len(FORMULARY):])
        return FORMULARY + letter if letter in LETTERS else None
    return None


def rule_letter(cls) -> str:
    """'FORMULARYR-OPD' -> 'R-OPD'; 'OUT OF FORMULARY' / 'NON FORMULARY' unchanged."""
    c = norm_text(cls)
    return c[len(FORMULARY):] if c.startswith(FORMULARY) else c


def formulary_group(cls: Optional[str]) -> str:
    c = norm_text(cls)
    if c.startswith(FORMULARY):
        return "A"
    if c == OUT_OF_FORMULARY:
        return "B"
    if c == NON_FORMULARY:
        return "C"
    return "X"


# --------------------------------------------------------------------------- #
# HCG's worksheet columns, normalised for the agreement check only
# --------------------------------------------------------------------------- #
def hcg_class(v) -> str:
    """HCG's 'FY 26-27 - CATEGORY' value in our class vocabulary."""
    s = norm_text(v)
    if not s or s in EXCEL_ERRORS:
        return NOT_IN_MASTER
    if s.startswith(FORMULARY):
        return FORMULARY + canonical_category(s[len(FORMULARY):])
    return s


def hcg_segment(v) -> Optional[str]:
    """HCG's 'Onco/Non Onco' ('A-Onco', 'B-Non Onco', 'C-Consumables', June's
    'C-Consumbales') as our segment label."""
    s = norm_text(v).replace("-", " ")
    if not s or s in EXCEL_ERRORS:
        return None
    if "NON ONCO" in s:
        return SEGMENT_LABEL[OTHER]
    if "ONCO" in s:
        return SEGMENT_LABEL[ONCO]
    if "CONSUM" in s:
        return SEGMENT_LABEL[CONSUMABLES]
    return None


def norm_bucket(v) -> Optional[str]:
    """'Cash (TPA)', 'gov ' -> 'CASH(TPA)', 'GOV'. None when not one of the three."""
    s = _WS.sub("", norm_text(v))
    return s if s in PAYER_BUCKETS else None


def norm_category(v) -> Optional[str]:
    """The payer master's 'Payer Category Type': 'CASH(TPA)' / 'Cash (TPA)' -> CASH(TPA), 'GOV'
    -> GOV; None for a blank or an Excel error cell (HCG's one '#N/A' row). Any other text is a
    ValueError: a category the dashboard has no bucket for."""
    if is_blank(v):
        return None
    b = norm_bucket(v)
    if b in (CASH_TPA, GOV):
        return b
    raise ValueError(f"unknown Payer Category Type {v!r} (expected CASH(TPA) or GOV)")


# --------------------------------------------------------------------------- #
# Payer bucket
# --------------------------------------------------------------------------- #
def payer_key(v) -> str:
    """Lookup key for a payer name. Punctuation is kept on purpose: stripping it merges
    'Central Government Health Scheme-CGHS' (GOV) into '...(CGHS)' (CASH(TPA))."""
    return norm_text(v)


def is_period(s) -> bool:
    return isinstance(s, str) and bool(_PERIOD.match(s))


def override_bucket(key: str, period: str,
                    overrides: Mapping[str, Sequence]) -> Optional[str]:
    """overrides: key -> [(from_period or None, to_period or None, bucket), ...]."""
    for lo, hi, bucket in overrides.get(key, ()):
        if (lo is None or period >= lo) and (hi is None or period <= hi):
            return bucket
    return None


def resolve_payer(payer1, period: str, master: Optional[Mapping[str, str]] = None,
                  overrides: Optional[Mapping[str, Sequence]] = None) -> tuple:
    """HCG's name method: (bucket, match) for one PAYER1 value. match: MATCH_CASH (blank payer),
    MATCH_NAME_OVERRIDE, MATCH_NAME_MASTER or MATCH_NAME_UNMATCHED (counted as CASH(TPA))."""
    if is_blank(payer1):
        return CASH, MATCH_CASH
    k = payer_key(payer1)
    b = override_bucket(k, period, overrides or {})
    if b:
        return b, MATCH_NAME_OVERRIDE
    b = (master or {}).get(k)
    if b:
        return b, MATCH_NAME_MASTER
    return CASH_TPA, MATCH_NAME_UNMATCHED


def resolve_payer_id(plant: str, payer1, payer1_id, book) -> tuple:
    """The id method: (bucket, group, match, payer id, master name) for one sales line.

    A blank PAYER1 is a cash bill (CASH, as the name method). Otherwise the line's payer id is
    looked up at its own unit only — first as a CUSTOMERID, then as an AGREEMENTID — in `book`
    (masters.PayerBook: `customers` and `agreements` keyed (plant, id), entries with .bucket,
    .group, .name). Never by name and never at another unit. A credit line with no id, an id
    the unit's rows do not hold, or an entry with no single category (HCG's '#N/A' row, or a
    customer under CASH(TPA) and GOV with no choice made) is NOT IN PAYER MASTER, visible."""
    if is_blank(payer1):
        return CASH, CASH_GROUP, MATCH_CASH, None, None
    pid = norm_code(payer1_id)
    if pid is None:
        return NOT_IN_PAYER_MASTER, NOT_IN_MASTER_GROUP, MATCH_NO_ID, None, None
    for entries, match in ((book.customers, MATCH_CUSTOMER), (book.agreements, MATCH_AGREEMENT)):
        e = entries.get((plant, pid))
        if e is None:
            continue
        if e.bucket is not None:
            return e.bucket, e.group, match, pid, e.name
        why = MATCH_CATEGORY_NA if not e.categories else MATCH_CATEGORY_AMBIGUOUS
        return NOT_IN_PAYER_MASTER, NOT_IN_MASTER_GROUP, why, pid, e.name
    return NOT_IN_PAYER_MASTER, NOT_IN_MASTER_GROUP, MATCH_UNKNOWN_ID, pid, None


def norm_group(v) -> Optional[str]:
    """HCG's 'Payer Group Mapping' as written, whitespace collapsed ('Insurance(Tpa)'); None
    when blank."""
    if is_blank(v):
        return None
    return _WS.sub(" ", str(v)).strip()


def payer_group_key(bucket: str, group: str) -> str:
    """The API key of a payer group under its bucket: 'GOV:cghs', 'CASH(TPA):insurance-tpa',
    'CASH:cash'. A group under two buckets (Corporate PSU) has a key per bucket."""
    slug = FIXED_GROUP_SLUGS.get(group) or re.sub(r"[^a-z0-9]+", "-", group.lower()).strip("-")
    return f"{bucket}:{slug}"


def mask_payer_name(name, group, payer_id) -> Optional[str]:
    """A payer name as it may be published: withheld (MASKED_PAYER_NAME) when it holds a
    person's name (PERSON_TITLE_RE: 'Dr A Sample Trust'), else unchanged; None stays None."""
    if name is None:
        return None
    if PERSON_TITLE_RE.search(norm_text(name)):
        return MASKED_PAYER_NAME.format(group=group, payer_id=payer_id or "without id")
    return name


def first_row_buckets(rows: Iterable) -> tuple:
    """Payer Master (CUSTOMERNAME, Final bucket) pairs in SHEET ORDER -> the name map
    HCG's lookup produces (the first row wins), plus the names whose rows disagree.

    The first-row rule is HCG's, not ours: 'Central Government Health Scheme (CGHS)' is
    CASH(TPA) on its first row (DR) and GOV on its KR and Mumbai rows, so HCG's column
    says CASH(TPA) at KR. The conflicts are reported so they can be settled with HCG."""
    names: dict = {}
    seen: dict = {}
    for name, bucket in rows:
        k = payer_key(name)
        if not k or bucket is None:
            continue
        names.setdefault(k, bucket)
        counts = seen.setdefault(k, {})
        counts[bucket] = counts.get(bucket, 0) + 1
    conflicts = [{"name": k, "used": names[k], "rows_by_bucket": v}
                 for k, v in seen.items() if len(v) > 1]
    return names, conflicts


# --------------------------------------------------------------------------- #
# Compliance — always a ratio of sums, never an average of percentages
# --------------------------------------------------------------------------- #
def pct(num, den) -> Optional[float]:
    if den is None or den == 0 or num is None:
        return None
    return float(num) / float(den) * 100.0


def pooled_pct(formulary, out_of_formulary) -> Optional[float]:
    """A / (A + B) * 100. Non-formulary (C) and consumables are not in it."""
    return pct(formulary, (formulary or 0) + (out_of_formulary or 0))


def mean_pct(onco_a, onco_b, non_onco_a, non_onco_b) -> Optional[float]:
    """HCG's method before Jul-26: the average of the onco and the non-onco ratio. A
    segment with A + B = 0 has no ratio and is left out; None when neither has one."""
    vals = [p for p in (pooled_pct(onco_a, onco_b), pooled_pct(non_onco_a, non_onco_b))
            if p is not None]
    return sum(vals) / len(vals) if vals else None
