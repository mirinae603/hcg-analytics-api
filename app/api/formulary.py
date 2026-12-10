"""Formulary Compliance — HCG's monthly formulary compliance report.

Served from the small aggregated tables `python -m app.etl.formulary` publishes into
settings.FORMULARY_DATA_DIR (line-level sales never reach the repo or this process):

    GET /formulary/meta           -> months, hospitals, filter options, sources, and the
                                     page's notes in the words of its Basis
    GET /formulary/overview       -> headline %, trend, segments, IP/OP, hospital ranking and
                                     the all-hospitals figure beside it (network), each
                                     unit's consumption split and its all-units total
                                     (unit_mix_total), class mix, GOV scheme views, HCG's
                                     onco / non-onco consumption table, consumption by payer
    GET /formulary/doctors        -> {data,total} per treating doctor; with Material=, the
                                     doctors behind one item
    GET /formulary/items          -> {data,total} items of one formulary group; with
                                     Doctor=, one doctor's items
    GET /formulary/scheme/items   -> {data,total} GOV-billed restricted / preferred brands
    GET /formulary/payers         -> {data,total,sums} the payer drill-down: per payer group
                                     (Level=group) or per payer (Level=payer, the default) of a
                                     bucket (Bucket=), every line, the payers not in HCG's payer
                                     master listed for the units to follow up
    GET /formulary/validation     -> the build's validation report (admin only)

Compliance = Formulary (A) / (Formulary (A) + Out of Formulary (B)) on drug cost. Non
Formulary (C) is outside the ratio and consumables are outside it altogether. Every
percentage is a ratio of SUMS taken after filtering — never an average of percentages
across hospitals or months — and is None when its denominator is 0.

Basis=qty (overview, doctors, items, scheme items) sums units sold instead of drug cost: the
same split and ratios, counted in units (on meta, Basis only words the notes for units). It is
a secondary lens — units add tablets, vials and bottles together — so it is never set against
HCG's budget, which is a drug-cost target. Without Basis (or with Basis=value) every figure and
note is the drug-cost one HCG reports.

Filters that take several values take a comma list in one parameter (Plant=HC05,HC06,
Region=Karnataka,AP, Payer=CASH,GOV): picking every value is the same as none, except for
Status=, where any pick means drug lines only (consumables have no status). FY= picks
Indian financial years (April to March); Region= follows app/data/reference/plant_region.csv.
Status= (formulary status) and Mnc= (HCG's MNC list) apply to item-level views only: the
compliance figures are always Formulary ÷ (Formulary + Out of formulary), and are kept per unit
and month, not per item. So do the item search's Item=, Manufacturer= and Generic= (app/api/
line_filters.py). Payer= picks payer buckets (CASH, CASH(TPA), GOV and NOT IN PAYER MASTER: credit
bills whose payer id is not in HCG's payer master) and PayerGroup= narrows them per bucket. An
endpoint that does not apply a filter still validates it and says so in scope.not_applied (and its
notes), never silently.

The list endpoints also return `sums` (data_access.paginate) over the filtered rows, so every
share column has its amount on screen, and take the shared table filters (app.core.table_query:
f.<field>= facets such as formulary class or manufacturer, literal search; facets=1 lists them
with counts and echoes the page filters as `scope`).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.api import item_search, item_tags
from app.api import line_filters as LF
from app.api.line_filters import NotApplied
from app.core import data_access as da
from app.core import regions
from app.core import table_query as tq
from app.core.config import settings
from app.core.deps import require_admin
from app.etl.formulary import classify as K

router = APIRouter()

TABLES = ("formulary_summary", "formulary_by_doctor", "formulary_by_item", "formulary_doctor_item",
          "formulary_rule_breach", "formulary_rules", "formulary_payers")
PAYERS_TABLE = "formulary_payers"
# Tables read through _read's cache: the 7 formulary tables above, sales_items, formulary_products and
# hcg_mis_compliance, plus room, so a page reading them in turn never re-reads a file.
READ_CACHE_TABLES = 12
VALIDATION_FILE = "formulary_validation.json"
# HCG's PAN MIS, read by `python -m app.etl.formulary.hcg_mis`: each unit's budget. Optional —
# until it is built every hospital's budget is TARGET_PCT.
MIS_COMPLIANCE = "hcg_mis_compliance"
MIS_VALIDATION_FILE = "hcg_mis_validation.json"
NOT_BUILT = "Formulary data has not been built yet — run python -m app.etl.formulary"

# The app's existing category names (data_access.CATEGORIES), so resolve_category keeps
# working: the build derives them from the material code's first digit (1 / 2 / 3).
ONCO, NON_ONCO = "Onco Drugs", "Other Drugs"
DRUGS = (ONCO, NON_ONCO)
SEGMENTS = {"onco": ONCO, "non-onco": NON_ONCO}
SEGMENT_LABELS = {"onco": "Onco", "non-onco": "Non-Onco"}
_SEGMENT_IN = {"ONCO": "onco", "NON-ONCO": "non-onco", "NON ONCO": "non-onco",
               "NON_ONCO": "non-onco", "NONONCO": "non-onco"}
_CATEGORY_OF_DIGIT = {"1": ONCO, "2": NON_ONCO, "3": "Consumables"}
# The sales views' segments (consumption, MNC, revenue): the two drug segments and consumables.
SALES_SEGMENTS = {**SEGMENTS, "consumables": "Consumables"}
SALES_SEGMENT_LABELS = {**SEGMENT_LABELS, "consumables": "Consumables"}
_SALES_SEGMENT_IN = {**_SEGMENT_IN, "CONSUMABLES": "consumables", "CONSUMABLE": "consumables"}
TYPES = ("IP", "OP")
# Every payer bucket a line can land in (the validation vocabulary): the options a page offers are
# the buckets its data holds (line_filters.payer_options).
PAYERS = K.ALL_PAYER_BUCKETS
PAYER_LABELS = LF.PAYER_LABELS
# HCG switched to pooled with the Jun-26 MIS (sent 13 Jul 2026), restating Apr/May-26 the same
# way; the May-26 mail's first figures and the whole FY 25-26 series are the mean method.
METHODS = {"pooled": "Pooled (HCG's current method)",
           "mean": "Mean of Onco & Non-Onco (HCG's earlier method)"}
# HCG's MIS "Budget" default. The PAN MIS sets each unit's own (85% to 100% in FY 26-27).
TARGET_PCT = 100
# Scheme views: what HCG's report calls "restricted for scheme" / "preferred for scheme",
# counted on GOV-billed drug lines only.
SCHEME_CLASSES = {"restricted": ("FORMULARYR", "FORMULARYR-OPD"), "preferred": ("FORMULARYP",)}
SCHEME_PAYER = "GOV"
# HCG's "restricted for cash & TPA": CASH and CASH(TPA) lines only. Credit lines not in HCG's payer
# master count in neither the scheme nor the cash & TPA figures (09-12).
CASH_TPA_PAYERS = (K.CASH, K.CASH_TPA)
GROUPS = {"A": "formulary", "B": "out_of_formulary", "C": "non_formulary"}
GROUP_LABELS = {"A": "Formulary", "B": "Out of formulary", "C": "Non formulary"}
SCHEME_KIND_LABELS = {"restricted": "Restricted for scheme", "preferred": "Preferred for scheme"}
CONSUMABLES = "Consumables"
# Basis= -> the table column every amount and ratio is summed from. Value (drug cost, ₹) is
# HCG's own measure and the default; qty counts units sold. No unit of measure is kept, so
# units of different forms add together — which is why a units view is never budget-judged.
BASES = {"value": "cost", "qty": "qty"}
BASIS_LABELS = {"value": "Value", "qty": "Units"}

_PERIOD_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
# 'FY 2026-27', 'FY2026-27' or '2026-27': an Indian financial year, April to March.
_FY_RE = re.compile(r"^(?:FY\s*)?(\d{4})\s*-\s*(\d{2})$", re.I)
# A filter that takes several values takes them comma-separated in one parameter.
LIST_SEP = ","
ALL_PLANTS = ("ALL", "ALL PLANTS", "ALL HOSPITALS")

# Why an endpoint does not apply a filter it was given (scope.not_applied and the notes).
WHY_STATUS_COMPLIANCE = ("Compliance is always Formulary ÷ (Formulary + Out of formulary), HCG's rule, "
                         "whatever status is picked; the status filter applies to consumption and item lists.")
WHY_STATUS_DOCTORS = "Each doctor's row shows formulary, non-formulary and out-of-formulary spend side by side."
WHY_STATUS_SCHEME = "Scheme brands are restricted and preferred formulary classes by definition."
WHY_STATUS_RULES = "Each brand rule names its own formulary classes."
WHY_MNC_NOT_ITEMS = "These figures are kept per unit and month, not per item, so the MNC filter cannot narrow them."
WHY_MNC_SCHEME = ("Scheme brand figures are kept per unit and month, not per item, so the MNC filter cannot "
                  "narrow them.")
WHY_MNC_RULES = "Brand rules are HCG's class rules; the MNC filter applies to consumption and item lists."
WHY_SEARCH_NOT_ITEMS = LF.WHY_SEARCH_NOT_ITEMS
WHY_SEARCH_SCHEME = ("Scheme brand figures are kept per unit and month, not per item, so an item, manufacturer or "
                     "molecule pick cannot narrow them.")


# ── Tables ────────────────────────────────────────────────────────────────────
# Read at CALL time from settings.FORMULARY_DATA_DIR (never a path captured at import), and
# keyed on each file's mtime/size: a rebuild — or a test pointing the setting at its own
# fixtures — is picked up without a restart, and a stale frame is never served.
def _data_dir() -> Path:
    return Path(settings.FORMULARY_DATA_DIR)


def _stamp(p: Path):
    try:
        st = p.stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size


@lru_cache(maxsize=READ_CACHE_TABLES)
def _read(path: str, stamp: tuple) -> pd.DataFrame:
    return pd.read_parquet(path)


def _table(name: str) -> pd.DataFrame:
    p = _data_dir() / f"{name}.parquet"
    stamp = _stamp(p)
    if stamp is None:
        raise HTTPException(status_code=503, detail=NOT_BUILT)
    return _read(str(p), stamp)


def _version() -> tuple:
    """Identity of the published data — part of every result-cache key."""
    d = _data_dir()
    return ((str(d),) + tuple(_stamp(d / f"{t}.parquet") for t in TABLES) + (_stamp(d / VALIDATION_FILE),)
            + (_stamp(d / f"{MIS_COMPLIANCE}.parquet"), _stamp(d / MIS_VALIDATION_FILE)) + item_tags.stamp()
            + (regions.stamp(),) + item_search.stamp())


def _mis_source() -> Optional[dict]:
    """The PAN MIS workbook the budgets were read from: file, its month, when it was read."""
    try:
        r = json.loads((_data_dir() / MIS_VALIDATION_FILE).read_text())
    except (FileNotFoundError, ValueError):
        return None
    return {"file": r.get("source_file"), "period": r.get("file_period"), "built_at": r.get("built_at")}


def _validation() -> Optional[dict]:
    p = _data_dir() / VALIDATION_FILE
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, ValueError):
        return None


# Results are pure functions of the published tables, so they are memoized per normalised
# argument tuple (+ _version()). POST /admin/refresh-data clears them via clear_caches().
_RESULT_CACHES: list = []


def _cache(fn):
    cached = lru_cache(maxsize=64)(fn)
    _RESULT_CACHES.append(cached)
    return cached


def clear_caches() -> None:
    _read.cache_clear()
    for c in _RESULT_CACHES:
        c.cache_clear()
    LF.clear_caches()


def plants_with_data() -> set:
    """SAP plants present in formulary_summary (empty when the data is not built) — the
    'formulary' domain in /meta/plants."""
    try:
        return set(_table("formulary_summary")["plant"].astype(str).unique())
    except HTTPException:
        return set()


# ── Arguments ─────────────────────────────────────────────────────────────────
class Scope(NamedTuple):
    plants: Optional[tuple]          # SAP plant codes; None => all hospitals
    months: tuple                    # periods 'YYYY-MM'
    ptype: Optional[str]             # 'IP' / 'OP'; None => both
    segment: Optional[str]           # 'onco' / 'non-onco'; None => both (compliance views)
    payers: Optional[tuple]          # 'CASH' / 'CASH(TPA)' / 'GOV'; None => every payer
    method: str                      # 'pooled' / 'mean'
    basis: str = "value"             # 'value' (drug cost) / 'qty' (units sold); see BASES
    regions: Optional[tuple] = None  # regions.py labels; None => every region
    segments: Optional[tuple] = None  # consumption / MNC views only: SALES_SEGMENTS keys
    statuses: Optional[tuple] = None  # item_tags.STATUSES keys; None => no status filter
    mnc: Optional[tuple] = None      # item_tags.MNC_FILTER keys; None => no MNC filter
    lines: LF.LineFilters = LF.NO_FILTERS   # payer groups and the item search (line_filters)


def _bad(msg: str):
    raise HTTPException(status_code=400, detail=msg)


def _str(v) -> Optional[str]:
    # Handlers are also called directly as Python functions (app/ai/kpi_registry), where an
    # untouched Query(None) default is a fastapi Query object, not None.
    if not isinstance(v, str):
        return None
    v = v.strip()
    return v or None


def _choice(value, allowed: dict, name: str) -> Optional[str]:
    """Canonical value for a filter, None for ALL / empty, 400 for anything else."""
    s = _str(value)
    if s is None or s.upper() == "ALL":
        return None
    out = allowed.get(s.upper())
    if out is None:
        _bad(f"Invalid {name} '{s}'. Use one of: ALL, {', '.join(dict.fromkeys(allowed.values()))}")
    return out


def _choices(value, allowed: dict, name: str, *, every_is_none: bool = True) -> Optional[tuple]:
    """Canonical values of a comma list, in `allowed`'s order; None for ALL / empty and, unless
    every_is_none is False, for every allowed value; 400 naming the first value not allowed."""
    s = _str(value)
    if s is None:
        return None
    picked = set()
    for part in (x.strip() for x in s.split(LIST_SEP)):
        if not part:
            continue
        if part.upper() == "ALL":
            return None
        out = allowed.get(part.upper())
        if out is None:
            _bad(f"Invalid {name} '{part}'. Use one of: ALL, {', '.join(dict.fromkeys(allowed.values()))}")
        picked.add(out)
    every = list(dict.fromkeys(allowed.values()))
    if not picked or (every_is_none and picked >= set(every)):
        return None
    return tuple(v for v in every if v in picked)


def _plant_arg(plant) -> Optional[str]:
    """SAP plant code for Plant= (None => all hospitals). A value that does not resolve is
    a 404 here, never the silent all-hospitals answer da.resolve_plant gives elsewhere."""
    s = _str(plant)
    if s is None or s.upper() in ALL_PLANTS:
        return None
    code = da.resolve_plant(s)
    if not code:
        raise HTTPException(status_code=404, detail=(
            f"Unknown hospital '{s}'. Use a SAP plant code (e.g. HC05), a HIS code "
            f"(e.g. KABHK) or a hospital name."))
    return code


def _plants_arg(plant) -> Optional[tuple]:
    """SAP codes for Plant=: None = all; the whole string first (hospital names hold commas),
    then each comma part through _plant_arg (404 on an unknown one); sorted, unique."""
    s = _str(plant)
    if s is None or s.upper() in ALL_PLANTS:
        return None
    code = da.resolve_plant(s)
    if code:
        return (code,)
    parts = [p.strip() for p in s.split(LIST_SEP) if p.strip()]
    if any(p.upper() in ALL_PLANTS for p in parts):
        return None
    return tuple(sorted({_plant_arg(p) for p in parts})) or None


def _one(plants: Optional[tuple]) -> Optional[str]:
    """The one hospital picked; None for all or several (no single budget or name)."""
    return plants[0] if plants and len(plants) == 1 else None


def _regions_arg(region) -> Optional[tuple]:
    """Region= against regions.known_regions(), case-insensitive; None when every region."""
    return _choices(region, {r.upper(): r for r in regions.known_regions()}, "Region")


def fy_label(key: str) -> str:
    """'2026-27' -> 'FY 2026-27'."""
    return f"FY {key}"


def _fys_arg(fy, periods: list, data: str = "formulary") -> Optional[tuple]:
    """FY= as '2026-27' keys, sorted; None for ALL / empty. 400 for a malformed year ('FY
    2026-28') or one `periods` has no month of, naming the data the section serves."""
    s = _str(fy)
    if s is None:
        return None
    have = sorted({_fy(p) for p in periods})
    out = set()
    for part in (x.strip() for x in s.split(LIST_SEP)):
        if not part:
            continue
        if part.upper() == "ALL":
            return None
        m = _FY_RE.match(part)
        if not m or (int(m.group(1)) + 1) % 100 != int(m.group(2)):
            _bad(f"Invalid FY '{part}'. Use a financial year like FY 2026-27 (April to March), "
                 f"a comma list of them, or ALL")
        key = f"{m.group(1)}-{m.group(2)}"
        if key not in have:
            _bad(f"No {data} data in {fy_label(key)}. Financial years with data: "
                 f"{', '.join(fy_label(k) for k in have)}")
        out.add(key)
    return tuple(sorted(out)) or None


def _periods() -> list:
    return sorted(_table("formulary_summary")["period"].astype(str).unique())


def _months_arg(month, periods: list, data: str = "formulary", fys: Optional[tuple] = None) -> tuple:
    """Month= as the months it picks of `periods`: the latest when not given, every one for
    ALL, else one YYYY-MM or a comma list of them; 400 for a month `periods` does not hold,
    naming the data the section serves (`data`: "No sales data for 2025-01"). Every section
    that takes Month= reads it here. With financial years `fys` (_fys_arg), no Month or ALL is
    every month of those years, and a month outside them is a 400."""
    s = _str(month)
    pool = [p for p in periods if _fy(p) in fys] if fys else periods
    if s is None:
        # the latest period, like HCG's monthly report; the whole year when one is picked
        return tuple(pool) if fys else tuple(periods[-1:])
    if s.upper() == "ALL":
        return tuple(pool)
    out = []
    for m in (x.strip() for x in s.split(LIST_SEP)):
        if not m:
            continue
        if not _PERIOD_RE.match(m):
            _bad(f"Invalid Month '{m}'. Use YYYY-MM, a comma list of them, or ALL")
        if m not in periods:
            _bad(f"No {data} data for {m}. Available months: {', '.join(periods)}")
        if fys and _fy(m) not in fys:
            _bad(f"{_month_label(m)} is not in {' or '.join(fy_label(f) for f in fys)}. Pick months of "
                 f"the year chosen, or leave Month out for the whole year")
        out.append(m)
    if not out:
        _bad("Month is empty. Use YYYY-MM, a comma list of them, or ALL")
    return tuple(sorted(set(out)))


def _segment_arg(segment, category) -> Optional[str]:
    """Segment=onco|non-onco, or the app-wide Category= (Onco Drugs / Other Drugs)."""
    segs = _choices(segment, _SEGMENT_IN, "Segment")
    seg = segs[0] if segs else None
    cat = da.resolve_category(_str(category))
    if cat:
        by_cat = {v: k for k, v in SEGMENTS.items()}.get(cat)
        if by_cat is None:
            _bad(f"Category '{category}' has no formulary compliance — it covers drugs only. "
                 f"Use Onco Drugs or Other Drugs (or Segment=onco / non-onco)")
        if seg and seg != by_cat:
            _bad(f"Segment '{segment}' and Category '{category}' disagree")
        seg = by_cat
    return seg


def _method_arg(method) -> str:
    s = _str(method)
    if s is None:
        return "pooled"
    if s.lower() not in METHODS:
        _bad(f"Invalid Method '{s}'. Use pooled or mean")
    return s.lower()


def _basis_arg(basis) -> str:
    s = _str(basis)
    if s is None:
        return "value"
    if s.lower() not in BASES:
        _bad(f"Invalid Basis '{s}'. Use value or qty")
    return s.lower()


def _type_arg(value) -> Optional[str]:
    """Type=IP / OP; IP,OP (both) or ALL is None."""
    t = _choices(value, {t: t for t in TYPES}, "Type")
    return t[0] if t else None


def _payers_arg(value) -> Optional[tuple]:
    return LF.payers_arg(value)


def _statuses_arg(value) -> Optional[tuple]:
    """Status= keeps every status named, even all of them: any status pick means drug lines
    only (consumables have none), so naming more statuses never brings consumables back."""
    return _choices(value, item_tags.STATUS_IN, "Status", every_is_none=False)


def _mnc_arg(value) -> Optional[tuple]:
    """Mnc= as MNC_FILTER keys, a preset (item_tags.MNC_PRESETS: 'overall-mnc', 'immuno-all') standing
    for its groups; 503 when given before the MNC list is built."""
    s = _str(value)
    if s is None:
        return None
    presets = {k.upper(): groups for k, _, groups in item_tags.MNC_PRESETS}
    parts = [x.strip() for x in s.split(LIST_SEP) if x.strip()]
    expanded = LIST_SEP.join(LIST_SEP.join(presets.get(p.upper(), (p,))) for p in parts)
    keys = _choices(expanded, item_tags.MNC_IN, "Mnc")
    item_tags.require_built()
    return keys


def _sales_segments_arg(value) -> Optional[tuple]:
    """Segment= of the sales views (consumption, MNC, revenue): onco, non-onco, consumables."""
    return _choices(value, _SALES_SEGMENT_IN, "Segment")


# Basis comes after Method and defaults to None: brand_rules and executive call this positionally
# up to Basis. The filters added since are keyword-only.
def _scope(Plant, Month, Type, Segment, Category, Payer, Method=None, Basis=None, *,
           Region=None, FY=None, Status=None, Mnc=None, PayerGroup=None, Item=None, Manufacturer=None,
           Generic=None) -> Scope:
    periods = _periods()                    # 503 first: nothing below means anything without data
    payers = _payers_arg(Payer)
    return Scope(
        plants=_plants_arg(Plant),
        months=_months_arg(Month, periods, fys=_fys_arg(FY, periods)),
        ptype=_type_arg(Type),
        segment=_segment_arg(Segment, Category),
        payers=payers,
        method=_method_arg(Method),
        basis=_basis_arg(Basis),
        regions=_regions_arg(Region),
        statuses=_statuses_arg(Status),
        mnc=_mnc_arg(Mnc),
        lines=LF.line_filters(payers, PayerGroup, Item, Manufacturer, Generic),
    )


# Scope field of each filter an endpoint may leave out (_not_applying). PayerGroup and Search (the
# item search: Item, Manufacturer, Generic) are the line filters (line_filters.not_applying).
_FILTER_FIELDS = {"Type": "ptype", "Payer": "payers", "Status": "statuses", "Mnc": "mnc"}


def _not_applying(sc: Scope, **why: str) -> tuple:
    """`sc` with the named filters cleared, and a NotApplied for each one that was given."""
    plain = {k: w for k, w in why.items() if k in _FILTER_FIELDS}
    given = tuple(NotApplied(k, w) for k, w in plain.items() if getattr(sc, _FILTER_FIELDS[k]) is not None)
    lines, line_na = LF.not_applying(sc.lines, payer_group=why.get("PayerGroup"), search=why.get("Search"))
    return sc._replace(**{_FILTER_FIELDS[k]: None for k in plain}, lines=lines), given + line_na


def not_applied_echo(na) -> list:
    return [n._asdict() for n in na]


def unit_echo(plants: Optional[tuple], names: dict, his_name=None) -> dict:
    """plant ('ALL', 'HC05' or 'HC05,HC06': the string every reader of scope.plant knows),
    plants ([] = all), plant_name ('All Hospitals', the unit's name, or 'N hospitals') and
    his_name (one unit only; `his_name` looks it up, default: the formulary tables')."""
    one = _one(plants)
    if one:
        name, his = names.get(one, one), (his_name or _his_name)(one)
    else:
        name, his = (f"{len(plants)} hospitals" if plants else "All Hospitals"), None
    return {"plant": LIST_SEP.join(plants) if plants else "ALL", "plants": list(plants or ()),
            "plant_name": name, "his_name": his}


def filter_echo(sc: Scope) -> dict:
    """The list filters as the scope echo carries them: regions, financial years of the months,
    payer (a comma string or ALL) and payers, statuses, mnc and the line filters (payer groups,
    items, manufacturers, generics; [] = no filter), and how each month's payers were matched."""
    return {"regions": list(sc.regions or ()), "fy": sorted({_fy(m) for m in sc.months}),
            "payer": LIST_SEP.join(sc.payers) if sc.payers else "ALL", "payers": list(sc.payers or ()),
            "statuses": list(sc.statuses or ()), "mnc": list(sc.mnc or ()), **LF.echo(sc.lines),
            "payer_methods": payer_methods(sc.months)}


def payer_methods(months) -> dict:
    """{period: 'id' | 'name'}: how the payers of each month were matched (the build's report)."""
    return LF.payer_methods(_month_reports(_validation()), months)


def no_id_note(months) -> Optional[str]:
    """line_filters.NOTE_NO_ID_MONTHS for the months matched by name, when there are any."""
    return LF.no_id_note(_month_reports(_validation()), months, _month_label)


def payer_pick_notes(sc) -> list:
    """[no_id_note] when `sc` (any module's scope: it has payers and lines) filters by payer or
    payer group over a month matched by name, whose lines carry no payer group; else []."""
    if not (sc.payers or sc.lines.payer_groups):
        return []
    note = no_id_note(sc.months)
    return [note] if note else []


def _measure(sc: Scope) -> str:
    """The column every amount and ratio of `sc` is summed from: drug cost, or units sold."""
    return BASES[sc.basis]


def _code(v) -> Optional[str]:
    """A material code as the tables store it ('101313', not 101313.0)."""
    s = _str(v)
    return re.sub(r"\.0+$", "", s) if s else None


# ── Filtering + arithmetic ────────────────────────────────────────────────────
def _category(df: pd.DataFrame) -> pd.Series:
    if "category" in df.columns:
        return df["category"].astype(str)
    # formulary_doctor_item carries no category: same first-digit rule the build uses.
    return df["material"].astype(str).str[:1].map(_CATEGORY_OF_DIGIT).fillna("")


def _cut(df: pd.DataFrame, sc: Scope, *, plant=True, months=True, ptype=True, payer=True,
         drugs=True) -> pd.DataFrame:
    """Rows of `df` in scope. The flags drop one filter for the views that ignore it (plant=False
    drops the Unit filter only: a ranking still keeps to the regions picked). The sales views
    set `segments` (consumables allowed) and call with drugs=False."""
    m = pd.Series(True, index=df.index)
    if plant and sc.plants:
        m &= df["plant"].astype(str).isin(sc.plants)
    if sc.regions:
        m &= regions.regions_of(df["plant"]).isin(sc.regions)
    if months:
        m &= df["period"].astype(str).isin(sc.months)
    if ptype and sc.ptype:
        m &= df["patient_type"].astype(str) == sc.ptype
    cat = _category(df)
    if sc.segments:
        m &= cat.isin([SALES_SEGMENTS[k] for k in sc.segments])
    elif sc.segment:
        m &= cat == SEGMENTS[sc.segment]
    elif drugs:
        m &= cat.isin(DRUGS)
    if payer and (sc.payers or sc.lines.payer_groups):
        m &= LF.payer_mask(df, sc.payers, sc.lines)
    if sc.statuses:
        m &= item_tags.status_mask(df, sc.statuses)
    if sc.mnc or sc.lines.searching:
        if "material" not in df.columns:
            raise RuntimeError("the MNC filter and the item search need item-level rows: clear them with "
                               "_not_applying first")
        if sc.mnc:
            m &= item_tags.mnc_mask(df, sc.mnc)
        if sc.lines.searching:
            m &= LF.search_mask(df, sc.lines)
    return df[m]


def _ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    den = a + b
    return a / den.where(den != 0) * 100


def _rollup(df: pd.DataFrame, keys: list, measure: str = "cost") -> pd.DataFrame:
    """Per `keys` ([] = one row): A / B / C cost, all drug cost (and its onco / non-onco
    split) and lines, and the ratios —
    pooled over both segments, per segment, and the mean of the segment ratios (a segment
    whose A + B is 0 is skipped). `measure` is the column summed (BASES: cost, or qty for
    the same figures in units); the output names stay the same either way."""
    cost = df[measure].astype(float)
    grp = df["formulary_group"].astype(str)
    cat = _category(df)
    d = pd.DataFrame({
        "formulary": cost.where(grp == "A", 0.0),
        "out_of_formulary": cost.where(grp == "B", 0.0),
        "non_formulary": cost.where(grp == "C", 0.0),
        "total": cost,
        "onco": cost.where(cat == ONCO, 0.0),
        "non_onco": cost.where(cat == NON_ONCO, 0.0),
        "lines": df["lines"].astype("int64"),
        "_oa": cost.where((grp == "A") & (cat == ONCO), 0.0),
        "_ob": cost.where((grp == "B") & (cat == ONCO), 0.0),
        "_na": cost.where((grp == "A") & (cat == NON_ONCO), 0.0),
        "_nb": cost.where((grp == "B") & (cat == NON_ONCO), 0.0),
    }, index=df.index)
    if keys:
        for k in keys:
            d[k] = df[k].astype(str)
        r = d.groupby(keys, sort=True).sum().reset_index()
    else:
        r = d.sum().to_frame().T
    r["pooled_pct"] = _ratio(r["formulary"], r["out_of_formulary"])
    r["onco_pct"] = _ratio(r["_oa"], r["_ob"])
    r["non_onco_pct"] = _ratio(r["_na"], r["_nb"])
    r["mean_pct"] = r[["onco_pct", "non_onco_pct"]].mean(axis=1)
    return r.drop(columns=["_oa", "_ob", "_na", "_nb"])


def _money(v) -> float:
    return round(float(v), 2) + 0.0         # + 0.0 turns -0.0 into 0.0


def _pct(v) -> Optional[float]:
    if v is None:
        return None
    f = float(v)
    return None if f != f else round(f, 4)


def _share(part, whole) -> Optional[float]:
    return _pct(float(part) / float(whole) * 100) if float(whole) else None


def _split(r, method: str) -> dict:
    """The A / B / C block every breakdown shares; compliance_pct follows Method."""
    return {"compliance_pct": _pct(r["mean_pct"] if method == "mean" else r["pooled_pct"]),
            "formulary": _money(r["formulary"]),
            "out_of_formulary": _money(r["out_of_formulary"]),
            "non_formulary": _money(r["non_formulary"]),
            "lines": int(r["lines"])}


def _unit_split(r) -> dict:
    """A unit's own consumption split: each group's share of its A + B + C (non formulary
    included, unlike the compliance %), so the three add to 100. None when A + B + C is 0."""
    whole = r["formulary"] + r["out_of_formulary"] + r["non_formulary"]
    return {"total": _money(whole),
            "formulary_share_pct": _share(r["formulary"], whole),
            "oof_share_pct": _share(r["out_of_formulary"], whole),
            "nf_share_pct": _share(r["non_formulary"], whole)}


# HCG's month heading ('Aug-26'), the same one the table filters label their months with.
_month_label = tq.month_label


def _fy(period: str) -> str:
    """'2026-08' -> '2026-27' (HCG's financial year runs April to March)."""
    y, m = int(period[:4]), int(period[5:7])
    s = y if m >= 4 else y - 1
    return f"{s}-{(s + 1) % 100:02d}"


@_cache
def _budget_book(version: tuple) -> dict:
    """Each unit's budget from HCG's PAN MIS: by (plant, month), and by (plant, FY) for the
    months the MIS does not list (the FY's latest). Empty when the MIS has not been built."""
    p = _data_dir() / f"{MIS_COMPLIANCE}.parquet"
    stamp = _stamp(p)
    if stamp is None:
        return {}
    by_month, by_fy = {}, {}
    for r in _read(str(p), stamp).dropna(subset=["budget_pct"]).sort_values("period").itertuples():
        by_month[(r.plant, r.period)] = float(r.budget_pct)
        by_fy[(r.plant, _fy(r.period))] = float(r.budget_pct)
    return {"month": by_month, "fy": by_fy}


# _budget's source when the months selected do not share one budget (a mid-year change, or a
# span across the April FY boundary, or a month the MIS sets none for): there is a budget, but
# no single one to set the span against. Pages word it apart from "no budget for this unit".
BUDGET_DIFFERS = "differs"


def _month_budgets(plant: str, periods) -> dict:
    """period -> the hospital's budget % that month (HCG's MIS month, else its FY's latest),
    None where the MIS sets none. {} before the MIS is built."""
    book = _budget_book(_version())
    if not book:
        return {}
    out = {}
    for p in periods:
        b = book["month"].get((plant, p))
        out[p] = book["fy"].get((plant, _fy(p))) if b is None else b
    return out


def _budget(plant: Optional[str], periods) -> tuple:
    """(budget %, source) of one hospital over `periods`. HCG sets budgets per unit, so all
    hospitals together have none (None, None); nor does a unit outside HCG's PAN list or a FY
    the MIS does not cover (None, None). A span whose months' budgets differ has no one budget
    either: (None, BUDGET_DIFFERS), so the page can say why. Before the MIS is built:
    TARGET_PCT."""
    if plant is None or not periods:
        return None, None
    by_month = _month_budgets(plant, periods)
    if not by_month:
        return float(TARGET_PCT), "default"
    vals = set(by_month.values())
    if vals == {None}:
        return None, None
    if len(vals) != 1:
        return None, BUDGET_DIFFERS
    return vals.pop(), "hcg_mis"


def budget_differs_note(plant: str, periods) -> Optional[str]:
    """Plain words for a span whose budgets differ ('HCG's MIS sets this unit 98% in Jun-26 and
    100% in Jul-26 to Aug-26, so the months selected are not set against one budget'); None
    when they do not."""
    if _budget(plant, periods)[1] != BUDGET_DIFFERS:
        return None
    by_value: dict = {}
    for p, b in sorted(_month_budgets(plant, periods).items()):
        by_value.setdefault(b, []).append(p)
    parts = [f"{'no budget' if b is None else f'{b:g}%'} {_months_words(ms)}"
             for b, ms in sorted(by_value.items(), key=lambda x: x[1][0])]
    said = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return f"HCG's MIS sets this unit {said}, so the months selected are not set against one budget."


def _months_words(months: list) -> str:
    """'in Aug-26', 'in Jun-26 to Aug-26' (one run of months), 'in Jun-26, Aug-26'."""
    index = [int(m[:4]) * 12 + int(m[5:7]) for m in months]
    if len(months) > 1 and index[-1] - index[0] == len(months) - 1:
        return f"in {_month_label(months[0])} to {_month_label(months[-1])}"
    return "in " + ", ".join(_month_label(m) for m in months)


@_cache
def _hospitals_at(version: tuple) -> dict:
    """SAP plant -> {his_code, his_name} as the latest period's sales name it."""
    s = _table("formulary_summary").sort_values("period")
    last = s.drop_duplicates("plant", keep="last")
    return {str(r["plant"]): {"his_code": str(r["hospital"]), "his_name": str(r["hospital_name"])}
            for r in last[["plant", "hospital", "hospital_name"]].to_dict("records")}


def _hospitals() -> dict:
    return _hospitals_at(_version())


def _his_name(plant: str) -> Optional[str]:
    """HIS location name of a SAP plant: from the sales tables, else the hospital map."""
    h = _hospitals().get(plant)
    if h:
        return h["his_name"]
    hm = da.hospital_map()
    m = hm[hm["sap_plant"].astype(str) == plant]
    return str(m["his_location_name"].iloc[0]) if len(m) else None


def _sap_names() -> dict:
    try:
        dp = da.load("dim_plant")
    except FileNotFoundError:
        return {}
    return {str(c): str(n) for c, n in zip(dp["plant"], dp["plant_name"])}


def _built_at() -> Optional[str]:
    v = _validation() or {}
    if v.get("built_at"):
        return str(v["built_at"])
    st = _stamp(_data_dir() / "formulary_summary.parquet")
    return datetime.fromtimestamp(st[0] / 1e9, tz=timezone.utc).isoformat(timespec="seconds") if st else None


def _month_reports(v: Optional[dict]) -> dict:
    """period -> that month's section of the validation report."""
    if not isinstance(v, dict):
        return {}
    m = v.get("months", v)
    if isinstance(m, list):
        return {str(x["period"]): x for x in m if isinstance(x, dict) and x.get("period")}
    if isinstance(m, dict):
        return {str(k): x for k, x in m.items() if _PERIOD_RE.match(str(k)) and isinstance(x, dict)}
    return {}


# What the amounts are, per Basis, in the notes' own words ("... on drug cost").
MEASURE_WORDS = {"value": "drug cost", "qty": "units sold"}
NOTE_RATIO_ON = ("Compliance = Formulary ÷ (Formulary + Out of Formulary), on {measure}. Non Formulary "
                 "is outside the ratio; consumables are excluded.")
NOTE_RATIO = NOTE_RATIO_ON.format(measure=MEASURE_WORDS["value"])
NOTE_UNITS = ("Quantity view: every amount is a count of units sold — tablets, vials, bottles and so on added "
              "together, as the sales files keep no unit of measure — and every % is a ratio of those counts. "
              "It is not set against HCG's budget, which is a drug-cost target; Value gives the figures HCG budgets.")
# The notes' own word for the amount itself ("drug spend"), per Basis.
AMOUNT_WORDS = {"value": "spend", "qty": "units sold"}
NOTE_METHOD_ON = {
    "pooled": "Pooled: one ratio over onco and non-onco drug {amount} together (HCG's current method).",
    "mean": ("Mean: the average of the onco ratio and the non-onco ratio (HCG's earlier method); a segment "
             "with no formulary or out-of-formulary {amount} is left out."),
}
NOTE_METHOD = {k: v.format(amount=AMOUNT_WORDS["value"]) for k, v in NOTE_METHOD_ON.items()}
NOTE_SEGMENT = "Onco / Non-Onco follow the material code's first digit (1 = onco, 2 = non-onco)."
NOTE_VIEWS = ("The trend ignores the Month and Year filters, the hospital ranking shows every unit of the "
              "regions picked whatever the Unit filter (the units picked are marked), and the scheme views count "
              "GOV-billed drug lines only, whatever the Payer filter.")
# A ranking beside a Unit filter (brand rules, spend, purchases): said only when units are picked.
NOTE_RANKING = ("The hospital ranking shows every unit of the regions picked whatever the Unit filter; the units "
                "picked are marked.")
NOTE_MONTHS = ("Several months are selected: amounts are summed first and the ratio is taken once — never an "
               "average of monthly percentages.")
NOTE_NO_DATA_ON = "No formulary drug {amount} for {name} in this selection."


def _ratio_note(basis: str) -> str:
    return NOTE_RATIO_ON.format(measure=MEASURE_WORDS[basis])


def _method_note(method: str, basis: str) -> str:
    return NOTE_METHOD_ON[method].format(amount=AMOUNT_WORDS[basis])


def _page_notes(basis: str) -> list:
    """The page's general notes (meta), in the words of `basis`. The overview's ratio and method
    notes are these same strings, so a page that lists both shows each note once. On value they
    are HCG's wording, byte for byte as before Basis existed."""
    notes = [_ratio_note(basis), _method_note("pooled", basis), _method_note("mean", basis), NOTE_SEGMENT]
    if basis == "qty":
        notes.append(NOTE_UNITS)
    return notes


# ── Endpoints ─────────────────────────────────────────────────────────────────
@router.get("/formulary/meta")
def formulary_meta(Basis: str = Query(None)):
    # Basis words the notes and nothing else. No data is said first (503), as on every endpoint.
    _table("formulary_summary")
    return _meta_cached(_basis_arg(Basis), _version())


@_cache
def _meta_cached(basis: str, version: tuple) -> dict:
    periods = _periods()
    names = _sap_names()
    hospitals = [{"plant": p, "name": names.get(p, h["his_name"]), "his_code": h["his_code"],
                  "his_name": h["his_name"]} for p, h in _hospitals().items()]
    hospitals.sort(key=lambda h: h["his_name"])
    reports = _month_reports(_validation())
    s = _table("formulary_summary")
    return {
        "months": periods,
        "latest": periods[-1] if periods else None,
        "month_labels": {p: _month_label(p) for p in periods},
        "hospitals": hospitals,
        "types": list(TYPES),
        "segments": [{"key": k, "label": v} for k, v in SEGMENT_LABELS.items()],
        # the payer buckets the data holds (keys, as before), with their labels, and the payer groups
        # under each (the Payer group chip; a bucket with one group offers none)
        "payers": [o["key"] for o in LF.payer_options(s)],
        "payer_options": LF.payer_options(s),
        "payer_groups": LF.payer_group_options(s),
        "payer_methods": payer_methods(periods),
        "methods": [{"key": k, "label": v} for k, v in METHODS.items()],
        # The dashboard's filters: units with their region, the regions holding them, the
        # statuses drug lines have, the consumption views' segments and HCG's MNC list.
        "units": unit_options(s["plant"], names),
        "regions": regions.region_options(s["plant"].astype(str).unique()),
        "statuses": item_tags.status_options(s),
        "consumption_segments": [{"key": k, "label": v} for k, v in SALES_SEGMENT_LABELS.items()],
        "mnc_groups": item_tags.mnc_options(),
        "mnc_measures": item_tags.mnc_measures(),
        "mnc_presets": item_tags.mnc_presets(),
        "mnc_list": item_tags.mnc_list_meta(),
        "target_pct": TARGET_PCT,
        # Which workbook the unit budgets come from (None until the MIS is built).
        "hcg_mis": _mis_source(),
        "built_at": _built_at(),
        "sources": {
            "sales": "HIS IP + OP pharmacy sales — HCG's monthly consolidated files",
            "item_master": "HCG Item Master of the same month",
            "payer_master": ("HCG payer master (Customer VS Agreement, Nov 2026): payer id -> customer, then "
                             "agreement at the unit; months without payer ids by name + "
                             "app/data/reference/payer_overrides.csv"),
            "hospital_map": "app/data/reference/hospital_map.csv",
            # file, sheet, rows and totals per month — the scalar fields of the build's report
            "months": {p: {k: x for k, x in rep.items()
                           if isinstance(x, (str, int, float)) and not isinstance(x, bool)}
                       for p, rep in sorted(reports.items())},
        },
        "notes": _page_notes(basis),
    }


def unit_options(plants: pd.Series, names: dict, his_name=None) -> list:
    """The Unit filter's options for `plants` (a table's plant column): [{plant, name, his_name,
    region}], by HIS name (`his_name` looks it up, default: the formulary tables')."""
    out = []
    for p in sorted(plants.astype(str).unique()):
        his = (his_name or _his_name)(p)
        out.append({"plant": p, "name": names.get(p, his or p), "his_name": his, "region": regions.region_of(p)})
    return sorted(out, key=lambda u: (u["his_name"] or u["name"], u["plant"]))


@router.get("/formulary/overview")
def formulary_overview(Plant: str = Query(None), Month: str = Query(None), Type: str = Query(None),
                       Segment: str = Query(None), Category: str = Query(None),
                       Payer: str = Query(None), Method: str = Query(None), Basis: str = Query(None),
                       Region: str = Query(None), FY: str = Query(None), Status: str = Query(None),
                       Mnc: str = Query(None), PayerGroup: str = Query(None), Item: str = Query(None),
                       Manufacturer: str = Query(None), Generic: str = Query(None)):
    sc = _scope(Plant, Month, Type, Segment, Category, Payer, Method, Basis, Region=Region, FY=FY,
                Status=Status, Mnc=Mnc, PayerGroup=PayerGroup, Item=Item, Manufacturer=Manufacturer,
                Generic=Generic)
    sc, na = _not_applying(sc, Status=WHY_STATUS_COMPLIANCE, Mnc=WHY_MNC_NOT_ITEMS, Search=WHY_SEARCH_NOT_ITEMS)
    return _overview_cached(sc, na, _version())


@_cache
def _overview_cached(sc: Scope, na: tuple, version: tuple) -> dict:
    s = _table("formulary_summary")
    periods = _periods()
    names = _sap_names()
    hosp = _hospitals()
    method = sc.method
    measure = _measure(sc)
    # HCG's budget is a drug-cost target, so only the value view is set against it.
    judged = sc.basis == "value"
    drugs = _cut(s, sc)

    h = _rollup(drugs, [], measure).iloc[0]
    sp = _split(h, method)
    headline = {"compliance_pct": sp["compliance_pct"], "pooled_pct": _pct(h["pooled_pct"]),
                "mean_pct": _pct(h["mean_pct"]), "onco_pct": _pct(h["onco_pct"]),
                "non_onco_pct": _pct(h["non_onco_pct"]), "formulary": sp["formulary"],
                "out_of_formulary": sp["out_of_formulary"], "non_formulary": sp["non_formulary"],
                "total": _money(h["total"]), "lines": sp["lines"],
                # the ratio's denominator (A + B) and HCG's MIS budget, beside the %
                "in_ratio": _money(h["formulary"] + h["out_of_formulary"])}
    one = _one(sc.plants)
    headline["budget_pct"], headline["budget_source"] = _budget(one, sc.months) if judged else (None, None)

    t = _rollup(_cut(s, sc, months=False), ["period"], measure).set_index("period")
    trend = []
    for p in periods:
        r = t.loc[p] if p in t.index else None
        row = {"period": p, "label": _month_label(p)}
        if r is None:
            row.update({"compliance_pct": None, "pooled_pct": None, "mean_pct": None, "formulary": 0.0,
                        "out_of_formulary": 0.0, "non_formulary": 0.0, "lines": 0})
        else:
            sp = _split(r, method)
            row.update({"compliance_pct": sp["compliance_pct"], "pooled_pct": _pct(r["pooled_pct"]),
                        "mean_pct": _pct(r["mean_pct"]), "formulary": sp["formulary"],
                        "out_of_formulary": sp["out_of_formulary"],
                        "non_formulary": sp["non_formulary"], "lines": sp["lines"]})
        # HCG's MIS table per month: Budget beside Actual, and the amounts behind the %.
        row.update({"budget_pct": _budget(one, [p])[0] if judged else None,
                    "in_ratio": _money(row["formulary"] + row["out_of_formulary"]),
                    "total": _money(row["formulary"] + row["out_of_formulary"] + row["non_formulary"])})
        trend.append(row)

    seg = _rollup(drugs.assign(_seg=_category(drugs)), ["_seg"], measure).set_index("_seg")
    segments = []
    for key, cat in SEGMENTS.items():
        r = seg.loc[cat] if cat in seg.index else None
        # Within one segment pooled and mean are the same ratio.
        sp = _split(r, "pooled") if r is not None else {
            "compliance_pct": None, "formulary": 0.0, "out_of_formulary": 0.0, "non_formulary": 0.0, "lines": 0}
        segments.append({"key": key, "label": SEGMENT_LABELS[key], **sp})

    ty = _rollup(drugs, ["patient_type"], measure).set_index("patient_type")
    by_type = [{"type": k, **(_split(ty.loc[k], method) if k in ty.index else {
        "compliance_pct": None, "formulary": 0.0, "out_of_formulary": 0.0, "non_formulary": 0.0, "lines": 0})}
        for k in TYPES]

    every_unit = _cut(s, sc, plant=False)
    hb = _rollup(every_unit, ["plant"], measure)
    by_hospital = []
    for r in hb.to_dict("records"):
        p = r["plant"]
        hh = hosp.get(p, {"his_code": None, "his_name": None})
        by_hospital.append({"plant": p, "name": names.get(p, hh["his_name"] or p),
                            "his_code": hh["his_code"], "his_name": hh["his_name"],
                            **_split(r, method), "budget_pct": _budget(p, sc.months)[0] if judged else None,
                            "rank": None, "selected": p in (sc.plants or ()), **_unit_split(r)})
    # Worst first; a hospital with no A + B spend has no ratio, so no rank, and goes last.
    by_hospital.sort(key=lambda x: (x["compliance_pct"] is None,
                                    x["compliance_pct"] if x["compliance_pct"] is not None else 0.0,
                                    -x["out_of_formulary"], x["his_name"] or ""))
    for i, x in enumerate(b for b in by_hospital if b["compliance_pct"] is not None):
        x["rank"] = i + 1
    # Every hospital together, from the ranking's own rows: the network figure and the unit
    # split's Total row both come from it.
    net = _rollup(every_unit, [], measure).iloc[0]

    # by_class and the scheme blocks keep their `cost` key on every basis: it holds the measure.
    total = float(drugs[measure].sum())
    cl = (drugs.groupby(["formulary_class", "formulary_group"], as_index=False)[[measure, "lines"]].sum()
          .sort_values(["formulary_group", measure], ascending=[True, False]))
    by_class = [{"formulary_class": r["formulary_class"], "formulary_group": r["formulary_group"],
                 "cost": _money(r[measure]), "lines": int(r["lines"]), "share_pct": _share(r[measure], total)}
                for r in cl.to_dict("records")]

    # Scheme views: GOV lines only, whatever the Payer filter; shares are of the drug
    # spend of ALL payers in the same scope (per segment for the segment rows).
    every_payer = _cut(s, sc, payer=False)
    cat_all = _category(every_payer)
    tot_all = float(every_payer[measure].sum())
    tot_seg = {k: float(every_payer.loc[cat_all == c, measure].sum()) for k, c in SEGMENTS.items()}
    # the payer groups picked under GOV narrow the scheme views; groups of other payers do not apply
    gov = every_payer[LF.payer_mask(every_payer, None, sc.lines, buckets=(SCHEME_PAYER,))]
    outside = LF.groups_outside(sc.lines, (SCHEME_PAYER,))

    def scheme_figure(k: pd.DataFrame) -> dict:
        kc = _category(k)
        block = {"cost": _money(k[measure].sum()), "lines": int(k["lines"].sum()),
                 "share_pct": _share(k[measure].sum(), tot_all)}
        for key, c in SEGMENTS.items():
            v = float(k.loc[kc == c, measure].sum())
            block[key.replace("-", "_")] = {"cost": _money(v), "share_pct": _share(v, tot_seg[key])}
        return block

    scheme: dict = {kind: scheme_figure(gov[gov["formulary_class"].astype(str).isin(classes)])
                    for kind, classes in SCHEME_CLASSES.items()}
    # HCG's third brand figure: restricted brands billed to cash & TPA patients (Task 4).
    cash_tpa = every_payer[every_payer["payer_bucket"].astype(str).isin(CASH_TPA_PAYERS)]
    scheme["restricted_cash_tpa"] = scheme_figure(
        cash_tpa[cash_tpa["formulary_class"].astype(str).isin(SCHEME_CLASSES["restricted"])])
    scheme["gov_total"] = _money(gov[measure].sum())
    # The amounts every share above divides by (all payers' drug spend in the same scope).
    scheme["base"] = {"all": _money(tot_all), "onco": _money(tot_seg["onco"]),
                      "non_onco": _money(tot_seg["non-onco"])}

    notes = [_ratio_note(sc.basis), _method_note(method, sc.basis), NOTE_SEGMENT, NOTE_VIEWS]
    if sc.basis == "qty":
        notes.append(NOTE_UNITS)
    if len(sc.months) > 1:
        notes.append(NOTE_MONTHS)
    if sc.segment and method == "mean":
        notes.append("Only one segment is selected, so the mean method equals that segment's own ratio.")
    if headline["budget_source"] == BUDGET_DIFFERS:
        notes.append(budget_differs_note(one, sc.months))
    if sc.plants and drugs.empty:
        notes.append(NOTE_NO_DATA_ON.format(amount=AMOUNT_WORDS[sc.basis], name=unit_echo(sc.plants, names)["plant_name"]))
    na = na + ((NotApplied(outside.filter, f"Scheme views: {outside.why}"),) if outside else ())
    notes += [n.why for n in na]
    no_id = no_id_note(sc.months)
    if no_id:
        notes.append(no_id)

    return {
        "headline": headline,
        "scope": {**unit_echo(sc.plants, names), "months": list(sc.months),
                  "type": sc.ptype or "ALL", "segment": sc.segment or "ALL", **filter_echo(sc),
                  "method": method, "basis": sc.basis, "budget_judged": judged,
                  "not_applied": not_applied_echo(na)},
        "trend": trend,
        "segments": segments,
        "by_type": by_type,
        "by_hospital": by_hospital,
        # The same figure over every hospital (the ranking's own scope): the reference a unit is
        # set against. Equals the All-hospitals headline of the same filters.
        "network": {"compliance_pct": _split(net, method)["compliance_pct"]},
        # The unit split over every hospital together (by_hospital's rows and filters, on the
        # basis): the Total row under each unit's split. Its shares are a ratio of the summed
        # amounts, never an average of the units' shares.
        "unit_mix_total": {"formulary": _money(net["formulary"]),
                           "out_of_formulary": _money(net["out_of_formulary"]),
                           "non_formulary": _money(net["non_formulary"]), **_unit_split(net)},
        "by_class": by_class,
        "scheme": scheme,
        "consumption": _consumption(s, sc),
        "by_payer": _by_payer(s, sc),
        "notes": notes,
        "data_as_of": _built_at(),
    }


NOTE_CONSUMPTION_ON = (
    "HCG's 'Onco and Non Onco Formulary Consumption' table, on {measure} (consumables excluded). Every % here "
    "is the value ÷ that row's total consumption (Formulary + Out of formulary + Non formulary), so non "
    "formulary IS in this denominator — unlike the compliance %, which is Formulary ÷ (Formulary + Out of "
    "formulary). Scheme = GOV-billed lines; cash & TPA = CASH and CASH(TPA). The table shows every payer and "
    "both segments whatever the Payer and Segment filters; Month, hospital and IP/OP apply.")
NOTE_CONSUMPTION = NOTE_CONSUMPTION_ON.format(measure=MEASURE_WORDS["value"])


def _consumption(s: pd.DataFrame, sc: Scope) -> dict:
    """HCG's spend-email table: per segment (and both together) F / B / C, their total, and
    restricted / preferred brand spend for scheme and restricted for cash & TPA, each with
    its share of that segment's total consumption."""
    d = _cut(s, sc._replace(segment=None), payer=False)          # drugs, every payer
    measure = _measure(sc)
    cat = _category(d)
    cls = d["formulary_class"].astype(str)
    grp = d["formulary_group"].astype(str)
    payer = d["payer_bucket"].astype(str)
    gov = payer == SCHEME_PAYER
    restricted = cls.isin(SCHEME_CLASSES["restricted"])
    parts = {"formulary": grp == "A", "out_of_formulary": grp == "B", "non_formulary": grp == "C",
             "restricted_scheme": restricted & gov,
             "preferred_scheme": cls.isin(SCHEME_CLASSES["preferred"]) & gov,
             "restricted_cash_tpa": restricted & payer.isin(CASH_TPA_PAYERS)}
    pct_name = {"formulary": "formulary_pct", "out_of_formulary": "oof_pct", "non_formulary": "nf_pct"}
    rows = []
    for key, label, seg in (("onco", "Onco", cat == ONCO), ("non-onco", "Non-Onco", cat == NON_ONCO),
                            ("all", "Total", cat.isin(DRUGS))):
        v = {k: float(d.loc[seg & m, measure].sum()) for k, m in parts.items()}
        total = v["formulary"] + v["out_of_formulary"] + v["non_formulary"]
        row = {"segment": key, "label": label}
        for k in ("formulary", "out_of_formulary", "non_formulary"):
            row[k] = _money(v[k])
        row["total"] = _money(total)
        for k in ("formulary", "out_of_formulary", "non_formulary"):
            row[pct_name[k]] = _share(v[k], total)
        for k in ("restricted_scheme", "preferred_scheme", "restricted_cash_tpa"):
            row[k] = _money(v[k])
            row[f"{k}_pct"] = _share(v[k], total)
        rows.append(row)
    return {"scope_note": NOTE_CONSUMPTION_ON.format(measure=MEASURE_WORDS[sc.basis]), "rows": rows}


def _by_payer(s: pd.DataFrame, sc: Scope) -> dict:
    """The spend email's payer-wise consumption (consumables included) and the layout of HCG's
    S5 'Summary' pivot (drug cost by class x payer, onco / non-onco x IP / OP). Every payer,
    both segments, whatever the Payer and Segment filters. Amounts are of the Basis measure."""
    d = _cut(s, sc._replace(segment=None), payer=False, drugs=False)
    measure = _measure(sc)
    cat = _category(d)
    pay = d["payer_bucket"].astype(str)
    ptype = d["patient_type"].astype(str)
    amount = d[measure].astype(float)

    def figures(m: pd.Series) -> dict:
        c = amount[m]
        onco, non_onco = float(c[cat == ONCO].sum()), float(c[cat == NON_ONCO].sum())
        consumables = float(c[cat == CONSUMABLES].sum())
        drugs = d[m & cat.isin(DRUGS)]
        r = _rollup(drugs, [], measure).iloc[0]
        return {"onco": _money(onco), "non_onco": _money(non_onco), "consumables": _money(consumables),
                "drugs": _money(onco + non_onco), "total": _money(onco + non_onco + consumables),
                "onco_ip": _money(c[(cat == ONCO) & (ptype == "IP")].sum()),
                "onco_op": _money(c[(cat == ONCO) & (ptype == "OP")].sum()),
                "non_onco_ip": _money(c[(cat == NON_ONCO) & (ptype == "IP")].sum()),
                "non_onco_op": _money(c[(cat == NON_ONCO) & (ptype == "OP")].sum()),
                **{k: v for k, v in _split(r, sc.method).items() if k != "lines"}}

    rows = [{"payer": o["key"], "label": o["label"], **figures(pay == o["key"])} for o in LF.payer_options(d)]
    rows.append({"payer": "ALL", "label": "All payers", **figures(pd.Series(True, index=d.index))})
    whole = rows[-1]["total"]
    for r in rows:
        r["share_pct"] = _share(r["total"], whole)
    # each bucket's payer groups (the drill-down's second layer); a bucket with one group has none
    group = d["payer_group"].astype(str) if "payer_group" in d.columns else None
    for r in rows[:-1]:
        offered = [o for o in LF.payer_group_options(d) if o["bucket"] == r["payer"]]
        r["groups"] = []
        for o in offered:
            g = figures((pay == r["payer"]) & (group == o["label"]))
            r["groups"].append({"key": o["key"], "label": o["label"], "total": g["total"], "drugs": g["drugs"],
                                "consumables": g["consumables"], "share_pct": _share(g["total"], whole),
                                "compliance_pct": g["compliance_pct"]})

    drugs = d[cat.isin(DRUGS)]
    dc = _category(drugs).map({ONCO: "onco", NON_ONCO: "non_onco"})
    key = dc + "_" + drugs["patient_type"].astype(str).str.lower()
    cells = ["onco_ip", "onco_op", "non_onco_ip", "non_onco_op"]
    classes = []
    if not drugs.empty:
        pv = (drugs.assign(_k=key.values, _v=drugs[measure].astype(float))
              .groupby(["formulary_class", "formulary_group", "payer_bucket", "_k"])["_v"].sum()
              .unstack("_k").reindex(columns=cells).fillna(0.0).reset_index())
        # Excel's pivot order: class name, then payer
        pv = pv.astype({"formulary_class": str, "payer_bucket": str}).sort_values(
            ["formulary_class", "payer_bucket"], kind="mergesort")
        for r in pv.to_dict("records"):
            onco, non_onco = r["onco_ip"] + r["onco_op"], r["non_onco_ip"] + r["non_onco_op"]
            classes.append({"formulary_class": r["formulary_class"], "formulary_group": str(r["formulary_group"]),
                            "payer": r["payer_bucket"], "onco_ip": _money(r["onco_ip"]),
                            "onco_op": _money(r["onco_op"]), "onco": _money(onco),
                            "non_onco_ip": _money(r["non_onco_ip"]), "non_onco_op": _money(r["non_onco_op"]),
                            "non_onco": _money(non_onco), "total": _money(onco + non_onco)})
    return {"rows": rows, "classes": classes}


def _last(df: pd.DataFrame, keys: list, cols: list) -> pd.DataFrame:
    """Latest period's value of descriptive `cols` per `keys` (names can be re-spelt between
    months' masters; the newest wins)."""
    return (df.sort_values("period").drop_duplicates(keys, keep="last")[keys + cols])


def _round(df: pd.DataFrame, money=(), pct=(), qty=()) -> pd.DataFrame:
    for c in money:
        df[c] = df[c].astype(float).round(2) + 0.0
    for c in pct:
        df[c] = df[c].astype(float).round(4)
    for c in qty:
        df[c] = df[c].astype(float).round(3) + 0.0
    return df


def _page(request: Request, frame: pd.DataFrame, sum_cols: Optional[list] = None, *,
          facets: Sequence[tq.Facet] = (), scope: Sequence[tq.ScopeChip] = ()) -> dict:
    # Same {data,total} paging / sort / search contract as every *-table endpoint; with
    # sum_cols, also {sums} over the filtered rows for the table's totals row. The frame is
    # already aggregated over the page's filters (`scope`, echoed with facets=1); `facets`
    # filter its rows, so sums follow them while share_pct stays a share of the whole selection.
    # A page holds at most the Export CSV's page (tq.EXPORT_MAX_PAGE): the exports and the
    # purchase lists page through here too.
    return da.paginate("formulary", None, request.query_params, col_map={}, frame=frame,
                       sum_cols=sum_cols, facets=facets, scope=scope, max_page_size=tq.EXPORT_MAX_PAGE)


def scope_chips(sc: Scope, *extra: tq.ScopeChip) -> tuple:
    """The page filters a list was aggregated over, as table scope chips, then `extra`."""
    chips = [tq.plants_chip(sc.plants), *list_chips(sc), tq.months_chip(sc.months, _periods())]
    if sc.ptype:
        chips.append(tq.chip("Type", "Patient type", sc.ptype))
    if sc.segment:
        chips.append(tq.chip("Segment", "Segment", sc.segment, SEGMENT_LABELS[sc.segment]))
    if sc.segments:
        chips.append(tq.list_chip("Segment", "Segment", sc.segments, SALES_SEGMENT_LABELS))
    if sc.payers:
        chips.append(tq.list_chip("Payer", "Payer", sc.payers, {}))
    if sc.statuses:
        chips.append(tq.list_chip("Status", "Formulary status", sc.statuses, item_tags.STATUSES))
    if sc.mnc:
        chips.append(tq.list_chip("Mnc", "MNC list", sc.mnc, item_tags.MNC_FILTER))
    chips += LF.chips(sc.lines, tq)
    if sc.method != "pooled":
        chips.append(tq.chip("Method", "Method", sc.method, METHODS[sc.method]))
    if sc.basis != "value":
        chips.append(tq.chip("Basis", "Counted in", sc.basis, BASIS_LABELS[sc.basis]))
    return (*chips, *extra)


def list_chips(sc) -> list:
    """The Region chip, when regions were picked (any scope with a `regions` field)."""
    return [tq.list_chip("Region", "Region", sc.regions, {})] if sc.regions else []


def paged(request: Request, frame: pd.DataFrame, sum_cols: Optional[list] = None, *, na: tuple = (),
          facets: Sequence[tq.Facet] = (), scope: Sequence[tq.ScopeChip] = ()) -> dict:
    """_page, plus `not_applied` when this list was given filters it does not apply (the list
    contract is unchanged otherwise)."""
    page = _page(request, frame, sum_cols, facets=facets, scope=scope)
    return {**page, "not_applied": not_applied_echo(na)} if na else page


# The items tables' own filters (Month, Hospital and Category come from their columns).
CLASS_FACET = tq.Facet("formulary_class", "Formulary class")
ITEM_FACETS = (CLASS_FACET, tq.Facet("manufacturer", "Manufacturer"))


def _drill_type(sc: Scope) -> None:
    if sc.ptype:
        _bad("The doctor × item table is not split by patient type — drop Type (IP and OP together)")


def _biggest_first(r: pd.DataFrame, sc: Scope) -> pd.DataFrame:
    """An item list's order: largest on the Basis measure first. Rows keep both `cost` and `qty`
    on every basis; on units, equal counts fall back to the dearer row."""
    m = _measure(sc)
    return r.sort_values([m] if m == "cost" else [m, "cost"], ascending=False, kind="mergesort")


@router.get("/formulary/doctors")
def formulary_doctors(request: Request, Plant: str = Query(None), Month: str = Query(None),
                      Type: str = Query(None), Segment: str = Query(None), Category: str = Query(None),
                      Payer: str = Query(None), Method: str = Query(None), Material: str = Query(None),
                      Basis: str = Query(None), Region: str = Query(None), FY: str = Query(None),
                      Status: str = Query(None), Mnc: str = Query(None), PayerGroup: str = Query(None),
                      Item: str = Query(None), Manufacturer: str = Query(None), Generic: str = Query(None)):
    sc = _scope(Plant, Month, Type, Segment, Category, Payer, Method, Basis, Region=Region, FY=FY,
                Status=Status, Mnc=Mnc, PayerGroup=PayerGroup, Item=Item, Manufacturer=Manufacturer,
                Generic=Generic)
    sc, na = _not_applying(sc, Status=WHY_STATUS_DOCTORS, Mnc=WHY_MNC_NOT_ITEMS, Search=WHY_SEARCH_NOT_ITEMS)
    material = _code(Material)
    if material:
        _drill_type(sc)
        return paged(request, _item_doctors_cached(sc, material, _version()), sum_cols=ITEM_SUMS, na=na,
                     facets=(CLASS_FACET,), scope=scope_chips(sc, tq.chip("Material", "Item", material)))
    return paged(request, _doctors_cached(sc, _version()), sum_cols=DOCTOR_SUMS, na=na, scope=scope_chips(sc))


DOCTOR_SUMS = ["formulary", "out_of_formulary", "non_formulary", "total", "onco", "non_onco", "lines"]
ITEM_SUMS = ["cost", "qty", "lines"]


@_cache
def _doctors_cached(sc: Scope, version: tuple) -> pd.DataFrame:
    d = _cut(_table("formulary_by_doctor"), sc)
    keys = ["plant", "doctor_id"]
    r = _rollup(d, keys, _measure(sc))          # amounts (and the default OOF-first order) on the basis
    r = r.merge(_last(d.astype({k: str for k in keys}), keys, ["doctor_name", "hospital_name"]),
                on=keys, how="left")
    r["compliance_pct"] = r["mean_pct"] if sc.method == "mean" else r["pooled_pct"]
    oof = float(r["out_of_formulary"].sum())
    r["oof_share_pct"] = r["out_of_formulary"] / oof * 100 if oof else np.nan
    # the doctor's whole drug spend (A + B + C) and its onco / non-onco split
    r["total"] = r["formulary"] + r["out_of_formulary"] + r["non_formulary"]
    r = _round(r, money=("formulary", "out_of_formulary", "non_formulary", "total", "onco", "non_onco"),
               pct=("compliance_pct", "oof_share_pct"))
    r = r.sort_values(["out_of_formulary", "non_formulary"], ascending=False, kind="mergesort")
    return r[["doctor_id", "doctor_name", "plant", "hospital_name", "formulary", "out_of_formulary",
              "non_formulary", "compliance_pct", "oof_share_pct", "lines", "total", "onco",
              "non_onco"]].reset_index(drop=True)


@_cache
def _item_doctors_cached(sc: Scope, material: str, version: tuple) -> pd.DataFrame:
    d = _cut(_table("formulary_doctor_item"), sc, ptype=False)
    d = d[d["material"].astype(str) == material].astype({"plant": str, "doctor_id": str})
    keys = ["plant", "doctor_id", "formulary_class"]
    r = d.groupby(keys, as_index=False)[["cost", "qty", "lines"]].sum()
    r = r.merge(_last(d, ["plant", "doctor_id"], ["doctor_name"]), on=["plant", "doctor_id"], how="left")
    hosp = _hospitals()
    r["hospital_name"] = r["plant"].map(lambda p: hosp.get(p, {}).get("his_name"))
    r = _biggest_first(_round(r, money=("cost",), qty=("qty",)), sc)
    return r[["doctor_id", "doctor_name", "plant", "hospital_name", "formulary_class", "cost", "qty",
              "lines"]].reset_index(drop=True)


def _items(d: pd.DataFrame, describe: pd.DataFrame) -> pd.DataFrame:
    """One row per (material, class): sums, hospitals = plants it was billed at, and the
    descriptive columns from `describe` (latest month's master)."""
    d = d.astype({"material": str, "plant": str})
    keys = ["material", "formulary_class", "formulary_group"]
    r = d.groupby(keys, as_index=False).agg(cost=("cost", "sum"), qty=("qty", "sum"),
                                            lines=("lines", "sum"), hospitals=("plant", "nunique"))
    return r.merge(describe, on="material", how="left")


def _describe(by_item: pd.DataFrame) -> pd.DataFrame:
    d = by_item.astype({"material": str})
    return _last(d, ["material"], ["material_desc", "generic_name", "manufacturer", "category"])


@_cache
def _describe_all(version: tuple) -> pd.DataFrame:
    return _describe(_table("formulary_by_item"))


ITEM_COLUMNS = ["material", "material_desc", "generic_name", "manufacturer", "category", "formulary_class",
                "formulary_group", "formulary_status", "formulary_status_label", "cost", "qty", "lines",
                "share_pct", "hospitals"]
STATUS_FACET = tq.Facet("formulary_status_label", "Formulary status")
# The doctor x item table holds out-of-formulary and non-formulary lines only.
DOCTOR_ITEM_STATUSES = ("non-formulary", "out-of-formulary")


def _item_statuses(Status, Group, doctor: Optional[str]) -> tuple:
    """The statuses an items list shows: Status= (ALL: every drug status, or, for one doctor,
    the two the doctor x item table holds), else the one of Group=, else out of formulary."""
    group = _choice(Group, {g: g for g in GROUPS}, "Group")
    if _str(Status) is not None:
        if group:
            _bad("Use Status= (one or more formulary statuses) or Group= (one formulary group), not both")
        statuses = _statuses_arg(Status) or (DOCTOR_ITEM_STATUSES if doctor else tuple(item_tags.STATUSES))
    else:
        statuses = (item_tags.STATUS_OF_GROUP[group or "B"],)
    if doctor and not set(statuses) <= set(DOCTOR_ITEM_STATUSES):
        _bad("Doctor= lists out-of-formulary (B) or non-formulary (C) items only: use Status=out-of-formulary "
             "and/or non-formulary")
    return statuses


@router.get("/formulary/items")
def formulary_items(request: Request, Plant: str = Query(None), Month: str = Query(None),
                    Type: str = Query(None), Segment: str = Query(None), Category: str = Query(None),
                    Payer: str = Query(None), Group: str = Query(None), Doctor: str = Query(None),
                    Basis: str = Query(None), Region: str = Query(None), FY: str = Query(None),
                    Status: str = Query(None), Mnc: str = Query(None), PayerGroup: str = Query(None),
                    Item: str = Query(None), Manufacturer: str = Query(None), Generic: str = Query(None)):
    sc = _scope(Plant, Month, Type, Segment, Category, Payer, Basis=Basis, Region=Region, FY=FY, Mnc=Mnc,
                PayerGroup=PayerGroup, Item=Item, Manufacturer=Manufacturer, Generic=Generic)
    doctor = _str(Doctor)
    sc = sc._replace(statuses=_item_statuses(Status, Group, doctor))
    statuses = sc.statuses
    if _str(Status) is not None:
        which = tq.list_chip("Status", "Formulary status", statuses, item_tags.STATUSES)
    else:
        group = _choice(Group, {g: g for g in GROUPS}, "Group") or "B"
        which = tq.chip("Group", "Formulary group", group, GROUP_LABELS[group])
    # the status chip says it once: scope_chips would list the statuses again
    chips = scope_chips(sc._replace(statuses=None))
    if doctor:
        _drill_type(sc)
        return paged(request, _doctor_items_cached(sc, doctor, _version()), sum_cols=ITEM_SUMS,
                     facets=ITEM_FACETS + (STATUS_FACET,), scope=(*chips, which, tq.chip("Doctor", "Doctor", doctor)))
    page = paged(request, _items_cached(sc, _version()), sum_cols=ITEM_SUMS, facets=ITEM_FACETS + (STATUS_FACET,),
                 scope=(*chips, which))
    return {**page, "compliance": _items_compliance_cached(sc._replace(statuses=None), _version())}


NOTE_ITEMS_COMPLIANCE = "Compliance of the items listed (Formulary ÷ (Formulary + Out of formulary))."


@_cache
def _items_compliance_cached(sc: Scope, version: tuple) -> dict:
    """The compliance of the items an item list is cut to (the item search, MNC, payers ...) whatever
    status it lists: Formulary ÷ (Formulary + Out of formulary) on the Basis measure, so the
    compliance of one manufacturer or molecule is one pick away."""
    r = _rollup(_cut(_table("formulary_by_item"), sc), [], _measure(sc)).iloc[0]
    return {"formulary": _money(r["formulary"]), "out_of_formulary": _money(r["out_of_formulary"]),
            "non_formulary": _money(r["non_formulary"]), "pooled_pct": _pct(r["pooled_pct"]),
            "basis": sc.basis, "note": " ".join([NOTE_ITEMS_COMPLIANCE, *payer_pick_notes(sc)])}


@_cache
def _items_cached(sc: Scope, version: tuple) -> pd.DataFrame:
    d = _cut(_table("formulary_by_item"), sc)
    return _finish_items(_items(d, _describe(d)), sc)


@_cache
def _doctor_items_cached(sc: Scope, doctor: str, version: tuple) -> pd.DataFrame:
    d = _cut(_table("formulary_doctor_item"), sc, ptype=False)
    d = d[d["doctor_id"].astype(str) == doctor]
    # generic name, manufacturer and category are not on the doctor × item grain: take them
    # from the item table, and fall back to the code's first digit for the category.
    describe = _describe_all(version)[["material", "generic_name", "manufacturer", "category"]]
    r = _items(d, describe)
    names = _last(d.astype({"material": str}), ["material"], ["material_desc"])
    r = r.merge(names, on="material", how="left")
    r["category"] = r["category"].fillna(r["material"].str[:1].map(_CATEGORY_OF_DIGIT))
    return _finish_items(r, sc)


def _finish_items(r: pd.DataFrame, sc: Scope) -> pd.DataFrame:
    """share_pct = the row's share of the list's total on the Basis measure (cost, or units)."""
    r["formulary_status"] = r["formulary_group"].astype(str).map(item_tags.STATUS_OF_GROUP)
    r["formulary_status_label"] = r["formulary_status"].map(item_tags.STATUSES)
    m = _measure(sc)
    tot = float(r[m].sum())
    r["share_pct"] = r[m] / tot * 100 if tot else np.nan
    r = _biggest_first(_round(r, money=("cost",), pct=("share_pct",), qty=("qty",)), sc)
    return r[ITEM_COLUMNS].reset_index(drop=True)


@router.get("/formulary/scheme/items")
def formulary_scheme_items(request: Request, Plant: str = Query(None), Month: str = Query(None),
                           Type: str = Query(None), Segment: str = Query(None),
                           Category: str = Query(None), Payer: str = Query(None),
                           Kind: str = Query(None), Basis: str = Query(None), Region: str = Query(None),
                           FY: str = Query(None), Status: str = Query(None), Mnc: str = Query(None),
                           PayerGroup: str = Query(None), Item: str = Query(None), Manufacturer: str = Query(None),
                           Generic: str = Query(None)):
    # Payer is validated but not applied: the scheme views are GOV-billed lines by definition; of the
    # payer groups picked, those under GOV apply.
    sc = _scope(Plant, Month, Type, Segment, Category, Payer, Basis=Basis, Region=Region, FY=FY,
                Status=Status, Mnc=Mnc, Item=Item, Manufacturer=Manufacturer, Generic=Generic)
    lines = sc.lines._replace(payer_groups=LF.payer_groups_arg(None, PayerGroup))
    outside = LF.groups_outside(lines, (SCHEME_PAYER,))
    lines = lines._replace(payer_groups=tuple(p for p in lines.payer_groups or () if p[0] == SCHEME_PAYER) or None)
    sc = sc._replace(payers=(SCHEME_PAYER,), lines=lines)
    sc, na = _not_applying(sc, Status=WHY_STATUS_SCHEME, Mnc=WHY_MNC_SCHEME, Search=WHY_SEARCH_SCHEME)
    na = na + ((outside,) if outside else ())
    kind = _choice(Kind, {k.upper(): k for k in SCHEME_CLASSES}, "Kind") or "restricted"
    return paged(request, _scheme_items_cached(sc, kind, _version()), sum_cols=ITEM_SUMS, facets=ITEM_FACETS,
                 na=na, scope=scope_chips(sc, tq.chip("Kind", "Scheme brands", kind, SCHEME_KIND_LABELS[kind])))


@_cache
def _scheme_items_cached(sc: Scope, kind: str, version: tuple) -> pd.DataFrame:
    d = _cut(_table("formulary_by_item"), sc)
    d = d[d["formulary_class"].astype(str).isin(SCHEME_CLASSES[kind])]
    r = _biggest_first(_round(_items(d, _describe(d)), money=("cost",), qty=("qty",)), sc)
    return r[["material", "material_desc", "generic_name", "manufacturer", "category", "formulary_class",
              "cost", "qty", "lines", "hospitals"]].reset_index(drop=True)


# ── The payer drill-down ──────────────────────────────────────────────────────
LEVELS = ("group", "payer")
WHY_STATUS_PAYERS = "Each payer's row shows formulary, out-of-formulary and non-formulary spend side by side."
CASH_PAYER_NAME = "Cash"
PAYER_SUMS = ["amount", "drugs", "consumables", "formulary", "out_of_formulary", "non_formulary", "lines"]
PAYER_GROUP_COLUMNS = ["payer_bucket", "bucket_label", "payer_group", "payer_group_key", "payers", *PAYER_SUMS[:-1],
                       "pooled_pct", "share_pct", "lines"]
PAYER_COLUMNS = ["payer_bucket", "bucket_label", "payer_group", "payer_group_key", "plant", "hospital_name",
                 "payer_id", "payer_name", "match", "match_label", *PAYER_SUMS[:-1], "pooled_pct", "share_pct",
                 "lines"]
PAYER_FACETS = (tq.Facet("bucket_label", "Payer"), tq.Facet("payer_group", "Payer group"),
                tq.Facet("match_label", "How the payer was found"), tq.Facet("hospital_name", "Hospital"))
NOTE_PAYERS = ("Every sales line of the selection (cash too), by the payer its bill names: Payer id = matched "
               "to HCG's payer master by the bill's payer id at its unit (never by name). Not in payer master = "
               "credit bills whose payer id is not in HCG's payer master at that unit, or that carry no id — the "
               "list for the units to check. Compliance = Formulary ÷ (Formulary + Out of formulary) on drugs.")


@router.get("/formulary/payers")
def formulary_payers(request: Request, Plant: str = Query(None), Month: str = Query(None), Type: str = Query(None),
                     Segment: str = Query(None), Category: str = Query(None), Payer: str = Query(None),
                     Basis: str = Query(None), Region: str = Query(None), FY: str = Query(None),
                     Status: str = Query(None), Mnc: str = Query(None), PayerGroup: str = Query(None),
                     Item: str = Query(None), Manufacturer: str = Query(None), Generic: str = Query(None),
                     Level: str = Query(None), Bucket: str = Query(None)):
    """The payer drill-down of the overview's by-payer block: Level=group, one row per payer group of
    each bucket; Level=payer (default), one row per payer (its id and name, and how it was found) at
    each unit. Bucket= keeps one bucket (the drill). The table's search box searches the payers'
    names and ids."""
    sc = _scope(Plant, Month, Type, Segment, Category, Payer, Basis=Basis, Region=Region, FY=FY, Status=Status,
                Mnc=Mnc, PayerGroup=PayerGroup, Item=Item, Manufacturer=Manufacturer, Generic=Generic)
    sc, na = _not_applying(sc, Status=WHY_STATUS_PAYERS, Mnc=WHY_MNC_NOT_ITEMS, Search=LF.WHY_SEARCH_PAYERS)
    level = _choice(Level, {k.upper(): k for k in LEVELS}, "Level") or "payer"
    bucket = LF.payers_arg(Bucket)
    if bucket and len(bucket) > 1:
        _bad("Bucket: pick one payer bucket (the drill), or use Payer= for several")
    if bucket and sc.payers and bucket[0] not in sc.payers:
        _bad(f"Bucket {bucket[0]} is not among the payers picked ({', '.join(sc.payers)})")
    if bucket:
        sc = sc._replace(payers=bucket)
    page = paged(request, _payers_cached(sc, level, _version()), sum_cols=PAYER_SUMS, na=na, facets=PAYER_FACETS,
                 scope=scope_chips(sc, tq.chip("Level", "Rows", level, "Payer groups" if level == "group" else "Payers")))
    notes = [NOTE_PAYERS, *(n.why for n in na)]
    no_id = no_id_note(sc.months)
    if no_id:
        notes.append(no_id)
    if sc.basis == "qty":
        notes.append(NOTE_UNITS)
    return {**page, "level": level, "basis": sc.basis, "notes": notes}


@_cache
def _payers_cached(sc: Scope, level: str, version: tuple) -> pd.DataFrame:
    d = _cut(_table(PAYERS_TABLE), sc, drugs=False)
    measure = _measure(sc)
    cat, grp = _category(d), d["formulary_group"].astype(str)
    amount = d[measure].astype(float)
    drug = cat.isin(DRUGS)
    x = pd.DataFrame({
        "payer_bucket": d["payer_bucket"].astype(str), "payer_group": d["payer_group"].astype(str),
        "plant": d["plant"].astype(str), "payer_id": d["payer_id"], "payer_name": d["payer_name"],
        "match": d["payer_match"].astype(str), "amount": amount, "drugs": amount.where(drug, 0.0),
        "consumables": amount.where(cat == CONSUMABLES, 0.0),
        "formulary": amount.where(drug & (grp == "A"), 0.0), "out_of_formulary": amount.where(drug & (grp == "B"), 0.0),
        "non_formulary": amount.where(drug & (grp == "C"), 0.0), "lines": d["lines"].astype("int64")})
    # a payer without an id (a cash bill, a month matched by name, a credit bill with none) is its name
    x["payer_name"] = x["payer_name"].where(x["match"] != K.MATCH_CASH, CASH_PAYER_NAME)
    x["_payer"] = x["plant"] + "|" + x["payer_id"].fillna("") + "|" + x["payer_name"].fillna("")
    sums = ["amount", "drugs", "consumables", "formulary", "out_of_formulary", "non_formulary", "lines"]
    if level == "group":
        keys = ["payer_bucket", "payer_group"]
        r = x.groupby(keys, as_index=False).agg(**{c: (c, "sum") for c in sums}, payers=("_payer", "nunique"))
    else:
        keys = ["payer_bucket", "payer_group", "plant", "payer_id", "payer_name", "match"]
        r = x.groupby(keys, as_index=False, dropna=False)[sums].sum()
        hosp = _hospitals()
        r["hospital_name"] = r["plant"].map(lambda p: hosp.get(p, {}).get("his_name") or _his_name(p))
        r["match_label"] = r["match"].map(K.MATCH_LABELS)
    r["bucket_label"] = r["payer_bucket"].map(PAYER_LABELS).fillna(r["payer_bucket"])
    r["payer_group_key"] = [K.payer_group_key(b, g) for b, g in zip(r["payer_bucket"], r["payer_group"])]
    r["pooled_pct"] = _ratio(r["formulary"], r["out_of_formulary"])
    whole = float(r["amount"].sum())
    r["share_pct"] = r["amount"] / whole * 100 if whole else np.nan
    r = _round(r, money=("amount", "drugs", "consumables", "formulary", "out_of_formulary", "non_formulary"),
               pct=("pooled_pct", "share_pct"))
    r = r.sort_values(["amount", "payer_bucket", "payer_group"], ascending=[False, True, True], kind="mergesort")
    return r[PAYER_GROUP_COLUMNS if level == "group" else PAYER_COLUMNS].reset_index(drop=True)


@router.get("/formulary/validation", dependencies=[Depends(require_admin)])
def formulary_validation():
    """The build's own report: sources read, totals reconciled, agreement with HCG's
    columns, unmatched payers. Admin only — it names payers and per-hospital gaps."""
    v = _validation()
    if v is None:
        raise HTTPException(status_code=503, detail=NOT_BUILT)
    return v
