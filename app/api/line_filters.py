"""The filters every dashboard module shares beside its own: the payer group (the payer
drill-down's second layer) and the item search (Item, Manufacturer, Generic).

Payer group. HCG's payer master puts each payer in a group ('Payer Group Mapping': CGHS, ECHS,
Insurance(Tpa), Corporate PSU, ...) under its bucket (CASH(TPA) or GOV); the build adds Cash, Not
in payer master and, for a month matched by name, Group not available (no payer id). A group is
picked as '<BUCKET>:<slug>' (classify.payer_group_key): a group under two buckets (Corporate PSU)
is two choices. Payer= picks buckets; PayerGroup= narrows per bucket: a bucket with no group
picked stays whole, a bucket with groups picked keeps only those, and with no Payer the buckets are
those of the groups picked. A group of a bucket Payer leaves out is a 400; every group of a bucket
Payer picks is the whole bucket.

Item search. Item= (material codes, a comma list), Manufacturer= and Generic= (names, a '|' list:
names hold commas), at most SEARCH_MAX_PICKS each: the materials they pick (item_search.
materials_for) narrow every item-level view; fields AND together, values within a field OR.

The module reads the one column pair it needs (formulary_summary's payer bucket and group) itself
and imports no API module but item_search, so every module can import it.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

import pandas as pd
import pyarrow.parquet as pq
from fastapi import HTTPException

from app.api import item_search
from app.core.config import settings
from app.etl.formulary import classify as K
from app.etl.formulary import config as FC

LIST_SEP = ","
NAME_LIST_SEP = item_search.NAME_LIST_SEP
SEARCH_MAX_PICKS = 50
ALL = "ALL"
# The words every page prints for a payer (the dashboards' charts and chips say "Insurance (TPA)").
PAYER_LABELS = {K.CASH: "Cash", K.CASH_TPA: "Insurance (TPA)", K.GOV: "GOV",
                K.NOT_IN_PAYER_MASTER: "Not in payer master"}
# Payer= also takes the new bucket written with dashes (a URL-friendly spelling).
PAYER_IN = {**{b: b for b in K.ALL_PAYER_BUCKETS}, "NOT-IN-PAYER-MASTER": K.NOT_IN_PAYER_MASTER}
WHY_SEARCH_NOT_ITEMS = ("These figures are kept per unit and month, not per item, so an item, manufacturer or "
                        "molecule pick cannot narrow them. Items shows the compliance of the items picked.")
WHY_SEARCH_RULES = ("Brand rules are HCG's class rules; item, manufacturer and molecule picks apply on Consumption, "
                    "MNC products and Items.")
WHY_SEARCH_PAYERS = "The payer list is kept per payer, not per item, so an item, manufacturer or molecule pick cannot narrow it."
# HCG (09-12): spend analysis splits by payer (Cash, TPA, GOV), never by formulary status.
WHY_STATUS_SPEND = ("HCG's spend analysis splits by payer (Cash, TPA, GOV), not by formulary status, so the status "
                    "filter does not apply here.")
WHY_PAYER_GROUP_PURCHASES = "Purchases are not linked to a patient, so the Payer group filter does not apply here."
WHY_PAYER_GROUP_RULES = "Each brand rule names its own payers; the Payer group filter does not apply here."
WHY_PAYER_GROUP_OUTSIDE = "This view counts {buckets} lines only; the payer groups picked under other payers do not apply here."
NOTE_NO_ID_MONTHS = ("{months}: HCG's sales file has no payer id, so payers were matched by name (HCG's earlier "
                     "method) and carry no payer group.")
SEARCH_PARAMS = ("Item", "Manufacturer", "Generic")


class NotApplied(NamedTuple):
    """A filter an endpoint was given and validated but does not apply, and why."""
    filter: str     # the query parameter
    why: str        # plain words, also added to the notes


class LineFilters(NamedTuple):
    payer_groups: Optional[tuple] = None    # ((bucket, group label), ...): narrowing per bucket
    items: Optional[tuple] = None           # material codes
    manufacturers: Optional[tuple] = None   # names as the catalog writes them
    generics: Optional[tuple] = None

    @property
    def searching(self) -> bool:
        return bool(self.items or self.manufacturers or self.generics)


NO_FILTERS = LineFilters()


def _bad(msg: str):
    raise HTTPException(status_code=400, detail=msg)


def _text(v) -> Optional[str]:
    # Handlers are also called as Python functions (app/ai), where an untouched Query(None) is a
    # fastapi Query object, not None.
    if not isinstance(v, str):
        return None
    v = v.strip()
    return v or None


# ── Payer groups ──────────────────────────────────────────────────────────────
def _summary_path() -> Path:
    return Path(settings.FORMULARY_DATA_DIR) / f"{FC.SUMMARY}.parquet"


@lru_cache(maxsize=2)
def _pairs_at(path: str, stamp: tuple) -> tuple:
    """((bucket, group), ...) the summary holds, in ALL_PAYER_BUCKETS order then by group; () for
    a table built before payer groups."""
    if "payer_group" not in pq.read_schema(path).names:
        return ()
    d = pd.read_parquet(path, columns=["payer_bucket", "payer_group"]).drop_duplicates()
    return tuple(sorted(((str(b), str(g)) for b, g in zip(d["payer_bucket"], d["payer_group"])),
                        key=lambda p: (_bucket_order(p[0]), p[1])))


def _bucket_order(bucket: str) -> int:
    return K.ALL_PAYER_BUCKETS.index(bucket) if bucket in K.ALL_PAYER_BUCKETS else len(K.ALL_PAYER_BUCKETS)


def group_pairs() -> tuple:
    """Every (bucket, group) a line can be picked by (formulary_summary holds every line)."""
    p = _summary_path()
    try:
        st = p.stat()
    except FileNotFoundError:
        return ()
    return _pairs_at(str(p), (st.st_mtime_ns, st.st_size))


def clear_caches() -> None:
    """Drop the group pairs and the search catalog (POST /admin/refresh-data, via formulary)."""
    _pairs_at.cache_clear()
    item_search.clear_caches()


def payers_arg(value) -> Optional[tuple]:
    """Payer= as buckets in ALL_PAYER_BUCKETS order; None for ALL, empty or every bucket."""
    s = _text(value)
    if s is None:
        return None
    picked = set()
    for part in (x.strip() for x in s.split(LIST_SEP)):
        if not part:
            continue
        if part.upper() == ALL:
            return None
        b = PAYER_IN.get(part.upper())
        if b is None:
            _bad(f"Invalid Payer '{part}'. Use one of: ALL, {', '.join(K.ALL_PAYER_BUCKETS)}")
        picked.add(b)
    if not picked or picked >= set(K.ALL_PAYER_BUCKETS):
        return None
    return tuple(b for b in K.ALL_PAYER_BUCKETS if b in picked)


def payer_groups_arg(payers: Optional[tuple], value) -> Optional[tuple]:
    """PayerGroup= as ((bucket, group), ...) in canonical order. An unknown key is a 400 naming the
    valid keys of its bucket; a group under a bucket Payer= leaves out is a 400; under a bucket Payer=
    picks, the groups that cover every group of the bucket collapse to it (dropped: the same scope,
    one cache key). Without Payer= they stay: the groups picked are what names the buckets. None when
    nothing narrows."""
    s = _text(value)
    if s is None or s.upper() == ALL:
        return None
    pairs = group_pairs()
    by_key = {K.payer_group_key(b, g): (b, g) for b, g in pairs}
    picked = set()
    for part in (x.strip() for x in s.split(LIST_SEP)):
        if not part or part.upper() == ALL:
            continue
        bucket, _, slug = part.partition(":")
        key = f"{PAYER_IN.get(bucket.strip().upper(), bucket.strip().upper())}:{slug.strip().lower()}"
        pair = by_key.get(key)
        if pair is None:
            valid = [k for k in by_key if k.split(":")[0] == key.split(":")[0]] or list(by_key)
            _bad(f"Invalid PayerGroup '{part}'. Use <payer>:<group>, one of: {', '.join(valid)}")
        if payers and pair[0] not in payers:
            _bad(f"Payer group {part} is under {pair[0]}, which is not picked")
        picked.add(pair)
    of_bucket = {}
    for b, g in pairs:
        of_bucket.setdefault(b, set()).add(g)
    narrowing = [p for p in picked
                 if not payers or {g for b, g in picked if b == p[0]} != of_bucket[p[0]]]
    if not narrowing:
        return None
    return tuple(sorted(narrowing, key=lambda p: (_bucket_order(p[0]), p[1])))


def group_keys(groups: Optional[tuple]) -> list:
    return [K.payer_group_key(b, g) for b, g in groups or ()]


def payer_mask(df: pd.DataFrame, payers: Optional[tuple], lf: LineFilters, *,
               buckets: Optional[tuple] = None) -> pd.Series:
    """Rows of `df` in the Payer and PayerGroup picks: the buckets picked (else those of the groups
    picked, else every bucket), each bucket with groups picked narrowed to them. `buckets`: the
    view's own fixed buckets (scheme GOV, cash CASH and CASH(TPA)), intersected first: the groups
    picked under other buckets do not apply (groups_outside names them)."""
    if buckets:
        lf = lf._replace(payer_groups=tuple(p for p in lf.payer_groups or () if p[0] in buckets) or None)
    bucket = df["payer_bucket"].astype(str)
    keep = payers or (tuple(dict.fromkeys(b for b, _ in lf.payer_groups)) if lf.payer_groups else None)
    if buckets:
        keep = tuple(b for b in (keep or buckets) if b in buckets)
    m = bucket.isin(keep) if keep is not None else pd.Series(True, index=df.index)
    for b in dict.fromkeys(b for b, _ in lf.payer_groups or ()):
        if keep is None or b in keep:
            groups = [g for bb, g in lf.payer_groups if bb == b]
            m &= (bucket != b) | df["payer_group"].astype(str).isin(groups)
    return m


def groups_outside(lf: LineFilters, buckets: tuple) -> Optional[NotApplied]:
    """The PayerGroup picks a view of fixed `buckets` cannot apply, as one NotApplied (None when
    every pick is under those buckets)."""
    if not any(b not in buckets for b, _ in lf.payer_groups or ()):
        return None
    words = " and ".join(PAYER_LABELS.get(b, b) for b in buckets)
    return NotApplied("PayerGroup", WHY_PAYER_GROUP_OUTSIDE.format(buckets=words))


def payer_options(df: pd.DataFrame) -> list:
    """[{key, label}] of the payer buckets `df` holds, in ALL_PAYER_BUCKETS order."""
    held = set(df["payer_bucket"].astype(str).unique())
    return [{"key": b, "label": PAYER_LABELS[b]} for b in K.ALL_PAYER_BUCKETS if b in held]


def payer_group_options(df: pd.DataFrame) -> list:
    """[{bucket, bucket_label, key, label}] of the payer groups `df` holds, under each bucket in
    order; a bucket with one group only (Cash, Not in payer master) offers none. [] for a table
    built before payer groups."""
    if "payer_group" not in df.columns:
        return []
    d = df[["payer_bucket", "payer_group"]].astype(str).drop_duplicates()
    out = []
    for b in K.ALL_PAYER_BUCKETS:
        groups = sorted(d.loc[d["payer_bucket"] == b, "payer_group"])
        if len(groups) > 1:
            out += [{"bucket": b, "bucket_label": PAYER_LABELS[b], "key": K.payer_group_key(b, g), "label": g}
                    for g in groups]
    return out


def group_labels(groups: Optional[tuple]) -> dict:
    """{key: 'bucket label · group'} for scope chips."""
    return {K.payer_group_key(b, g): f"{PAYER_LABELS.get(b, b)} · {g}" for b, g in groups or ()}


# ── Item search ───────────────────────────────────────────────────────────────
def _picks(value, sep: str, name: str) -> list:
    s = _text(value)
    if s is None or s.upper() == ALL:
        return []
    parts = list(dict.fromkeys(x.strip() for x in s.split(sep) if x.strip()))
    if len(parts) > SEARCH_MAX_PICKS:
        _bad(f"{name}: at most {SEARCH_MAX_PICKS} values ({len(parts)} given)")
    return parts


def search_arg(Item, Manufacturer, Generic) -> LineFilters:
    """Item= (codes, comma list), Manufacturer= and Generic= ('|' lists) against the catalog: each
    value as the tables write it, sorted; an unknown one is a 400 naming it."""
    codes = [K.norm_code(c) or c for c in _picks(Item, LIST_SEP, "Item")]
    if codes:
        known = item_search.item_labels(codes)
        unknown = [c for c in codes if c not in known]
        if unknown:
            _bad(f"Unknown Item {', '.join(unknown)}: no sales or purchase of that material code")
    names = {}
    for field, value, param in (("manufacturer", Manufacturer, "Manufacturer"), ("generic", Generic, "Generic")):
        picked = []
        for v in _picks(value, NAME_LIST_SEP, param):
            n = item_search.name_of(field, v)
            if n is None:
                _bad(f"Unknown {param} '{v}': no sales or purchase of that {field} name "
                     f"(names are a '{NAME_LIST_SEP}'-separated list)")
            picked.append(n)
        names[field] = tuple(sorted(set(picked))) or None
    return LineFilters(items=tuple(sorted(set(codes))) or None, manufacturers=names["manufacturer"],
                       generics=names["generic"])


def line_filters(payers: Optional[tuple], PayerGroup=None, Item=None, Manufacturer=None, Generic=None) -> LineFilters:
    """The payer group and item search of one request."""
    return search_arg(Item, Manufacturer, Generic)._replace(payer_groups=payer_groups_arg(payers, PayerGroup))


# The columns of an item-level table that write the row's own manufacturer and generic name.
ROW_NAME_COLUMNS = (("manufacturer", "manufacturers"), ("generic_name", "generics"))


def search_mask(df: pd.DataFrame, lf: LineFilters) -> pd.Series:
    """Rows of an item-level `df` whose material the search picks. Where `df` writes each row's own
    manufacturer or generic name, the row must also be written under a name picked: a material
    renamed between months is picked only in the months it carries that name."""
    m = df["material"].astype(str).isin(item_search.materials_for(lf.items, lf.manufacturers, lf.generics))
    for column, field in ROW_NAME_COLUMNS:
        picked = getattr(lf, field)
        if picked and column in df.columns:
            m &= item_search.row_name_mask(df[column], picked)
    return m


def not_applying(lf: LineFilters, *, payer_group: Optional[str] = None, search: Optional[str] = None) -> tuple:
    """(`lf` with the named filters cleared, a NotApplied for each one that was given): `payer_group`
    and `search` are the reasons (None: the filter applies)."""
    out = []
    if payer_group and lf.payer_groups:
        out.append(NotApplied("PayerGroup", payer_group))
        lf = lf._replace(payer_groups=None)
    if search and lf.searching:
        out += [NotApplied(p, search) for p, v in zip(SEARCH_PARAMS, (lf.items, lf.manufacturers, lf.generics))
                if v]
        lf = lf._replace(items=None, manufacturers=None, generics=None)
    return lf, tuple(out)


def echo(lf: LineFilters) -> dict:
    """The line filters as a scope echo carries them ([] = no filter)."""
    return {"payer_groups": group_keys(lf.payer_groups), "items": list(lf.items or ()),
            "manufacturers": list(lf.manufacturers or ()), "generics": list(lf.generics or ())}


def chips(lf: LineFilters, tq) -> list:
    """The line filters as table scope chips (`tq`: app.core.table_query)."""
    out = []
    if lf.payer_groups:
        out.append(tq.list_chip("PayerGroup", "Payer group", group_keys(lf.payer_groups), group_labels(lf.payer_groups)))
    if lf.items:
        out.append(tq.list_chip("Item", "Item", lf.items, item_search.item_labels(lf.items)))
    if lf.manufacturers:
        out.append(tq.list_chip("Manufacturer", "Manufacturer", lf.manufacturers, {}))
    if lf.generics:
        out.append(tq.list_chip("Generic", "Generic", lf.generics, {}))
    return out


def payer_methods(month_reports: dict, months) -> dict:
    """{period: 'id' | 'name'}: how each month's payers were matched, from its validation report
    (a report written before the id method says neither and is left out)."""
    out = {}
    for m in months:
        method = ((month_reports.get(m) or {}).get("payers") or {}).get("method")
        if method:
            out[m] = method
    return out


def no_id_note(month_reports: dict, months, label) -> Optional[str]:
    """NOTE_NO_ID_MONTHS for the months of `months` matched by name; None when there is none.
    `label` words a period ('Jun-26')."""
    named = [m for m, method in payer_methods(month_reports, months).items() if method == "name"]
    return NOTE_NO_ID_MONTHS.format(months=", ".join(label(m) for m in named)) if named else None
