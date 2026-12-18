"""Formulary Compliance: consumption and MNC products, shown apart from compliance.

Served from sales_items (the formulary build's every-category table: one row per month x unit x
patient type x payer x item, the same rupees as formulary_summary), so consumables are in:

    GET /formulary/consumption  -> IP and OP sales at cost (or in units) by HCG's formulary
                                   status, consumables as a segment of their own; headline, by
                                   segment, unit, region and payer. No compliance % here.
    GET /formulary/mnc          -> HCG's MNC and immunotherapy measures (from HCG's list of
                                   31-10-2026) per unit and region, and the four groups they
                                   are made of
    GET /formulary/mnc/items    -> {data,total,sums} the items behind a measure (Mnc= its groups)

Every filter of the dashboard applies (Plant and Payer lists, the payer group, Region, FY/Month, Type,
Segment onco / non-onco / consumables, Status, Mnc and the item search: Item, Manufacturer, Generic).
A status is a drug's: once one is picked, consumables are left out. The unit and region tables show every unit of the regions picked
whatever the Unit filter, marking the units picked.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query, Request

from app.api import formulary as F
from app.api import item_tags
from app.api import line_filters as LF
from app.api import revenue as R
from app.core import regions
from app.core import table_query as tq

router = APIRouter()

CONSUMABLES_COLUMN = "consumables"
# A drug status's column in the consumption blocks ('out-of-formulary' -> 'out_of_formulary').
STATUS_COLUMN = {k: k.replace("-", "_") for k in item_tags.STATUSES}
COLUMN_LABELS = {**{STATUS_COLUMN[k]: v for k, v in item_tags.STATUSES.items()}, CONSUMABLES_COLUMN: "Consumables"}
SIDES = ("ip", "op")

# What the amounts are, per Basis.
MEASURE_WORDS = {"value": "at cost", "qty": "in units sold (tablets, vials, bottles and so on added together)"}
NOTE_CONSUMPTION_TAB_ON = (
    "Consumption = IP and OP pharmacy sales {measure} (HIS), by HCG's formulary status from each month's Item "
    "Master. Consumables are a segment of their own, with no formulary split. There is no compliance % here: "
    "compliance is Formulary ÷ (Formulary + Out of formulary) on the Overview.")
NOTE_CONSUMPTION_TAB = NOTE_CONSUMPTION_TAB_ON.format(measure=MEASURE_WORDS["value"])
NOTE_MNC_SOURCE = ("HCG's list of MNC and immunotherapy products (received 31-10-2026) is applied to every month; "
                   "sales lines are matched to it by material code.")
NOTE_MNC_MEASURES = ("Overall MNC products is HCG's whole list: MNC immunotherapy, Indian immunotherapy and MNC "
                     "(non-immunotherapy).")
NOTE_MNC_CONSUMABLES = ("Consumables on the list are counted: HCG's overall is the whole list. The Material filter "
                        "leaves them out.")
NOTE_MNC_COST = "At cost, as HCG asks everywhere (margin = MRP − cost)."


def _scope(Plant, Region, FY, Month, Type, Segment, Payer, Status, Mnc, Basis, PayerGroup=None, Item=None,
           Manufacturer=None, Generic=None) -> F.Scope:
    """The dashboard's filters over sales_items. Segment may hold consumables (segments)."""
    periods = R.sales_periods()             # 503 first: nothing below means anything without data
    payers = F._payers_arg(Payer)
    return F.Scope(plants=F._plants_arg(Plant),
                   months=F._months_arg(Month, periods, "sales", fys=F._fys_arg(FY, periods, "sales")),
                   ptype=F._type_arg(Type), segment=None, payers=payers, method="pooled",
                   basis=F._basis_arg(Basis), regions=F._regions_arg(Region),
                   segments=F._sales_segments_arg(Segment), statuses=F._statuses_arg(Status),
                   mnc=F._mnc_arg(Mnc), lines=LF.line_filters(payers, PayerGroup, Item, Manufacturer, Generic))


def _echo(sc: F.Scope, names: dict) -> dict:
    return {**F.unit_echo(sc.plants, names), "months": list(sc.months), "type": sc.ptype or "ALL",
            **F.filter_echo(sc), "segment": F.LIST_SEP.join(sc.segments) if sc.segments else "ALL",
            "segments": list(sc.segments or ()), "basis": sc.basis, "not_applied": []}


def _units(si: pd.DataFrame, sc: F.Scope) -> list:
    """Every unit with sales in the selected months and regions: the rows of the unit tables,
    whatever the Unit filter."""
    d = si[si["period"].astype(str).isin(sc.months)]
    plants = d["plant"].astype(str).unique()
    if sc.regions:
        plants = [p for p in plants if regions.region_of(p) in sc.regions]
    return sorted(plants)


def _unit_row(p: str, sc: F.Scope, names: dict, hosp: dict) -> dict:
    his = hosp.get(p, {}).get("his_name") or F._his_name(p)
    return {"plant": p, "name": names.get(p, his or p), "his_name": his, "region": regions.region_of(p),
            "selected": p in (sc.plants or ())}


def _region_order(units: list) -> list:
    """(region, its units) for the regions holding `units`, in display order."""
    return [(o["key"], o["units"]) for o in regions.region_options(units)]


def _with_shares(rows: list, key: str = "total") -> list:
    whole = sum(r[key] for r in rows)
    for r in rows:
        r["share_pct"] = F._share(r[key], whole)
    return rows


# ── Consumption ───────────────────────────────────────────────────────────────
def _columns(si: pd.DataFrame, sc: F.Scope) -> list:
    """The parts shown: when a drug segment is in the selection, the statuses picked (all) that
    drug rows hold, in STATUSES order; then consumables when they are in the selection and no
    status is picked."""
    picked = sc.segments or tuple(F.SALES_SEGMENTS)
    held = [o["key"] for o in item_tags.status_options(si)] if set(picked) & set(F.SEGMENTS) else []
    cols = [STATUS_COLUMN[k] for k in held if not sc.statuses or k in sc.statuses]
    if not sc.statuses and "consumables" in picked:
        cols.append(CONSUMABLES_COLUMN)
    return cols


def _bucket(d: pd.DataFrame) -> pd.Series:
    """The column each row counts in: its status's, or consumables."""
    return item_tags.status_of(d).map(STATUS_COLUMN).fillna(CONSUMABLES_COLUMN)


def _sums(d: pd.DataFrame, keys: list, measure: str) -> dict:
    """{(key values..., 'all'/'ip'/'op'): {column: amount, 'lines': n}} over `d`."""
    out: dict = {}
    if d.empty:
        return out
    g = (d.assign(_col=_bucket(d).to_numpy(), _side=d["patient_type"].astype(str).str.lower().to_numpy())
         .groupby(keys + ["_side", "_col"], sort=False)[[measure, "lines"]].sum().reset_index())
    for row in g.itertuples(index=False, name=None):
        at, side, col, amount, lines = row[:len(keys)], row[-4], row[-3], row[-2], row[-1]
        for part in ("all", side):
            acc = out.setdefault(at + (part,), {"lines": 0})
            acc[col] = acc.get(col, 0.0) + float(amount)
            acc["lines"] += int(lines)
    return out


def _block(sums: dict, at: tuple, part: str, cols: list) -> dict:
    """The parts shown (`cols`), drugs (the statuses shown), total and lines."""
    acc = sums.get(at + (part,), {"lines": 0})
    b = {c: F._money(acc.get(c, 0.0)) for c in cols}
    drugs = sum(acc.get(c, 0.0) for c in cols if c != CONSUMABLES_COLUMN)
    b["drugs"] = F._money(drugs)
    b["total"] = F._money(drugs + acc.get(CONSUMABLES_COLUMN, 0.0))
    b["lines"] = int(acc["lines"])
    return b


def _split(sums: dict, at: tuple, cols: list) -> dict:
    return {**_block(sums, at, "all", cols), **{s: _block(sums, at, s, cols) for s in SIDES}}


@router.get("/formulary/consumption")
def formulary_consumption(Plant: str = Query(None), Region: str = Query(None), FY: str = Query(None),
                          Month: str = Query(None), Type: str = Query(None), Segment: str = Query(None),
                          Payer: str = Query(None), Status: str = Query(None), Mnc: str = Query(None),
                          Basis: str = Query(None), PayerGroup: str = Query(None), Item: str = Query(None),
                          Manufacturer: str = Query(None), Generic: str = Query(None)):
    sc = _scope(Plant, Region, FY, Month, Type, Segment, Payer, Status, Mnc, Basis, PayerGroup, Item, Manufacturer,
                Generic)
    return _consumption_cached(sc, R.version())


@F._cache
def _consumption_cached(sc: F.Scope, ver: tuple) -> dict:
    si = R.sales_items()
    names, hosp = F._sap_names(), F._hospitals()
    measure = F._measure(sc)
    cols = _columns(si, sc)
    every_unit = F._cut(si, sc, plant=False, drugs=False)
    cut = every_unit[every_unit["plant"].astype(str).isin(sc.plants)] if sc.plants else every_unit

    head = _sums(cut, [], measure)
    seg = _sums(cut.assign(_seg=cut["category"].astype(str)), ["_seg"], measure)
    held = set(si["category"].astype(str))
    by_segment = [{"key": k, "label": F.SALES_SEGMENT_LABELS[k], **_split(seg, (c,), cols)}
                  for k, c in F.SALES_SEGMENTS.items()
                  if (not sc.segments or k in sc.segments) and c in held
                  and not (sc.statuses and c == F.CONSUMABLES)]

    units = _units(si, sc)
    us = _sums(every_unit.assign(plant=every_unit["plant"].astype(str)), ["plant"], measure)
    by_unit = _with_shares([{**_unit_row(p, sc, names, hosp), **_split(us, (p,), cols)} for p in units])
    by_unit.sort(key=lambda u: (-u["total"], u["his_name"] or u["plant"]))
    rs = _sums(every_unit.assign(_region=regions.regions_of(every_unit["plant"]).to_numpy()), ["_region"], measure)
    by_region = _with_shares([{"region": r, "units": us_, **_split(rs, (r,), cols)}
                              for r, us_ in _region_order(units)])
    ps = _sums(cut.assign(_payer=cut["payer_bucket"].astype(str)), ["_payer"], measure)
    by_payer = _with_shares([{"payer": o["key"], "label": o["label"], **_split(ps, (o["key"],), cols)}
                             for o in LF.payer_options(cut)])

    notes = [NOTE_CONSUMPTION_TAB_ON.format(measure=MEASURE_WORDS[sc.basis])]
    if sc.statuses:
        notes.append(item_tags.NOTE_STATUS_DRUGS_ONLY)
    if len(sc.months) > 1:
        notes.append(F.NOTE_MONTHS)
    if sc.plants:
        notes.append(F.NOTE_RANKING)
    if sc.mnc:
        notes.append(NOTE_MNC_SOURCE)
    no_id = F.no_id_note(sc.months)
    if no_id:
        notes.append(no_id)
    return {"scope": _echo(sc, names),
            "columns": [{"key": c, "label": COLUMN_LABELS[c]} for c in cols],
            "headline": _split(head, (), cols),
            "by_segment": by_segment, "by_unit": by_unit, "by_region": by_region, "by_payer": by_payer,
            "notes": notes, "data_as_of": F._built_at()}


# ── MNC products ──────────────────────────────────────────────────────────────
def _mnc_sums(d: pd.DataFrame, keys: list, measure: str) -> dict:
    """{(key values..., group): {'amount', 'ip', 'op', 'lines', 'items'}} over `d`."""
    if d.empty:
        return {}
    x = d.assign(_group=item_tags.mnc_of(d["material"]).to_numpy(), _amount=d[measure].astype(float),
                 _ip=d[measure].astype(float).where(d["patient_type"].astype(str) == "IP", 0.0),
                 _op=d[measure].astype(float).where(d["patient_type"].astype(str) == "OP", 0.0),
                 material=d["material"].astype(str))
    g = x.groupby(keys + ["_group"], sort=False).agg(amount=("_amount", "sum"), ip=("_ip", "sum"),
                                                    op=("_op", "sum"), lines=("lines", "sum"),
                                                    items=("material", "nunique"))
    return {k if isinstance(k, tuple) else (k,): r for k, r in zip(g.index, g.to_dict("records"))}


def _group_figures(sums: dict, at: tuple, group: str) -> dict:
    r = sums.get(at + (group,), {})
    return {"amount": F._money(r.get("amount", 0.0)), "ip": F._money(r.get("ip", 0.0)),
            "op": F._money(r.get("op", 0.0)), "lines": int(r.get("lines", 0)), "items": int(r.get("items", 0))}


def _measures_of(sums: dict, at: tuple) -> dict:
    """{measure key: amount} at `at`, each the sum of its groups."""
    return {k: F._money(sum(float(sums.get(at + (g,), {}).get("amount", 0.0)) for g in groups))
            for k, _, groups in item_tags.MNC_MEASURES}


def _total_of(sums: dict, at: tuple) -> float:
    return F._money(sum(float(sums.get(at + (g,), {}).get("amount", 0.0)) for g in item_tags.MNC_FILTER))


@router.get("/formulary/mnc")
def formulary_mnc(Plant: str = Query(None), Region: str = Query(None), FY: str = Query(None),
                  Month: str = Query(None), Type: str = Query(None), Segment: str = Query(None),
                  Payer: str = Query(None), Status: str = Query(None), Mnc: str = Query(None),
                  Basis: str = Query(None), PayerGroup: str = Query(None), Item: str = Query(None),
                  Manufacturer: str = Query(None), Generic: str = Query(None)):
    item_tags.require_built()
    sc = _scope(Plant, Region, FY, Month, Type, Segment, Payer, Status, Mnc, Basis, PayerGroup, Item, Manufacturer,
                Generic)
    return _mnc_cached(sc, R.version())


@F._cache
def _mnc_cached(sc: F.Scope, ver: tuple) -> dict:
    si = R.sales_items()
    names, hosp = F._sap_names(), F._hospitals()
    measure = F._measure(sc)
    every_unit = F._cut(si, sc, plant=False, drugs=False)
    cut = every_unit[every_unit["plant"].astype(str).isin(sc.plants)] if sc.plants else every_unit

    head = _mnc_sums(cut, [], measure)
    groups = [{"key": k, "label": label, **_group_figures(head, (), k)} for k, label in item_tags.MNC_FILTER.items()]
    total = {f: F._money(sum(g[f] for g in groups)) for f in ("amount", "ip", "op")}
    total["lines"] = sum(g["lines"] for g in groups)
    by_group = {g["key"]: g for g in groups}
    measures = []
    for k, label, parts in item_tags.MNC_MEASURES:
        m = {f: sum(by_group[g][f] for g in parts) for f in ("amount", "ip", "op", "lines", "items")}
        measures.append({"key": k, "label": label, "groups": list(parts),
                         **{f: F._money(m[f]) for f in ("amount", "ip", "op")},
                         "lines": int(m["lines"]), "items": int(m["items"]), "share_pct": F._share(m["amount"], total["amount"])})

    units = _units(si, sc)
    us = _mnc_sums(every_unit.assign(plant=every_unit["plant"].astype(str)), ["plant"], measure)
    by_unit = [{**_unit_row(p, sc, names, hosp), "measures": _measures_of(us, (p,)), "total": _total_of(us, (p,))}
               for p in units]
    by_unit.sort(key=lambda u: (-u["measures"]["immuno-all"], -u["total"], u["his_name"] or u["plant"]))
    rs = _mnc_sums(every_unit.assign(_region=regions.regions_of(every_unit["plant"]).to_numpy()), ["_region"], measure)
    by_region = [{"region": r, "units": us_, "measures": _measures_of(rs, (r,)), "total": _total_of(rs, (r,))}
                 for r, us_ in _region_order(units)]

    notes = [NOTE_MNC_SOURCE, NOTE_MNC_MEASURES, NOTE_MNC_CONSUMABLES]
    notes.append(NOTE_MNC_COST if sc.basis == "value" else F.NOTE_UNITS)
    if sc.statuses:
        notes.append(item_tags.NOTE_STATUS_DRUGS_ONLY)
    if len(sc.months) > 1:
        notes.append(F.NOTE_MONTHS)
    if sc.plants:
        notes.append(F.NOTE_RANKING)
    notes += F.payer_pick_notes(sc)
    return {"scope": _echo(sc, names), "measures": measures, "groups": groups, "total": total,
            "by_unit": by_unit, "by_region": by_region, "list": item_tags.mnc_list_meta(),
            "notes": notes, "data_as_of": F._built_at()}


MNC_ITEM_COLUMNS = ["material", "material_desc", "generic_name", "manufacturer", "category", "mnc_group",
                    "mnc_label", "formulary_status", "formulary_status_label", "cost", "qty", "lines",
                    "hospitals", "share_pct"]
MNC_ITEM_FACETS = (tq.Facet("mnc_label", "MNC group"), tq.Facet("category", "Category"),
                   F.STATUS_FACET, tq.Facet("manufacturer", "Manufacturer"))


@router.get("/formulary/mnc/items")
def formulary_mnc_items(request: Request, Plant: str = Query(None), Region: str = Query(None),
                        FY: str = Query(None), Month: str = Query(None), Type: str = Query(None),
                        Segment: str = Query(None), Payer: str = Query(None), Status: str = Query(None),
                        Mnc: str = Query(None), Basis: str = Query(None), PayerGroup: str = Query(None),
                        Item: str = Query(None), Manufacturer: str = Query(None), Generic: str = Query(None)):
    item_tags.require_built()
    sc = _scope(Plant, Region, FY, Month, Type, Segment, Payer, Status, Mnc, Basis, PayerGroup, Item, Manufacturer,
                Generic)
    return F.paged(request, _mnc_items_cached(sc, R.version()), sum_cols=F.ITEM_SUMS, facets=MNC_ITEM_FACETS,
                   scope=F.scope_chips(sc))


@F._cache
def _mnc_items_cached(sc: F.Scope, ver: tuple) -> pd.DataFrame:
    """One row per (material, MNC group, formulary status) over the scope; names from the
    latest month in the selection."""
    d = F._cut(R.sales_items(), sc, drugs=False)
    d = d.assign(material=d["material"].astype(str), plant=d["plant"].astype(str),
                 mnc_group=item_tags.mnc_of(d["material"]).to_numpy(),
                 formulary_status=item_tags.status_of(d).fillna("").to_numpy())
    r = d.groupby(["material", "mnc_group", "formulary_status"], as_index=False).agg(
        cost=("cost", "sum"), qty=("qty", "sum"), lines=("lines", "sum"), hospitals=("plant", "nunique"))
    describe = (d.sort_values("period").drop_duplicates("material", keep="last")
                [["material", "material_desc", "generic_name", "manufacturer", "category"]])
    r = r.merge(describe, on="material", how="left")
    r["formulary_status"] = r["formulary_status"].replace("", None)
    r["mnc_label"] = r["mnc_group"].map(item_tags.MNC_FILTER)
    r["formulary_status_label"] = r["formulary_status"].map(item_tags.STATUSES).fillna(item_tags.NO_STATUS_LABEL)
    m = F._measure(sc)
    tot = float(r[m].sum())
    r["share_pct"] = r[m] / tot * 100 if tot else np.nan
    r = F._biggest_first(F._round(r, money=("cost",), pct=("share_pct",), qty=("qty",)), sc)
    return r[MNC_ITEM_COLUMNS].reset_index(drop=True)
