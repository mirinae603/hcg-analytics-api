"""Spend Analysis — duplicate molecules (HCG's new list #2): the same molecule, strength and form
sold under several brands, what each costs per unit, and an indicative standardisation saving.

Served from sales_items joined to formulary_products (the build's like-for-like product of each
drug sold: app/etl/formulary/products.py, the same key the Prices view compares purchases on),
drugs only — consumables have no strength or form.

    GET /spend/duplicates/meta      -> the revenue page's filter options, the two drug segments,
                                       the cheapest-brand floor and the minimum brands of a group
    GET /spend/duplicates/overview  -> headline, the top groups by indicative saving (units sold on
                                       Basis=qty), the onco / non-onco split, notes
    GET /spend/duplicates/groups    -> {data,total,sums} one row per group of two or more brands
    GET /spend/duplicates/brands    -> {data,total,sums} the brands of one group (Molecule= its key),
                                       with the group's row (`group`)
    GET /spend/duplicates/units     -> {data,total,sums} the group per hospital (Material= one brand)

A group is a product key (molecule | strength | form | kind) with DUPLICATE_MIN_BRANDS or more
materials sold in the scope. Its cheapest brand is the lowest cost per unit (cost ÷ units) among
its materials with units and cost above 0 and at least CHEAPEST_MIN_QTY_SHARE of the group's
units. The indicative saving is Σ over its hospitals and materials of max(0, cost − units × that
cost per unit): each hospital's volume bought at the cheapest brand's cost per unit over the scope
(network-wide when every unit is in scope). One grain (hospital x material) for every saving, so a
group's saving is the sum of its brands' and of its hospitals'. Always "indicative": moving
between originator and biosimilar brands is a clinical decision.

Every filter of the revenue page applies (units, region, months, type, payer and payer group, MNC);
Segment takes onco / non-onco only. The item search (Item, Manufacturer, Generic) picks groups, not
rows: the groups are formed over the scope without it, so every brand of a group and its cheapest
stay, and only the groups holding a material picked are kept (each brand marked `picked`), as
purchase_insights keeps the whole selection's benchmark (v8 D16). HCG's spend analysis does not
split by formulary status: Status= is validated and named in scope.not_applied. Basis=qty sorts by
units and words the headline in units; saving, cost per unit and margin stay in rupees (said in the
notes).
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request

from app.api import formulary as F
from app.api import line_filters as LF
from app.api import revenue as R
from app.api import spend as S
from app.core import data_access as da
from app.core import regions
from app.core import table_query as tq
from app.etl.formulary import classify as K
from app.etl.formulary import config as FC

router = APIRouter()

DUPLICATE_MIN_BRANDS = 2
CHEAPEST_MIN_QTY_SHARE = 0.05
TOP_N = 10
NOTE_INDICATIVE = ("Indicative saving: each hospital's quantity of the group bought at its cheapest brand's cost per "
                   "unit (a brand with at least 5% of the group's quantity). Moving between originator and "
                   "biosimilar brands is a clinical decision.")
NOTE_KEY = ("A group is one molecule, strength and form (e.g. NIVOLUMAB 100MG injection) under two or more brands: "
            "the product the Prices view compares purchases on. Drugs only: consumables have no strength or form.")
NOTE_CONCENTRATION = "Strength written per mL or as a %: pack sizes may differ; compare cost per unit with care."
NOTE_NOT_COMPARED = "₹{lakhs} L of drug cost ({pct}%) has no strength or form in its description and is not compared."
NOTE_QTY_RUPEES = "Quantity counts units sold; saving, cost per unit and margin stay in rupees."
NOTE_UNIT_SAVING = "A hospital's saving is at the selection's cheapest brand (network standardisation)."
NOTE_SEARCH_GROUPS = ("The item, manufacturer and molecule picks choose groups: each group holding an item picked is "
                      "shown whole, with its other brands and its cheapest.")
WHY_CONSUMABLES = "Duplicate molecules compares drugs by strength and form; consumables have neither"
LAKH = 1e5

GROUP_COLUMNS = ["molecule_key", "molecule", "strength", "form", "kind", "segment", "segment_label", "brands",
                 "manufacturers", "units", "qty", "cost", "mrp", "margin", "margin_pct", "cost_per_unit",
                 "cheapest_material", "cheapest_desc", "cheapest_manufacturer", "cheapest_cost_per_unit",
                 "dearest_cost_per_unit", "spread", "saving_indicative", "saving_pct", "concentration"]
GROUP_SUMS = ["qty", "cost", "mrp", "margin", "saving_indicative"]
GROUP_FACETS = (tq.Facet("segment_label", "Segment"), tq.Facet("form", "Form", order="label"),
                tq.Facet("concentration", "Strength per mL or %", value_label=tq.yes_no))
BRAND_COLUMNS = ["material", "material_desc", "manufacturer", "units", "qty", "qty_share_pct", "cost", "cost_per_unit",
                 "mrp", "margin", "margin_pct", "cheapest", "below_floor", "picked", "saving_indicative"]
BRAND_SUMS = ["qty", "cost", "mrp", "margin", "saving_indicative"]
UNIT_COLUMNS = ["plant", "hospital_name", "region", "brands", "qty", "cost", "cost_per_unit", "mrp", "margin",
                "margin_pct", "saving_indicative"]
UNIT_SUMS = ["qty", "cost", "mrp", "margin", "saving_indicative"]
DRUG_SEGMENTS = {k: v for k, v in F.SEGMENTS.items()}


def _products_path():
    return F._data_dir() / f"{FC.PRODUCTS}.parquet"


def version() -> tuple:
    return R.version() + (F._stamp(_products_path()),)


def _products() -> pd.DataFrame:
    p = _products_path()
    stamp = F._stamp(p)
    if stamp is None:
        raise HTTPException(status_code=503, detail=F.NOT_BUILT)
    return F._read(str(p), stamp)


def _scope(Plant, Month, Type, Segment, Payer, Region, FY, Status, Mnc, PayerGroup, Item, Manufacturer, Generic,
           Basis) -> tuple:
    """(revenue scope over drugs, basis, not_applied)."""
    sc = R._scope(Plant, Month, Type, Segment, Payer, Region=Region, FY=FY, Mnc=Mnc, PayerGroup=PayerGroup,
                  Item=Item, Manufacturer=Manufacturer, Generic=Generic)
    if sc.segments and "consumables" in sc.segments:
        F._bad(f"{WHY_CONSUMABLES}: use Segment=onco or non-onco")
    sc = sc._replace(segments=sc.segments or tuple(DRUG_SEGMENTS))
    return sc, F._basis_arg(Basis), S.status_not_applied(Status)


def _cpu(cost: pd.Series, qty: pd.Series) -> pd.Series:
    return cost / qty.where(qty > 0)


def _brand_frame(d: pd.DataFrame) -> pd.DataFrame:
    """One row per (group, material) over sales rows `d` joined to their products."""
    g = d.groupby(["molecule_key", "material"])
    r = g[["qty", "cost", "mrp", "lines"]].sum()
    r["units"] = g["plant"].nunique()
    r = r.reset_index()
    names = d.sort_values("period").drop_duplicates("material", keep="last")[
        ["material", "material_desc", "manufacturer"]]
    return r.merge(names, on="material", how="left")


def _with_cheapest(b: pd.DataFrame) -> pd.DataFrame:
    """Each brand row with its group's cheapest material and cost per unit (E27)."""
    gq = b.groupby("molecule_key")["qty"].transform("sum")
    b = b.assign(qty_share=b["qty"] / gq.where(gq != 0), cost_per_unit=_cpu(b["cost"], b["qty"]))
    b["below_floor"] = ~(b["qty_share"] >= CHEAPEST_MIN_QTY_SHARE)
    eligible = (b["qty"] > 0) & (b["cost"] > 0) & ~b["below_floor"]
    cheapest = b[eligible].sort_values(["molecule_key", "cost_per_unit", "material"]).drop_duplicates("molecule_key")
    b = b.merge(cheapest[["molecule_key", "material", "cost_per_unit"]].rename(
        columns={"material": "cheapest_material", "cost_per_unit": "cheapest_cost_per_unit"}), on="molecule_key",
        how="left")
    b["cheapest"] = b["material"] == b["cheapest_material"]
    return b


def _plant_rows(keyed: pd.DataFrame, brands: pd.DataFrame) -> pd.DataFrame:
    """One row per (group, hospital, material) with its indicative saving at the group's cheapest
    cost per unit: the grain every saving is summed from (a hospital that paid more than the scope
    for the cheapest brand saves too), so a group, its brands and its hospitals add up."""
    pm = keyed.groupby(["molecule_key", "plant", "material"], as_index=False)[["qty", "cost", "mrp"]].sum()
    cheapest = brands.drop_duplicates("molecule_key").set_index("molecule_key")["cheapest_cost_per_unit"]
    pm["saving_indicative"] = (pm["cost"] - pm["qty"] * pm["molecule_key"].map(cheapest)).clip(lower=0).fillna(0.0)
    return pm


def _unsearched(sc: R.Scope) -> R.Scope:
    """`sc` without the item search, which picks groups rather than the rows they are formed from."""
    return sc._replace(lines=sc.lines._replace(items=None, manufacturers=None, generics=None))


@F._cache
def _frame_cached(sc: R.Scope, ver: tuple) -> dict:
    """The scope's drug sales joined to their products: the keyed rows, the brands (one row per
    group x material, with the cheapest and the saving), the hospitals (_plant_rows), and the drug
    cost and the part of it that could not be compared. The groups are formed over the scope
    without the item search; with one, only the groups holding a material it picks are kept, each
    brand marked `picked`, and the drug cost is that of the materials picked."""
    d = R._cut(R.sales_items(), _unsearched(sc))
    d = d.assign(material=d["material"].astype(str), plant=d["plant"].astype(str), period=d["period"].astype(str))
    p = _products()
    d = d.merge(p[["period", "material", "molecule_key", "molecule", "strength", "form", "kind", "concentration"]],
                on=["period", "material"], how="left")
    keyed = d[d["molecule_key"].notna()]
    brands = _with_cheapest(_brand_frame(keyed))
    plants = _plant_rows(keyed, brands)
    saving = plants.groupby(["molecule_key", "material"], as_index=False)["saving_indicative"].sum()
    brands = brands.merge(saving, on=["molecule_key", "material"], how="left")
    brands["picked"] = True
    if sc.lines.searching:
        hit = LF.search_mask(d, sc.lines)
        groups = set(d.loc[hit, "molecule_key"].dropna())
        keyed, brands, plants = (x[x["molecule_key"].isin(groups)] for x in (keyed, brands, plants))
        brands = brands.assign(picked=brands["material"].isin(set(d.loc[hit, "material"])))
        d = d[hit]
    return {"keyed": keyed, "brands": brands, "plants": plants,
            "drug_cost": float(d["cost"].sum()), "not_compared_cost": float(d.loc[d["molecule_key"].isna(), "cost"].sum())}


@F._cache
def _groups_cached(sc: R.Scope, basis: str, ver: tuple) -> pd.DataFrame:
    f = _frame_cached(sc, ver)
    b, keyed = f["brands"], f["keyed"]
    g = b.groupby("molecule_key")
    r = g[["qty", "cost", "mrp", "saving_indicative"]].sum()
    r["brands"] = g["material"].nunique()
    r["manufacturers"] = g["manufacturer"].nunique()
    r["dearest_cost_per_unit"] = g["cost_per_unit"].max()
    r["cheapest_material"] = g["cheapest_material"].first()
    r["cheapest_cost_per_unit"] = g["cheapest_cost_per_unit"].first()
    kg = keyed.groupby("molecule_key")
    r["units"] = kg["plant"].nunique()
    seg = keyed.groupby(["molecule_key", "category"])["cost"].sum().reset_index().sort_values(
        ["molecule_key", "cost"], ascending=[True, False]).drop_duplicates("molecule_key").set_index("molecule_key")
    r["segment"] = seg["category"].map(K.SEGMENT_KEY)
    info = keyed.drop_duplicates("molecule_key").set_index("molecule_key")[["molecule", "strength", "form", "kind"]]
    r = r.join(info)
    r["concentration"] = kg["concentration"].max().astype(bool)
    r = r[r["brands"] >= DUPLICATE_MIN_BRANDS].reset_index()
    cheap = b[b["cheapest"]][["molecule_key", "material_desc", "manufacturer"]].rename(
        columns={"material_desc": "cheapest_desc", "manufacturer": "cheapest_manufacturer"})
    r = r.merge(cheap, on="molecule_key", how="left")
    r["segment_label"] = r["segment"].map(F.SEGMENT_LABELS)
    r["margin"] = r["mrp"] - r["cost"]
    r["margin_pct"] = r["margin"] / r["mrp"].where(r["mrp"] != 0) * 100
    r["cost_per_unit"] = _cpu(r["cost"], r["qty"])
    r["spread"] = r["dearest_cost_per_unit"] / r["cheapest_cost_per_unit"].where(r["cheapest_cost_per_unit"] > 0)
    r["saving_pct"] = r["saving_indicative"] / r["cost"].where(r["cost"] != 0) * 100
    r = F._round(r, money=("cost", "mrp", "margin", "saving_indicative", "cost_per_unit", "cheapest_cost_per_unit",
                           "dearest_cost_per_unit"), pct=("margin_pct", "saving_pct", "spread"), qty=("qty",))
    order = ["saving_indicative", "cost"] if basis == "value" else ["qty", "cost"]
    r = r.sort_values([*order, "molecule_key"], ascending=[False, False, True], kind="mergesort")
    return r[GROUP_COLUMNS].reset_index(drop=True)


def _notes(sc: R.Scope, basis: str, f: dict, groups: pd.DataFrame) -> list:
    notes = [NOTE_KEY, NOTE_INDICATIVE]
    if f["not_compared_cost"]:
        notes.append(NOTE_NOT_COMPARED.format(lakhs=f"{f['not_compared_cost'] / LAKH:,.2f}",
                                              pct=F._share(f["not_compared_cost"], f["drug_cost"])))
    if bool(groups["concentration"].any()):
        notes.append(NOTE_CONCENTRATION)
    if sc.lines.searching:
        notes.append(NOTE_SEARCH_GROUPS)
    if basis == "qty":
        notes.append(NOTE_QTY_RUPEES)
    if len(sc.months) > 1:
        notes.append(F.NOTE_MONTHS)
    return notes + F.payer_pick_notes(sc)


def _echo(sc: R.Scope, basis: str, na: tuple) -> dict:
    return {**R.scope_echo(sc, F._sap_names()), "basis": basis, "not_applied": F.not_applied_echo(na)}


@router.get("/spend/duplicates/meta")
def spend_duplicates_meta():
    R.sales_periods()                       # 503 first
    # no formulary statuses: HCG's spend analysis does not split by them (the Status chip is not drawn)
    meta = {k: v for k, v in R._meta_cached(R.version()).items() if k != "statuses"}
    return {**meta, "segments": [{"key": k, "label": F.SEGMENT_LABELS[k]} for k in DRUG_SEGMENTS],
            "floor_pct": CHEAPEST_MIN_QTY_SHARE * 100, "min_brands": DUPLICATE_MIN_BRANDS,
            "notes": [NOTE_KEY, NOTE_INDICATIVE]}


@router.get("/spend/duplicates/overview")
def spend_duplicates_overview(Plant: str = Query(None), Month: str = Query(None), Type: str = Query(None),
                              Segment: str = Query(None), Payer: str = Query(None), Region: str = Query(None),
                              FY: str = Query(None), Status: str = Query(None), Mnc: str = Query(None),
                              PayerGroup: str = Query(None), Item: str = Query(None),
                              Manufacturer: str = Query(None), Generic: str = Query(None), Basis: str = Query(None)):
    sc, basis, na = _scope(Plant, Month, Type, Segment, Payer, Region, FY, Status, Mnc, PayerGroup, Item,
                           Manufacturer, Generic, Basis)
    return _overview_cached(sc, basis, na, version())


@F._cache
def _overview_cached(sc: R.Scope, basis: str, na: tuple, ver: tuple) -> dict:
    f = _frame_cached(sc, ver)
    groups = _groups_cached(sc, basis, ver)
    listed = f["brands"][f["brands"]["molecule_key"].isin(groups["molecule_key"])]
    cost, mrp = float(groups["cost"].sum()), float(groups["mrp"].sum())
    saving = float(groups["saving_indicative"].sum())
    headline = {"groups": int(len(groups)), "products": int(f["brands"]["molecule_key"].nunique()),
                "brands": int(listed["material"].nunique()), "manufacturers": int(listed["manufacturer"].nunique()),
                "cost": F._money(cost), "qty": round(float(groups["qty"].sum()), 3) + 0.0, "mrp": F._money(mrp),
                "margin": F._money(mrp - cost), "margin_pct": F._share(mrp - cost, mrp),
                "saving_indicative": F._money(saving), "saving_pct": F._share(saving, cost),
                "not_compared_cost": F._money(f["not_compared_cost"]),
                "not_compared_pct": F._share(f["not_compared_cost"], f["drug_cost"])}
    top = groups.head(TOP_N)[["molecule_key", "molecule", "strength", "form", "brands", "cost", "qty",
                              "saving_indicative"]]
    by_segment = []
    for key, label in F.SEGMENT_LABELS.items():
        s = groups[groups["segment"] == key]
        by_segment.append({"segment": key, "label": label, "groups": int(len(s)), "cost": F._money(s["cost"].sum()),
                           "qty": round(float(s["qty"].sum()), 3) + 0.0,
                           "saving_indicative": F._money(s["saving_indicative"].sum())})
    notes = _notes(sc, basis, f, groups) + [n.why for n in na]
    return {"scope": _echo(sc, basis, na), "basis": basis, "headline": headline, "top": da._clean_records(top),
            "by_segment": by_segment, "floor_pct": CHEAPEST_MIN_QTY_SHARE * 100, "min_brands": DUPLICATE_MIN_BRANDS,
            "notes": notes, "data_as_of": F._built_at()}


@router.get("/spend/duplicates/groups")
def spend_duplicates_groups(request: Request, Plant: str = Query(None), Month: str = Query(None),
                            Type: str = Query(None), Segment: str = Query(None), Payer: str = Query(None),
                            Region: str = Query(None), FY: str = Query(None), Status: str = Query(None),
                            Mnc: str = Query(None), PayerGroup: str = Query(None), Item: str = Query(None),
                            Manufacturer: str = Query(None), Generic: str = Query(None), Basis: str = Query(None)):
    sc, basis, na = _scope(Plant, Month, Type, Segment, Payer, Region, FY, Status, Mnc, PayerGroup, Item,
                           Manufacturer, Generic, Basis)
    return F.paged(request, _groups_cached(sc, basis, version()), GROUP_SUMS, na=na, facets=GROUP_FACETS,
                   scope=R.scope_chips(sc))


def _group(sc: R.Scope, basis: str, molecule) -> dict:
    """The group row of Molecule= (its key, case aside); 400 when not given, 404 when the scope has
    no such group."""
    key = F._str(molecule)
    if key is None:
        F._bad("Molecule is required: a group's molecule_key from /spend/duplicates/groups")
    groups = _groups_cached(sc, basis, version())
    hit = groups[groups["molecule_key"].str.upper() == key.upper()]
    if hit.empty:
        raise HTTPException(status_code=404, detail=f"No duplicate-molecule group '{key}' in this selection")
    return da._clean_records(hit.head(1))[0]


@router.get("/spend/duplicates/brands")
def spend_duplicates_brands(request: Request, Molecule: str = Query(None), Plant: str = Query(None),
                            Month: str = Query(None), Type: str = Query(None), Segment: str = Query(None),
                            Payer: str = Query(None), Region: str = Query(None), FY: str = Query(None),
                            Status: str = Query(None), Mnc: str = Query(None), PayerGroup: str = Query(None),
                            Item: str = Query(None), Manufacturer: str = Query(None), Generic: str = Query(None),
                            Basis: str = Query(None)):
    sc, basis, na = _scope(Plant, Month, Type, Segment, Payer, Region, FY, Status, Mnc, PayerGroup, Item,
                           Manufacturer, Generic, Basis)
    group = _group(sc, basis, Molecule)
    page = F.paged(request, _brands_cached(sc, basis, group["molecule_key"], version()), BRAND_SUMS, na=na,
                   scope=(*R.scope_chips(sc), tq.chip("Molecule", "Molecule", group["molecule_key"],
                                                      f"{group['molecule']} {group['strength']} {group['form']}")))
    return {**page, "group": group, "floor_pct": CHEAPEST_MIN_QTY_SHARE * 100}


@F._cache
def _brands_cached(sc: R.Scope, basis: str, key: str, ver: tuple) -> pd.DataFrame:
    b = _frame_cached(sc, ver)["brands"]
    r = b[b["molecule_key"] == key].copy()
    r["qty_share_pct"] = r["qty_share"] * 100
    r["margin"] = r["mrp"] - r["cost"]
    r["margin_pct"] = r["margin"] / r["mrp"].where(r["mrp"] != 0) * 100
    r = F._round(r, money=("cost", "mrp", "margin", "cost_per_unit", "saving_indicative"),
                 pct=("qty_share_pct", "margin_pct"), qty=("qty",))
    order = "cost" if basis == "value" else "qty"
    r = r.sort_values([order, "material"], ascending=[False, True], kind="mergesort")
    return r[BRAND_COLUMNS].reset_index(drop=True)


@router.get("/spend/duplicates/units")
def spend_duplicates_units(request: Request, Molecule: str = Query(None), Material: str = Query(None),
                           Plant: str = Query(None), Month: str = Query(None), Type: str = Query(None),
                           Segment: str = Query(None), Payer: str = Query(None), Region: str = Query(None),
                           FY: str = Query(None), Status: str = Query(None), Mnc: str = Query(None),
                           PayerGroup: str = Query(None), Item: str = Query(None), Manufacturer: str = Query(None),
                           Generic: str = Query(None), Basis: str = Query(None)):
    """The group per hospital (Material= one of its brands), each at the selection's cheapest."""
    sc, basis, na = _scope(Plant, Month, Type, Segment, Payer, Region, FY, Status, Mnc, PayerGroup, Item,
                           Manufacturer, Generic, Basis)
    group = _group(sc, basis, Molecule)
    material = F._code(Material)
    page = F.paged(request, _units_cached(sc, basis, group["molecule_key"], material, version()), UNIT_SUMS, na=na,
                   scope=(*R.scope_chips(sc), tq.chip("Molecule", "Molecule", group["molecule_key"]),
                          *((tq.chip("Material", "Brand", material),) if material else ())))
    return {**page, "group": group, "notes": [NOTE_UNIT_SAVING]}


@F._cache
def _units_cached(sc: R.Scope, basis: str, key: str, material: Optional[str], ver: tuple) -> pd.DataFrame:
    pm = _frame_cached(sc, ver)["plants"]
    pm = pm[pm["molecule_key"] == key]
    if material:
        pm = pm[pm["material"] == material]
    g = pm.groupby("plant")
    r = g[["qty", "cost", "mrp", "saving_indicative"]].sum()
    r["brands"] = g["material"].nunique()
    r = r.reset_index()
    hosp = F._hospitals()
    r["hospital_name"] = r["plant"].map(lambda p: hosp.get(p, {}).get("his_name") or F._his_name(p))
    r["region"] = r["plant"].map(regions.region_of)
    r["cost_per_unit"] = _cpu(r["cost"], r["qty"])
    r["margin"] = r["mrp"] - r["cost"]
    r["margin_pct"] = r["margin"] / r["mrp"].where(r["mrp"] != 0) * 100
    r = F._round(r, money=("cost", "mrp", "margin", "cost_per_unit", "saving_indicative"), pct=("margin_pct",),
                 qty=("qty",))
    order = "cost" if basis == "value" else "qty"
    r = r.sort_values([order, "plant"], ascending=[False, True], kind="mergesort")
    cols = [c for c in UNIT_COLUMNS if c != "brands" or not material]
    return r[cols].reset_index(drop=True)
