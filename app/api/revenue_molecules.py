"""IP & OP Revenue — molecule-wise margin (HCG's new list #4).

Served from sales_items, like the rest of the revenue page: every category, one row per month x
unit x patient type x payer x item. A molecule is the item's generic name as the tables store it
(HCG's Item Master Minor Group, else the HIS GENERICNAME): the Generic search's field. A blank
generic is the molecule "Not recorded".

    GET /revenue/molecules/overview      -> headline (revenue, cost, margin, margin %, molecules)
                                            and the high- and low-margin molecules (top
                                            MOLECULE_TOP_N each by margin %, among the molecules
                                            with at least MOLECULE_MIN_REVENUE_SHARE of revenue)
    GET /revenue/molecules               -> {data,total,sums} one row per molecule
    GET /revenue/molecules/brands        -> {data,total,sums} the brands of one molecule (Molecule=),
                                            with the molecule's own row (`molecule`)

Every filter of the revenue page applies (revenue._scope): units, region, months, type, segment,
payer and payer group, status, MNC and the item search. Basis=qty counts units sold: amounts,
sorting and the headline follow it; margin and margin % have no quantity version and stay in
rupees (said in the notes). Revenue = MRP, margin = MRP − cost, margin % = margin ÷ MRP: ratios of
sums, as block() does.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request

from app.api import formulary as F
from app.api import revenue as R
from app.core import data_access as da
from app.core import table_query as tq
from app.etl.formulary import classify as K

router = APIRouter()

MOLECULE_MIN_REVENUE_SHARE = 0.001
MOLECULE_TOP_N = 10
NO_MOLECULE = "Not recorded"
NOTE_MOLECULE = ("Molecule = the item's generic name (HCG's Item Master Minor Group). Margin = MRP − cost; "
                 "margin % = margin ÷ MRP.")
NOTE_RANKED = ("High and low margin: the {n} molecules with the highest and the lowest margin %, among those "
               "with at least {pct:g}% of the selection's revenue.")
NOTE_QTY_RUPEES = "Quantity counts units sold; margin and margin % have no quantity version and stay in rupees."
SUMS = ["mrp", "cost", "qty", "lines", "cost_missing_lines", "mrp_cost_missing"]
MOLECULE_COLUMNS = ["molecule", "segment", "segment_label", "brands", "manufacturers", "units", "qty", "mrp", "cost",
                    "margin", "margin_pct", "revenue_share_pct", "lines", "cost_missing_lines", "mrp_cost_missing"]
BRAND_COLUMNS = ["material", "material_desc", "manufacturer", "units", "qty", "mrp", "cost", "margin", "margin_pct",
                 "revenue_share_pct", "lines"]
LIST_SUMS = ["qty", "mrp", "cost", "margin", "lines", "cost_missing_lines", "mrp_cost_missing"]
MOLECULE_FACETS = (tq.Facet("segment_label", "Segment"),)
BRAND_FACETS = (tq.Facet("manufacturer", "Manufacturer"),)
SEGMENT_OF_CATEGORY = {c: k for k, c in R.SEGMENTS.items()}


def _scope(Plant, Month, Type, Segment, Payer, Region, FY, Status, Mnc, PayerGroup, Item, Manufacturer, Generic,
           Basis) -> tuple:
    """(revenue scope, basis) of a molecule view."""
    sc = R._scope(Plant, Month, Type, Segment, Payer, Region=Region, FY=FY, Status=Status, Mnc=Mnc,
                  PayerGroup=PayerGroup, Item=Item, Manufacturer=Manufacturer, Generic=Generic)
    return sc, F._basis_arg(Basis)


def _molecule(d: pd.DataFrame) -> pd.Series:
    g = d["generic_name"].astype("string").str.strip()
    return g.where(g.notna() & (g != ""), NO_MOLECULE).astype(str)


def _margins(r: pd.DataFrame, whole_mrp: float) -> pd.DataFrame:
    r["margin"] = r["mrp"] - r["cost"]
    r["margin_pct"] = r["margin"] / r["mrp"].where(r["mrp"] != 0) * 100
    r["revenue_share_pct"] = r["mrp"] / whole_mrp * 100 if whole_mrp else np.nan
    return F._round(r, money=("mrp", "cost", "margin", "mrp_cost_missing"), pct=("margin_pct", "revenue_share_pct"),
                    qty=("qty",))


def _order(r: pd.DataFrame, basis: str, key: str) -> pd.DataFrame:
    """Biggest first on the Basis measure: revenue (MRP), or units sold."""
    m = "mrp" if basis == "value" else "qty"
    return r.sort_values([m, key], ascending=[False, True], kind="mergesort").reset_index(drop=True)


@F._cache
def _molecules_cached(sc: R.Scope, basis: str, ver: tuple) -> pd.DataFrame:
    d = R._cut(R.sales_items(), sc)
    d = d.assign(molecule=_molecule(d), material=d["material"].astype(str), plant=d["plant"].astype(str))
    g = d.groupby("molecule")
    r = g[SUMS].sum()
    r["brands"] = g["material"].nunique()
    r["manufacturers"] = g["manufacturer"].nunique()
    r["units"] = g["plant"].nunique()
    # the segment holding most of the molecule's cost
    seg = d.groupby(["molecule", "category"])["cost"].sum().reset_index()
    seg = seg.sort_values(["molecule", "cost", "category"], ascending=[True, False, True]).drop_duplicates("molecule")
    r["segment"] = seg.set_index("molecule")["category"].map(SEGMENT_OF_CATEGORY).reindex(r.index)
    r = r.reset_index()
    r["segment_label"] = r["segment"].map(R.SEGMENT_LABELS)
    r = _margins(r, float(d["mrp"].sum()))
    r[["lines", "cost_missing_lines"]] = r[["lines", "cost_missing_lines"]].astype("int64")
    return _order(r, basis, "molecule")[MOLECULE_COLUMNS]


def _ranked(r: pd.DataFrame) -> tuple:
    """(high, low): the MOLECULE_TOP_N molecules of the highest and lowest margin %, among those with
    at least MOLECULE_MIN_REVENUE_SHARE of the revenue; equal margins by revenue."""
    floor = MOLECULE_MIN_REVENUE_SHARE * float(r["mrp"].sum())
    ranked = r[(r["mrp"] >= floor) & (r["mrp"] > 0) & r["margin_pct"].notna()]
    high = ranked.sort_values(["margin_pct", "mrp"], ascending=[False, False], kind="mergesort").head(MOLECULE_TOP_N)
    low = ranked.sort_values(["margin_pct", "mrp"], ascending=[True, False], kind="mergesort").head(MOLECULE_TOP_N)
    return high, low


@router.get("/revenue/molecules/overview")
def revenue_molecules_overview(Plant: str = Query(None), Month: str = Query(None), Type: str = Query(None),
                               Segment: str = Query(None), Payer: str = Query(None), Region: str = Query(None),
                               FY: str = Query(None), Status: str = Query(None), Mnc: str = Query(None),
                               PayerGroup: str = Query(None), Item: str = Query(None),
                               Manufacturer: str = Query(None), Generic: str = Query(None), Basis: str = Query(None)):
    sc, basis = _scope(Plant, Month, Type, Segment, Payer, Region, FY, Status, Mnc, PayerGroup, Item, Manufacturer,
                       Generic, Basis)
    return _overview_cached(sc, basis, R.version())


@F._cache
def _overview_cached(sc: R.Scope, basis: str, ver: tuple) -> dict:
    r = _molecules_cached(sc, basis, ver)
    head = R.block_of(R._cut(R.sales_items(), sc))
    high, low = _ranked(r)
    notes = [NOTE_MOLECULE, NOTE_RANKED.format(n=MOLECULE_TOP_N, pct=MOLECULE_MIN_REVENUE_SHARE * 100)]
    if basis == "qty":
        notes.append(NOTE_QTY_RUPEES)
    if len(sc.months) > 1:
        notes.append(F.NOTE_MONTHS)
    notes += F.payer_pick_notes(sc)
    return {"scope": R.scope_echo(sc, F._sap_names()), "basis": basis,
            "headline": {**head, "molecules": int(len(r))},
            "high": da._clean_records(high), "low": da._clean_records(low),
            "floor_share_pct": MOLECULE_MIN_REVENUE_SHARE * 100, "top_n": MOLECULE_TOP_N,
            "notes": notes, "data_as_of": F._built_at()}


@router.get("/revenue/molecules")
def revenue_molecules(request: Request, Plant: str = Query(None), Month: str = Query(None), Type: str = Query(None),
                      Segment: str = Query(None), Payer: str = Query(None), Region: str = Query(None),
                      FY: str = Query(None), Status: str = Query(None), Mnc: str = Query(None),
                      PayerGroup: str = Query(None), Item: str = Query(None), Manufacturer: str = Query(None),
                      Generic: str = Query(None), Basis: str = Query(None)):
    sc, basis = _scope(Plant, Month, Type, Segment, Payer, Region, FY, Status, Mnc, PayerGroup, Item, Manufacturer,
                       Generic, Basis)
    return da.paginate(R.SALES_ITEMS, None, request.query_params, col_map={},
                         frame=_molecules_cached(sc, basis, R.version()), sum_cols=LIST_SUMS, facets=MOLECULE_FACETS,
                         scope=R.scope_chips(sc), max_page_size=tq.EXPORT_MAX_PAGE)


@router.get("/revenue/molecules/brands")
def revenue_molecule_brands(request: Request, Molecule: str = Query(None), Plant: str = Query(None),
                            Month: str = Query(None), Type: str = Query(None), Segment: str = Query(None),
                            Payer: str = Query(None), Region: str = Query(None), FY: str = Query(None),
                            Status: str = Query(None), Mnc: str = Query(None), PayerGroup: str = Query(None),
                            Item: str = Query(None), Manufacturer: str = Query(None), Generic: str = Query(None),
                            Basis: str = Query(None)):
    """The brands of one molecule (Molecule= its name, case and spacing aside) over the scope."""
    sc, basis = _scope(Plant, Month, Type, Segment, Payer, Region, FY, Status, Mnc, PayerGroup, Item, Manufacturer,
                       Generic, Basis)
    name = F._str(Molecule)
    if name is None:
        F._bad("Molecule is required: a generic name from /revenue/molecules")
    mols = _molecules_cached(sc, basis, R.version())
    hit = mols[mols["molecule"].map(K.norm_text) == K.norm_text(name)]
    if hit.empty:
        raise HTTPException(status_code=404, detail=f"No sales of the molecule '{name}' in this selection")
    molecule = hit.iloc[0]["molecule"]
    page = da.paginate(R.SALES_ITEMS, None, request.query_params, col_map={},
                         frame=_brands_cached(sc, basis, molecule, R.version()), sum_cols=LIST_SUMS[:-2],
                         facets=BRAND_FACETS, scope=(*R.scope_chips(sc), tq.chip("Molecule", "Molecule", molecule)),
                         max_page_size=tq.EXPORT_MAX_PAGE)
    return {**page, "molecule": da._clean_records(hit.head(1))[0]}


@F._cache
def _brands_cached(sc: R.Scope, basis: str, molecule: str, ver: tuple) -> pd.DataFrame:
    d = R._cut(R.sales_items(), sc)
    d = d[_molecule(d) == molecule].assign(material=lambda x: x["material"].astype(str),
                                           plant=lambda x: x["plant"].astype(str))
    g = d.groupby("material")
    r = g[["mrp", "cost", "qty", "lines", "mrp_cost_missing"]].sum()
    r["units"] = g["plant"].nunique()
    r = r.reset_index().merge(d.sort_values("period").drop_duplicates("material", keep="last")
                              [["material", "material_desc", "manufacturer"]], on="material", how="left")
    r = _margins(r, float(d["mrp"].sum()))
    r["lines"] = r["lines"].astype("int64")
    return _order(r, basis, "material")[BRAND_COLUMNS]
