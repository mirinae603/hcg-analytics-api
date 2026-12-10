"""The like-for-like product of each drug sold in a month: the duplicate-molecule groups.

A product is the house key the Prices view compares purchases on
(app/etl/purchase/prices.product_key: 'MOLECULE|STRENGTH|FORM|KIND'), so the two views name
the same groups. It is read from the item's Item Master minor group (else the HIS generic name)
and description; it already turns '50MG/ML INJ 2ML' into the pack's total dose. When the
description gives no strength, the sales lines' STRENGTH (the material's most frequent) fills it
(strength_source 'sales'); a sales strength written per volume or as a % keeps that form
('2MG/1ML'), so it never joins a product of one pack dose ('2MG'). A sales strength naming no
dose above 0 (the file writes '0' for none) is no strength: it would join different strengths
and formulations under one key ('CLONAZEPAM+ESCITALOPRAM|0|TAB|'). A strength still written
per volume or as a % flags the product `concentration`: its pack sizes may differ. A drug whose molecule, strength or
form cannot be read has no key and is not compared. Consumables carry no strength or form, so
only drugs are keyed.
"""
from __future__ import annotations

import re
from typing import Optional

import pandas as pd

from app.etl.formulary import classify as K
from app.etl.purchase import molecule as Mo
from app.etl.purchase import prices as P

PRODUCTS_COLUMNS = ["period", "material", "molecule_key", "molecule", "strength", "form", "kind",
                    "strength_source", "concentration"]
CONCENTRATION_RE = re.compile(r"/|%")          # a strength per volume or a percentage
# A dose per volume in a description ('50MG/ML', '2MG/1ML') that total_dose could not turn into
# the pack's dose (no single pack volume written).
PER_VOLUME_RE = re.compile(r"\d\s*(MCG|MG|GM|IU)\s*/\s*(\d+(\.\d+)?\s*)?ML\b")
STRENGTH_FROM_DESCRIPTION, STRENGTH_FROM_SALES = "description", "sales"
NUMBER_RE = re.compile(r"\d+(\.\d+)?")


def names_a_dose(strength: str) -> bool:
    """`strength` writes a number above 0 ('0' and '0MG' name no dose)."""
    return any(float(n.group()) > 0 for n in NUMBER_RE.finditer(strength))


def product_of(minor_group, desc, sales_strength=None) -> dict:
    """The product of one drug: prices.product_key of its minor group and description; when the
    description gives no strength, the sales STRENGTH fills it (strength_source 'sales', else
    'description'): through molecule.strength_key, or as written (spaces removed) when it is per
    volume or a %, and only when it names a dose above 0. A key stays None when the molecule,
    strength or form is not written (not compared)."""
    out = P.product_key(minor_group, desc)
    source = STRENGTH_FROM_DESCRIPTION if out["strength"] else None
    raw = out["strength"] or ""
    if not out["strength"] and not K.is_blank(sales_strength):
        raw = K.norm_text(sales_strength)
        filled = raw.replace(" ", "") if CONCENTRATION_RE.search(raw) else Mo.strength_key(raw)
        if filled and names_a_dose(filled):
            out["strength"], source = filled, STRENGTH_FROM_SALES
            if out["molecule"] and out["form"]:
                out["molecule_key"] = P.KEY_SEP.join([out["molecule"], filled, out["form"], out["kind"] or ""])
    text = Mo.clean_desc(desc)
    per_volume = bool(PER_VOLUME_RE.search(text)) and Mo.total_dose(text) is None
    concentration = bool(out["strength"]) and (bool(CONCENTRATION_RE.search(raw))
                                              or (source == STRENGTH_FROM_DESCRIPTION and per_volume))
    return {**out, "strength_source": source, "concentration": concentration}


def product_rows(period: str, mat: pd.DataFrame, strengths: Optional[dict] = None) -> pd.DataFrame:
    """One row per drug material sold in `period`. `mat` is aggregate._material_lookup's frame
    (material, category, m_desc, m_generic); `strengths` {material: the sales lines' most
    frequent STRENGTH}."""
    strengths = strengths or {}
    drugs = mat[mat["category"].isin(K.DRUG_CATEGORIES) & (mat["material"] != "")]
    rows = [{"period": period, "material": m, **product_of(g, d, strengths.get(m))}
            for m, d, g in zip(drugs["material"], drugs["m_desc"], drugs["m_generic"])]
    out = pd.DataFrame(rows, columns=PRODUCTS_COLUMNS)
    out["concentration"] = out["concentration"].astype(bool)
    return out
