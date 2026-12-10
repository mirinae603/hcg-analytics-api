# tests/test_formulary_products.py — the like-for-like product of a drug (products.product_of): the
# house product key of the Prices view, filled from the sales STRENGTH when the description has none.
from __future__ import annotations

import pandas as pd
import pytest

from app.etl.formulary.products import PRODUCTS_COLUMNS, product_of, product_rows
from app.etl.purchase import prices as P


@pytest.mark.parametrize("group, desc", [("NIVOLUMAB", "OPDYTA 100MG INJ VIAL"),
                                         ("PACLITAXEL", "ATPACLI 100MG INJ VIAL"),
                                         ("TRAMADOL HCL", "COPTRADOL 50MG/ML INJ 2ML AMP")])
def test_the_description_strength_wins_and_equals_the_prices_key(group, desc):
    out = product_of(group, desc, "999MG")
    assert {k: out[k] for k in P.PRODUCT_COLUMNS} == P.product_key(group, desc)
    assert out["strength_source"] == "description" and out["concentration"] is False


def test_the_sales_strength_fills_a_missing_one():
    out = product_of("ONDANSETRON", "EMESET INJ", "4 mg")
    assert (out["molecule_key"], out["strength"], out["strength_source"]) == ("ONDANSETRON|4MG|INJ|", "4MG", "sales")


def test_a_strength_per_volume_is_kept_as_written_and_flagged():
    out = product_of("ONDANSETRON", "EMESET INJ", "2MG / 1ML")
    assert (out["molecule_key"], out["concentration"]) == ("ONDANSETRON|2MG/1ML|INJ|", True)
    assert product_of("CARBOPLATIN", "CARBO 10MG/ML INJ", None)["concentration"] is True
    assert product_of("LIGNOCAINE", "XYLO 2% GEL 30GM", None)["concentration"] is True


def test_no_form_or_no_strength_is_not_compared():
    assert product_of("X", "NOFORM 10MG", None)["molecule_key"] is None
    out = product_of("ONDANSETRON", "EMESET INJ", None)
    assert (out["molecule_key"], out["strength"], out["strength_source"]) == (None, None, None)


def test_product_rows_key_drugs_only():
    mat = pd.DataFrame({"material": ["101001", "201001", "300001", ""],
                        "category": ["Onco Drugs", "Other Drugs", "Consumables", "Unclassified"],
                        "m_desc": ["OPDYTA 100MG INJ", "EMESET INJ", "SYRINGE 5ML", None],
                        "m_generic": ["NIVOLUMAB", "ONDANSETRON", "SYRINGE", None]})
    out = product_rows("2026-08", mat, {"201001": "4MG"})
    assert list(out.columns) == PRODUCTS_COLUMNS and list(out["material"]) == ["101001", "201001"]
    assert list(out["molecule_key"]) == ["NIVOLUMAB|100MG|INJ|", "ONDANSETRON|4MG|INJ|"]
    assert out["concentration"].dtype == bool


@pytest.mark.parametrize("strength", ["0", "0MG", " 0 "])
def test_a_sales_strength_of_no_dose_is_no_strength(strength):
    """The sales file writes '0' for no strength: such a product is not compared, never keyed
    'MOLECULE|0|FORM|' with other strengths and formulations."""
    out = product_of("CLONAZEPAM+ESCITALOPRAM", "XYZ TAB", strength)
    assert out["strength"] is None and out["molecule_key"] is None and out["strength_source"] is None
    assert product_of("CLONAZEPAM+ESCITALOPRAM", "XYZ TAB", "0.5MG")["molecule_key"] == "CLONAZEPAM+ESCITALOPRAM|0.5MG|TAB|"
