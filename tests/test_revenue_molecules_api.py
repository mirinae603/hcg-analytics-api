# tests/test_revenue_molecules_api.py — IP & OP Revenue's molecule-wise margin (/revenue/molecules*),
# on the tiny dataset of tests/line_fixtures.py. Aug-26 by hand: NIVOLUMAB MRP 7,10,300, cost
# 6,00,100; PEMBROLIZUMAB 9,500 / 9,000; PARACETAMOL 250 / 130; SYRINGE 90 / 40. Revenue 7,20,140.
from __future__ import annotations

import pandas as pd
import pytest

from app.api import revenue_molecules as RM
from tests.line_fixtures import AUG, get, line_data  # noqa: F401 (line_data: fixture)


def test_molecules_add_up_to_the_revenue_overview(client, line_data):
    d = get(client, "/revenue/molecules", Month=AUG)
    ov = get(client, "/revenue/overview", Month=AUG)["headline"]
    assert d["sums"]["mrp"] == ov["mrp"] == 720140.0 and d["sums"]["cost"] == ov["cost"]
    rows = {r["molecule"]: r for r in d["data"]}
    n = rows["NIVOLUMAB"]
    assert (n["brands"], n["manufacturers"], n["units"], n["segment"], n["segment_label"]) == (3, 3, 2, "onco", "Onco")
    assert (n["mrp"], n["cost"], n["margin"]) == (710300.0, 600100.0, 110200.0)
    assert n["margin_pct"] == pytest.approx(110200 / 710300 * 100, abs=1e-4)
    assert [r["molecule"] for r in d["data"]][0] == "NIVOLUMAB"            # by revenue


def test_high_and_low_margin_keep_to_the_revenue_floor(client, line_data):
    d = get(client, "/revenue/molecules/overview", Month=AUG)
    # the floor is 0.1% of 7,20,140 = 720.14: PARACETAMOL (250) and SYRINGE (90) are not ranked
    assert [r["molecule"] for r in d["high"]] == ["NIVOLUMAB", "PEMBROLIZUMAB"]
    assert [r["molecule"] for r in d["low"]] == ["PEMBROLIZUMAB", "NIVOLUMAB"]
    assert d["headline"]["molecules"] == 4 and d["headline"]["mrp"] == 720140.0
    assert d["floor_share_pct"] == 0.1 and RM.NOTE_MOLECULE in d["notes"]


def test_a_blank_generic_is_not_recorded(client, line_data):
    p = line_data / "formulary" / "sales_items.parquet"
    t = pd.read_parquet(p)
    t.loc[t["material"] == "300001", "generic_name"] = None
    t.to_parquet(p, index=False)
    rows = {r["molecule"]: r for r in get(client, "/revenue/molecules", Month=AUG)["data"]}
    assert rows[RM.NO_MOLECULE]["mrp"] == 90.0 and "SYRINGE" not in rows


def test_the_brands_drill_adds_up_and_an_unknown_molecule_is_a_404(client, line_data):
    d = get(client, "/revenue/molecules/brands", Month=AUG, Molecule=" nivolumab ")
    assert d["molecule"]["molecule"] == "NIVOLUMAB"
    assert [(r["material"], r["mrp"], r["units"]) for r in d["data"]] == [
        ("101001", 550000.0, 2), ("101002", 160000.0, 1), ("101003", 300.0, 1)]
    assert d["sums"]["mrp"] == d["molecule"]["mrp"]
    assert client.get("/revenue/molecules/brands", params={"Month": AUG, "Molecule": "ASPIRIN"}).status_code == 404
    assert client.get("/revenue/molecules/brands", params={"Month": AUG}).status_code == 400


def test_quantity_counts_units_and_keeps_margin_in_rupees(client, line_data):
    d = get(client, "/revenue/molecules", Month=AUG, Basis="qty")
    assert [r["molecule"] for r in d["data"]][:2] == ["PARACETAMOL", "NIVOLUMAB"]      # 200 units, then 91
    o = get(client, "/revenue/molecules/overview", Month=AUG, Basis="qty")
    assert RM.NOTE_QTY_RUPEES in o["notes"] and o["basis"] == "qty"
    assert [r["molecule"] for r in o["high"]] == ["NIVOLUMAB", "PEMBROLIZUMAB"]       # margin % ranks either way


def test_the_page_filters_apply(client, line_data):
    d = get(client, "/revenue/molecules", Month=AUG, PayerGroup="GOV:cghs")
    assert {r["molecule"]: r["mrp"] for r in d["data"]} == {"NIVOLUMAB": 110000.0, "SYRINGE": 90.0}
    g = get(client, "/revenue/molecules", Month=AUG, Generic="paracetamol")
    assert [r["molecule"] for r in g["data"]] == ["PARACETAMOL"]


def test_a_payer_pick_over_a_month_matched_by_name_says_so(client, line_data):
    months = f"{AUG},2026-07"
    o = get(client, "/revenue/molecules/overview", Month=months, PayerGroup="GOV:cghs")
    assert any("Jul-26: HCG's sales file has no payer id" in n for n in o["notes"])
    assert any("no payer id" in n for n in get(client, "/revenue/molecules/overview", Month=months, Payer="GOV")["notes"])
    assert not any("no payer id" in n for n in get(client, "/revenue/molecules/overview", Month=months)["notes"])
