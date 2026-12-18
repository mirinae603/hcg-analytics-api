# tests/test_duplicates_api.py — Spend Analysis' duplicate molecules (/spend/duplicates/*), on the
# tiny dataset of tests/line_fixtures.py. By hand, Aug-26: NIVOLUMAB 100MG injection under three
# brands — OPDYTA 50 units for 5,00,000 (10,000 a unit), TISHTHA 40 for 1,00,000 (2,500) and
# NIVOMAB 1 for 100 (1.1% of the group's units: under the 5% floor, never the cheapest);
# PARACETAMOL 500MG tablets under two — PARA 100 for 50, CROCIN 100 for 80. KEYTRUDA is alone.
from __future__ import annotations

import pytest

from app.api import duplicates as D
from tests.line_fixtures import AUG, get, line_data  # noqa: F401 (line_data: fixture)

NIVO, PARA = "NIVOLUMAB|100MG|INJ|", "PARACETAMOL|500MG|TAB|"


def groups(client, **params):
    return get(client, "/spend/duplicates/groups", **{"Month": AUG, **params})


def test_groups_need_two_brands_and_the_cheapest_respects_the_floor(client, line_data):
    d = groups(client)
    rows = {r["molecule_key"]: r for r in d["data"]}
    assert list(rows) == [NIVO, PARA]                                   # KEYTRUDA (one brand) is not listed
    n = rows[NIVO]
    assert (n["brands"], n["manufacturers"], n["units"], n["qty"], n["cost"]) == (3, 3, 2, 91.0, 600100.0)
    assert (n["cheapest_material"], n["cheapest_desc"], n["cheapest_cost_per_unit"]) == (
        "101002", "TISHTHA 100MG INJ VIAL", 2500.0)
    assert n["dearest_cost_per_unit"] == 10000.0 and n["spread"] == 4.0
    # 5,00,000 - 50 x 2,500 = 3,75,000 (TISHTHA saves nothing; NIVOMAB costs less than 2,500 a unit)
    assert n["saving_indicative"] == 375000.0 and n["saving_pct"] == pytest.approx(375000 / 600100 * 100, abs=1e-4)
    assert rows[PARA]["saving_indicative"] == 30.0 and rows[PARA]["cheapest_material"] == "201001"
    assert d["sums"]["saving_indicative"] == 375030.0


def test_the_overview_headline_top_and_segments(client, line_data):
    d = get(client, "/spend/duplicates/overview", Month=AUG)
    h = d["headline"]
    assert (h["groups"], h["products"], h["brands"], h["manufacturers"]) == (2, 3, 5, 5)
    assert (h["cost"], h["saving_indicative"], h["not_compared_cost"]) == (600230.0, 375030.0, 0.0)
    assert [t["molecule_key"] for t in d["top"]] == [NIVO, PARA]
    assert {s["segment"]: s["groups"] for s in d["by_segment"]} == {"onco": 1, "non-onco": 1}
    assert D.NOTE_INDICATIVE in d["notes"] and d["floor_pct"] == 5.0 and d["min_brands"] == 2


def test_brands_and_units_add_up_to_the_group(client, line_data):
    b = get(client, "/spend/duplicates/brands", Month=AUG, Molecule=NIVO.lower())
    assert b["group"]["molecule_key"] == NIVO
    rows = [(r["material"], r["cheapest"], r["below_floor"], r["saving_indicative"]) for r in b["data"]]
    assert rows == [("101001", False, False, 375000.0), ("101002", True, False, 0.0), ("101003", False, True, 0.0)]
    assert b["sums"]["cost"] == b["group"]["cost"] and b["sums"]["saving_indicative"] == 375000.0
    u = get(client, "/spend/duplicates/units", Month=AUG, Molecule=NIVO)
    assert [(r["plant"], r["brands"], r["saving_indicative"]) for r in u["data"]] == [
        ("HC06", 2, 300000.0), ("HC05", 2, 75000.0)]
    assert u["sums"]["cost"] == 600100.0 and u["sums"]["saving_indicative"] == 375000.0
    one = get(client, "/spend/duplicates/units", Month=AUG, Molecule=NIVO, Material="101002")
    assert [(r["plant"], r["qty"]) for r in one["data"]] == [("HC05", 40.0)] and "brands" not in one["data"][0]


def test_a_strength_per_volume_is_flagged(client, line_data):
    import pandas as pd
    p = line_data / "formulary" / "formulary_products.parquet"
    t = pd.read_parquet(p)
    t.loc[t["molecule_key"] == NIVO, "concentration"] = True
    t.to_parquet(p, index=False)
    d = get(client, "/spend/duplicates/overview", Month=AUG)
    assert D.NOTE_CONCENTRATION in d["notes"]
    assert {r["molecule_key"]: r["concentration"] for r in groups(client)["data"]} == {NIVO: True, PARA: False}


def test_quantity_sorts_by_units_and_keeps_rupees(client, line_data):
    d = groups(client, Basis="qty")
    assert [r["molecule_key"] for r in d["data"]] == [PARA, NIVO]       # 200 units before 91
    assert d["data"][1]["saving_indicative"] == 375000.0
    o = get(client, "/spend/duplicates/overview", Month=AUG, Basis="qty")
    assert D.NOTE_QTY_RUPEES in o["notes"] and o["basis"] == "qty"


def test_consumables_are_a_400_and_status_is_not_applied(client, line_data):
    r = client.get("/spend/duplicates/groups", params={"Segment": "consumables"})
    assert r.status_code == 400 and "consumables have neither" in r.json()["detail"]
    d = groups(client, Status="formulary")
    assert [n["filter"] for n in d["not_applied"]] == ["Status"] and d["total"] == 2


def test_filters_and_search_narrow_the_groups(client, line_data):
    # KR only: OPDYTA 10 units and TISHTHA 40; NIVOMAB was sold at DR
    kr = {r["molecule_key"]: r for r in groups(client, Plant="HC05")["data"]}
    assert kr[NIVO]["brands"] == 2 and kr[NIVO]["saving_indicative"] == 75000.0
    assert [r["molecule_key"] for r in groups(client, Manufacturer="MAKER FOUR|MAKER, THREE")["data"]] == [PARA]
    assert [r["molecule_key"] for r in groups(client, Segment="onco")["data"]] == [NIVO]


def test_bad_drills(client, line_data):
    assert client.get("/spend/duplicates/brands", params={"Month": AUG}).status_code == 400
    assert client.get("/spend/duplicates/brands", params={"Month": AUG, "Molecule": "X|1MG|TAB|"}).status_code == 404


def test_the_csv_projection(client, line_data):
    d = groups(client, fields="molecule_key,saving_indicative")
    assert d["data"][0] == {"molecule_key": NIVO, "saving_indicative": 375000.0}


def test_meta(client, line_data):
    m = get(client, "/spend/duplicates/meta")
    assert "statuses" not in m                  # Spend Analysis does not split by formulary status
    assert [s["key"] for s in m["segments"]] == ["onco", "non-onco"] and m["floor_pct"] == 5.0
    assert m["months"] and m["payer_groups"]


def _tishtha_dearer_at_dr(line_data):
    """TISHTHA (the cheapest brand) also bought at DR: 10 units for 30,000 (3,000 a unit, above the
    network's). Network TISHTHA is then 50 units for 1,30,000 (2,600 a unit, still the cheapest)."""
    import pandas as pd
    p = line_data / "formulary" / "sales_items.parquet"
    t = pd.read_parquet(p)
    row = t[(t["material"] == "101002") & (t["period"] == AUG)].iloc[[0]].copy()
    row[["plant", "hospital", "hospital_name"]] = ["HC06", "KABHD", "HCG DR, Bangalore"]
    row[["payer_bucket", "payer_group", "qty", "cost", "mrp"]] = ["CASH", "Cash", 10.0, 30000.0, 40000.0]
    pd.concat([t, row], ignore_index=True).to_parquet(p, index=False)


def test_the_group_its_brands_and_its_hospitals_add_up_when_the_cheapest_is_bought_dearer(client, line_data):
    _tishtha_dearer_at_dr(line_data)
    # per hospital x material at 2,600 a unit: OPDYTA KR 1,00,000 - 10 x 2,600 = 74,000, OPDYTA DR
    # 4,00,000 - 40 x 2,600 = 2,96,000, TISHTHA DR 30,000 - 10 x 2,600 = 4,000 (KR and NIVOMAB: 0)
    g = {r["molecule_key"]: r for r in groups(client)["data"]}[NIVO]
    assert g["cheapest_cost_per_unit"] == 2600.0 and g["saving_indicative"] == 374000.0
    b = get(client, "/spend/duplicates/brands", Month=AUG, Molecule=NIVO)
    assert {r["material"]: r["saving_indicative"] for r in b["data"]} == {"101001": 370000.0, "101002": 4000.0,
                                                                          "101003": 0.0}
    u = get(client, "/spend/duplicates/units", Month=AUG, Molecule=NIVO)
    assert {r["plant"]: r["saving_indicative"] for r in u["data"]} == {"HC05": 74000.0, "HC06": 300000.0}
    assert u["sums"]["saving_indicative"] == b["sums"]["saving_indicative"] == g["saving_indicative"]


def test_a_brand_pick_keeps_its_whole_group(client, line_data):
    # Item= the dear brand: the group stays with its other brands, its cheapest and its saving
    d = groups(client, Item="101001")
    assert [r["molecule_key"] for r in d["data"]] == [NIVO]
    assert d["data"][0]["cheapest_material"] == "101002" and d["data"][0]["saving_indicative"] == 375000.0
    b = get(client, "/spend/duplicates/brands", Month=AUG, Molecule=NIVO, Item="101001")
    assert {r["material"]: r["picked"] for r in b["data"]} == {"101001": True, "101002": False, "101003": False}
    assert all(r["picked"] for r in get(client, "/spend/duplicates/brands", Month=AUG, Molecule=NIVO)["data"])
    # a manufacturer pick works the same way: ZYDUS makes the cheapest brand only
    assert [r["molecule_key"] for r in groups(client, Manufacturer="ZYDUS")["data"]] == [NIVO]
    o = get(client, "/spend/duplicates/overview", Month=AUG, Item="101001")
    assert (o["headline"]["groups"], o["headline"]["brands"], o["headline"]["saving_indicative"]) == (1, 3, 375000.0)
    assert D.NOTE_SEARCH_GROUPS in o["notes"]
    assert D.NOTE_SEARCH_GROUPS not in get(client, "/spend/duplicates/overview", Month=AUG)["notes"]


def test_a_payer_pick_over_a_month_matched_by_name_says_so(client, line_data):
    months = f"{AUG},2026-07"
    o = get(client, "/spend/duplicates/overview", Month=months, PayerGroup="GOV:cghs")
    assert any("Jul-26: HCG's sales file has no payer id" in n for n in o["notes"])
    assert not any("no payer id" in n for n in get(client, "/spend/duplicates/overview", Month=months)["notes"])
    assert not any("no payer id" in n
                   for n in get(client, "/spend/duplicates/overview", Month=AUG, PayerGroup="GOV:cghs")["notes"])
