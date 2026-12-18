"""The v8 views on the COMMITTED tables (Aug-26, every unit, at cost): consumption by formulary
status, HCG's MNC measures, regions and the financial year. Figures are pinned in rupees
(within 0.5, as the other goldens), worked out from sales_items.parquet and HCG's MNC list
(codes only). Skipped when the tables have not been built.

Overall immunotherapy is 25.51 Cr (₹25,51,43,443.66); the 25.52 Cr of the 01-12 report was
the sum of the two rounded parts (17.99 + 7.53)."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException

from app.api import formulary as F
from app.api import formulary_consumption as FC
from app.api import purchase_insights as PI
from app.core.config import settings

DATA = Path(settings.FORMULARY_DATA_DIR)
pytestmark = pytest.mark.skipif(
    not (DATA / "sales_items.parquet").exists() or not (DATA / "mnc_items.parquet").exists(),
    reason="sales_items or the MNC list has not been built")
AUG = "2026-08"
RUPEE = 0.5


def near(value):
    return pytest.approx(value, abs=RUPEE)


def test_consumption_by_formulary_status():
    d = FC.formulary_consumption(Month=AUG)
    h = d["headline"]
    assert (h["formulary"], h["out_of_formulary"], h["non_formulary"], h["consumables"]) == (
        near(423_943_884.36), near(10_626_696.98), near(29_088_312.40), near(92_989_638.66))
    assert h["total"] == near(556_648_532.40)
    assert (h["ip"]["total"], h["op"]["total"]) == (near(507_635_691.21), near(49_012_841.19))
    seg = {r["key"]: r for r in d["by_segment"]}
    assert (seg["onco"]["formulary"], seg["onco"]["out_of_formulary"], seg["onco"]["non_formulary"]) == (
        near(362_012_083.82), near(1_455_419.41), near(13_232_064.72))
    assert (seg["non-onco"]["formulary"], seg["non-onco"]["out_of_formulary"], seg["non-onco"]["non_formulary"]) == (
        near(61_931_800.54), near(9_171_277.57), near(15_856_247.68))
    regions = {r["region"]: r for r in d["by_region"]}
    assert sum(r["total"] for r in d["by_region"]) == near(h["total"])
    assert regions["Not assigned"]["units"] == ["HO02"] and regions["Not assigned"]["total"] == near(171.77)


def test_mnc_measures():
    d = FC.formulary_mnc(Month=AUG)
    m = {x["key"]: x["amount"] for x in d["measures"]}
    # HCG 09-12: "overall is 100; within that split" — Overall MNC products is the whole list
    assert m == {"overall-mnc": near(324_465_256.98), "mnc-immuno": near(179_878_040.89),
                 "indian-immuno": near(75_265_402.77), "immuno-all": near(255_143_443.66),
                 "mnc-other": near(69_321_813.32)}
    assert m["overall-mnc"] == near(m["mnc-immuno"] + m["indian-immuno"] + m["mnc-other"])
    assert [x["key"] for x in d["measures"]] == ["overall-mnc", "mnc-immuno", "indian-immuno", "immuno-all",
                                                 "mnc-other"]
    # Mnc= takes the preset and expands it to its groups
    preset = FC.formulary_mnc(Month=AUG, Mnc="overall-mnc")
    assert preset["scope"]["mnc"] == ["mnc-immuno", "indian-immuno", "mnc-other"]
    assert preset["total"]["amount"] == near(324_465_256.98)
    g = {x["key"]: x["amount"] for x in d["groups"]}
    assert g["not-listed"] == near(232_183_275.42)
    assert sum(g.values()) == near(556_648_532.40)
    for month, immuno, indian, other in (("2026-06", 196_101_557.95, 69_646_747.20, 61_421_498.96),
                                         ("2026-07", 201_815_421.81, 75_174_811.43, 67_109_890.87)):
        g = {x["key"]: x["amount"] for x in FC.formulary_mnc(Month=month)["groups"]}
        assert (g["mnc-immuno"], g["indian-immuno"], g["mnc-other"]) == (near(immuno), near(indian), near(other))


def test_compliance_never_moves_with_status():
    plain = F.formulary_overview(Month=AUG)["headline"]
    assert plain["pooled_pct"] == pytest.approx(97.5547, abs=1e-4)
    assert F.formulary_overview(Month=AUG, Status="out-of-formulary")["headline"] == plain
    karnataka = F.formulary_overview(Month=AUG, Region="Karnataka")["headline"]
    assert F.formulary_overview(Month=AUG, Region="Karnataka", Status="formulary")["headline"] == karnataka


def test_financial_years():
    assert F.formulary_overview(FY="2026-27")["scope"]["months"] == ["2026-06", "2026-07", "2026-08"]
    with pytest.raises(HTTPException) as e:
        F.formulary_overview(FY="2025-26")
    assert e.value.status_code == 400
    prices = PI.spend_prices_overview(FY="2025-26")
    assert prices["scope"]["months"] == ["2025-12", "2026-01", "2026-02", "2026-03"]
