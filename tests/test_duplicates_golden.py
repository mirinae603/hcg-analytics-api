"""Duplicate molecules on the COMMITTED tables (Aug-26, every unit): the clinically obvious groups,
pinned in rupees (within 0.5) as the 09-12 rebuild made them. The measurement's SAP-strength key
(1,156 groups, 472.6 L at the 5% floor) and this build's description key differ by design (the
Prices view's product key). Review fixes 09-12: the saving is summed per hospital x material (a
hospital that paid more than the network for the cheapest brand saves too), and a sales strength
of '0' is no strength. Skipped when the tables have not been built."""
from __future__ import annotations

from pathlib import Path

import pytest
from starlette.requests import Request

from app.api import duplicates as D
from app.core.config import settings

DATA = Path(settings.FORMULARY_DATA_DIR)
pytestmark = pytest.mark.skipif(not (DATA / "formulary_products.parquet").exists(),
                                reason="formulary_products has not been built")
AUG = "2026-08"


def req(**params) -> Request:
    q = "&".join(f"{k}={v}" for k, v in params.items()).encode()
    return Request({"type": "http", "query_string": q, "headers": []})


def groups() -> dict:
    d = D.spend_duplicates_groups(req(page_size=5000), Month=AUG)
    return {r["molecule_key"]: r for r in d["data"]}


def brands(key: str) -> dict:
    d = D.spend_duplicates_brands(req(page_size=50), Molecule=key, Month=AUG)
    return {r["material_desc"]: r for r in d["data"]}


def test_nivolumab_100mg():
    g = groups()["NIVOLUMAB|100MG|INJ|"]
    assert g["brands"] == 2 and g["cheapest_desc"].startswith("TISHTHA")
    assert g["cheapest_cost_per_unit"] == pytest.approx(25_835.18, abs=0.01)
    # hospital x material grain 09-12: was 7,966,153.85 (per material); OPDYTA saves 7,966,153.85,
    # TISHTHA bought above its network cost per unit at some hospitals 84,545.27
    assert g["saving_indicative"] == pytest.approx(8_050_699.12, abs=0.5)
    assert {b.split()[0] for b in brands("NIVOLUMAB|100MG|INJ|")} == {"OPDYTA", "TISHTHA"}


def test_a_brand_pick_keeps_its_whole_group():
    """Item= the dear brand (OPDYTA 101158) still lists NIVOLUMAB 100MG with its cheapest and saving."""
    d = D.spend_duplicates_groups(req(page_size=50), Month=AUG, Item="101158")["data"]
    assert [r["molecule_key"] for r in d] == ["NIVOLUMAB|100MG|INJ|"]
    assert d[0]["cheapest_desc"].startswith("TISHTHA") and d[0]["saving_indicative"] == pytest.approx(8_050_699.12, abs=0.5)
    b = D.spend_duplicates_brands(req(page_size=50), Molecule="NIVOLUMAB|100MG|INJ|", Month=AUG, Item="101158")["data"]
    assert {r["material"]: r["picked"] for r in b} == {"101158": True, "102953": False}


@pytest.mark.parametrize("key", ["NIVOLUMAB|100MG|INJ|", "CARBOPLATIN|150MG|INJ|", "MEROPENEM|1000MG|INJ|"])
def test_the_hospitals_add_up_to_the_group(key):
    u = D.spend_duplicates_units(req(page_size=1), Molecule=key, Month=AUG)
    assert u["sums"]["saving_indicative"] == pytest.approx(groups()[key]["saving_indicative"], abs=0.05)


def test_no_group_is_keyed_on_a_zero_strength():
    assert not [k for k in groups() if k.split("|")[1] == "0"]


def test_a_single_brand_is_not_a_group():
    assert "PEMBROLIZUMAB|100MG|INJ|" not in groups()


def test_trastuzumab_440mg_cheapest_and_the_floor():
    b = brands("TRASTUZUMAB|440MG|INJ|")
    cheapest = next(k for k, r in b.items() if r["cheapest"])
    assert cheapest.startswith("TRASTUREL")
    assert any(k.startswith("ELEFTHA") and r["below_floor"] for k, r in b.items())


def test_paclitaxel_100mg_injection():
    g = groups()["PACLITAXEL|100MG|INJ|"]
    assert g["cheapest_desc"].startswith("ATPACLI") and g["cheapest_cost_per_unit"] == pytest.approx(942.0, abs=0.5)


def test_the_headline():
    h = D.spend_duplicates_overview(Month=AUG)["headline"]
    # review fixes 09-12: was (1090, 3166), 48,020,425.70 and 10,977,635.17 — 42 products keyed on a
    # sales strength '0' are no longer compared, and the saving is per hospital x material
    assert (h["groups"], h["products"]) == (1088, 3124)
    assert h["saving_indicative"] == pytest.approx(49_018_491.25, abs=0.5)
    assert h["not_compared_cost"] == pytest.approx(11_221_170.96, abs=0.5)
