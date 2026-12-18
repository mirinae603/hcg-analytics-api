# tests/test_spend_golden.py — HCG's own KR Aug-26 spend figures, and the dashboard's, on the real tables.
#
# HCG KR, Bangalore (SAP HC05) is the hospital of HCG's Spend Margin Loss email. HCG's figures
# below are the email's / 'HC05 KR Spend Analysis August 26.xlsb' Summary rows 8-14: the whole
# scheme list, its Attis and J&J & Covidien -> Healthium slices, and the cash & TPA margin loss,
# at FY 2026-27 list prices. HCG made them with its payer NAMES (its earlier method); the build
# recomputes them that way in spend_validation.json's hcg_method block, which must equal the email
# to the paisa. The dashboard (the API) assigns payers by payer id (HCG, 09-12), so its KR figures
# move: they are pinned separately, each with the name-method figure it replaced and why.
#
# Runs only once `python -m app.etl.spend` has published the tables into
# settings.SPEND_DATA_DIR and Aug-26 is among them.
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from app.core.config import settings

_SWITCH = Path(settings.SPEND_DATA_DIR) / "scheme_switch.parquet"
_VALIDATION = Path(settings.SPEND_DATA_DIR) / "spend_validation.json"
pytestmark = pytest.mark.skipif(not _SWITCH.exists(),
                                reason="spend tables not built — run python -m app.etl.spend")

MONTH = "2026-08"
# HCG's email (name method): used, suggested / with Attis, saving missed, %
HCG_ATTIS = (59_689.63, 28_659.61, 31_030.01, 51.99)
HCG_SCHEME = (999_434.25, 634_103.24, 365_331.00, 36.55)
HCG_HEALTHIUM = (79_074.59, 30_611.27, 48_463.32, 61.29)       # J&J & Covidien -> Healthium
# Cash & TPA: actual margin, potential margin, margin loss, loss % of potential, MRP uplift
HCG_CASH = (10_446_684.32, 18_255_008.42, 7_808_324.11, 42.77, 7_847_025.84)

# The dashboard (payer id method, 09-12). KR's credit lines now take the bucket of their payer id in
# HCG's Nov-2026 payer master: CGHS and other ids HCG's WS column called CASH(TPA) are GOV there,
# so KR's scheme figures grow and its cash & TPA ones shrink; KR's 18 insurer ids are not in the
# master (Not in payer master), which leaves the cash & TPA figures too.
ATTIS = (60_823.10, 29_699.07, 31_124.03, 51.17)               # id method 09-12: was HCG_ATTIS (name method)
SCHEME = (1_757_245.22, 1_059_252.99, 697_992.23, 39.72)       # id method 09-12: was HCG_SCHEME (name method)
HEALTHIUM = (255_505.37, 107_805.03, 147_700.34, 57.81)        # id method 09-12: was HCG_HEALTHIUM (name method)
CASH = (8_255_410.07, 14_400_427.35, 6_145_017.27, 42.67, 5_107_818.31)   # id method 09-12: was HCG_CASH
_CASH_TABLE = Path(settings.SPEND_DATA_DIR) / "cash_switch.parquet"


@pytest.fixture()
def built():
    if MONTH not in set(pd.read_parquet(_SWITCH, columns=["period"])["period"].astype(str)):
        pytest.skip(f"not built: {MONTH}")


def _hcg_method() -> dict:
    return json.loads(_VALIDATION.read_text())["months"][MONTH]["hcg_method"]["kr"]


def _saving(got: dict, want: tuple, pct_key: str = "saving_pct") -> None:
    assert got["used_value"] == pytest.approx(want[0], abs=0.5)
    assert got["suggested_value"] == pytest.approx(want[1], abs=0.5)
    assert got["saving_missed"] == pytest.approx(want[2], abs=0.5)
    assert got[pct_key] == pytest.approx(want[3], abs=0.01)


def _cash(got: dict, want: tuple) -> None:
    actual, potential, loss, pct, uplift = want
    assert got["actual_margin"] == pytest.approx(actual, abs=0.5)
    assert got["potential_margin"] == pytest.approx(potential, abs=0.5)
    assert got["margin_loss"] == pytest.approx(loss, abs=0.5)
    assert got["loss_pct"] == pytest.approx(pct, abs=0.01)
    assert got["topline_increase"] == pytest.approx(uplift, abs=0.5)


def test_hcgs_own_kr_figures_on_its_name_method(built):
    hm = _hcg_method()
    _saving(hm["attis"], HCG_ATTIS)
    _saving(hm["scheme"], HCG_SCHEME)
    _saving(hm["healthium"], HCG_HEALTHIUM)
    _cash(hm["cash"], HCG_CASH)


def test_kr_attis_on_the_dashboard(client, built):
    for plant in ("HC05", "KABHK"):
        r = client.get("/spend/attis/overview", params={"Plant": plant, "Month": MONTH})
        assert r.status_code == 200, r.text
        h = r.json()["headline"]
        _saving(h, ATTIS)
        assert h["scheme_saving_missed"] == pytest.approx(SCHEME[2], abs=0.5), plant


def test_kr_attis_items_add_up_to_the_headline(client, built):
    r = client.get("/spend/attis/items", params={"Plant": "HC05", "Month": MONTH, "page_size": 500})
    assert r.status_code == 200, r.text
    rows = r.json()["data"]
    assert sum(x["saving_missed"] for x in rows) == pytest.approx(ATTIS[2], abs=0.5)
    assert all(x["used_price"] > x["suggested_price"] for x in rows)


def test_kr_scheme_and_healthium_on_the_dashboard(client, built):
    if "scheme_group" not in pd.read_parquet(_SWITCH).columns:
        pytest.skip("scheme tables built before Task 3 — rebuild with python -m app.etl.spend")
    r = client.get("/spend/scheme/overview", params={"Plant": "HC05", "Month": MONTH})
    assert r.status_code == 200, r.text
    d = r.json()
    _saving(d["headline"], SCHEME)
    _saving(d["groups"]["healthium"], HEALTHIUM)
    assert d["groups"]["attis"]["saving_missed"] == pytest.approx(ATTIS[2], abs=0.5)


def test_kr_cash_and_tpa_margin_loss_on_the_dashboard(client, built):
    if not _CASH_TABLE.exists():
        pytest.skip("cash & TPA tables not built — rebuild with python -m app.etl.spend")
    r = client.get("/spend/cash/overview", params={"Plant": "HC05", "Month": MONTH})
    assert r.status_code == 200, r.text
    _cash(r.json()["headline"], CASH)
