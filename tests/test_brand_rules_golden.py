# tests/test_brand_rules_golden.py — HCG's own KR Aug-26 brand figures, through /formulary/rules, on
# the real tables.
#
# HCG's Spend Margin Loss email (KR Bangalore, Aug-26) shows three brand-rule columns per segment:
# restricted brands for scheme patients, preferred brands for scheme patients, and restricted
# brands for cash & TPA patients, each as value and as % of the segment's total consumption
# (all payers). Our formulary_summary reproduces all of them to the rupee; this pins the
# brand-rules API on top of the real tables.
#
# Runs only once `python -m app.etl.formulary` (with brand_rules.csv) has published the Task 4
# tables; otherwise skipped.
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core.config import settings

_V = Path(settings.FORMULARY_DATA_DIR) / "formulary_validation.json"


def _built() -> bool:
    try:
        v = json.loads(_V.read_text())
    except (FileNotFoundError, ValueError):
        return False
    return bool(v.get("brand_rules")) and "2026-08" in (v.get("months") or {})


pytestmark = pytest.mark.skipif(not _built(), reason="brand rules not built — run python -m app.etl.formulary --from-cache")

# measure -> (cost, lines, onco cost, onco % of onco consumption, non-onco cost, non-onco %)
# HCG's KR Aug-26 report, made with payer NAMES: the build recomputes it that way in
# formulary_validation.json's hcg_method block.
HCG_KR_AUG = {
    "restricted_scheme": (4_347_340.55, 953, 4_215_314.63, 4.58, 132_025.92, 0.94),
    "preferred_scheme": (227_385.07, 500, 169_903.61, 0.18, 57_481.46, 0.41),
    "restricted_cash_tpa": (45_192_099.74, None, 40_837_964.65, 44.39, 4_354_135.09, 30.95),
}
# The dashboard assigns payers by payer id (HCG, 09-12): KR's CGHS and other ids HCG's WS column
# called CASH(TPA) are GOV in HCG's payer master, so the scheme measures grow; those ids and KR's 18
# insurer ids not in the master (Not in payer master) leave restricted-for-cash & TPA.
KR_AUG = {
    "restricted_scheme": (6_189_300.65, 1773, 5_858_466.30, 6.37, 330_834.35, 2.35),   # id method 09-12: was HCG_KR_AUG
    "preferred_scheme": (552_163.21, 992, 294_194.47, 0.32, 257_968.74, 1.83),        # id method 09-12: was HCG_KR_AUG
    "restricted_cash_tpa": (38_497_899.39, 10581, 34_762_982.12, 37.79, 3_734_917.27, 26.55),  # id method 09-12
}


@pytest.mark.parametrize("measure", sorted(HCG_KR_AUG))
def test_hcgs_kr_aug_brand_figures_on_its_name_method(measure):
    hm = json.loads(_V.read_text())["months"]["2026-08"]["hcg_method"]["kr"]
    cost, lines, onco, onco_pct, non, non_pct = HCG_KR_AUG[measure]
    assert hm["brand_rules"][measure]["cost"] == pytest.approx(cost, abs=0.5)
    if lines is not None:
        assert hm["brand_rules"][measure]["lines"] == lines
    seg = hm["brand_rules_by_segment"]
    assert seg["onco"][measure]["cost"] == pytest.approx(onco, abs=0.5)
    assert seg["onco"][measure]["share_pct"] == pytest.approx(onco_pct, abs=0.005)
    assert seg["non-onco"][measure]["cost"] == pytest.approx(non, abs=0.5)
    assert seg["non-onco"][measure]["share_pct"] == pytest.approx(non_pct, abs=0.005)


def overview(client):
    r = client.get("/formulary/rules/overview", params={"Plant": "HC05", "Month": "2026-08"})
    assert r.status_code == 200, r.text
    return {m["measure"]: m for m in r.json()["measures"]}


@pytest.mark.parametrize("measure", sorted(KR_AUG))
def test_kr_aug_brand_figures_on_the_dashboard(client, measure):
    m = overview(client)[measure]
    cost, lines, onco, onco_pct, non, non_pct = KR_AUG[measure]
    assert m["cost"] == pytest.approx(cost, abs=0.5)
    if lines is not None:
        assert m["lines"] == lines
    assert m["onco"]["cost"] == pytest.approx(onco, abs=0.5)
    assert m["onco"]["share_pct"] == pytest.approx(onco_pct, abs=0.005)
    assert m["non_onco"]["cost"] == pytest.approx(non, abs=0.5)
    assert m["non_onco"]["share_pct"] == pytest.approx(non_pct, abs=0.005)


def test_kr_aug_per_doctor_table_adds_up_to_the_headline(client):
    for measure in ("restricted_scheme", "preferred_scheme", "oof_scheme"):
        head = overview(client)[measure]["cost"]
        r = client.get("/formulary/rules/doctors", params={"Plant": "HC05", "Month": "2026-08", "Measure": measure,
                                                           "page_size": 5000})
        assert r.status_code == 200, r.text
        assert sum(x["cost"] for x in r.json()["data"]) == pytest.approx(head, abs=1.0), measure


def test_the_task1_figure_does_not_move(client):
    r = client.get("/formulary/overview", params={"Plant": "HC05", "Month": "2026-08"})
    assert r.json()["headline"]["pooled_pct"] == pytest.approx(98.4191, abs=1e-4)
