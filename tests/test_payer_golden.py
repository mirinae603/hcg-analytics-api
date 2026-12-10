"""The payer master by payer id on the COMMITTED tables (rebuilt 09-12 on HCG's Nov-2026 payer master):
Aug-26 matched by id, Jun-26 and Jul-26 (no PAYER1ID in HCG's files) by name, unchanged. Figures pinned
in rupees (within 0.5) from the build's own report and tables; HCG's emailed figures (its name method)
are the hcg_method blocks, equal to the figures published before the id method. Skipped when the
tables have not been built."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from app.api import formulary as F
from app.api import revenue as R
from app.core.config import settings
from app.etl.formulary import classify as K

DATA, SPEND = Path(settings.FORMULARY_DATA_DIR), Path(settings.SPEND_DATA_DIR)
pytestmark = pytest.mark.skipif(not (DATA / "formulary_payers.parquet").exists(),
                                reason="formulary_payers has not been built")
AUG, JUN, JUL = "2026-08", "2026-06", "2026-07"


def near(v):
    return pytest.approx(v, abs=0.5)


def report(name="formulary_validation.json", folder=DATA) -> dict:
    return json.loads((folder / name).read_text())["months"]


def test_august_is_matched_by_payer_id_and_june_july_by_name():
    m = report()
    assert (m[JUN]["payers"]["method"], m[JUL]["payers"]["method"], m[AUG]["payers"]["method"]) == ("name", "name", "id")
    assert m[AUG]["payers"]["id_source"]["sheet"] == "IP&OP Con Raw August 26"
    assert m[AUG]["payers"]["id_source"]["rows_checked"] == 875_717


def test_august_match_rates():
    p = report()[AUG]["payers"]
    by = {k: (b["lines"], b["cost"]) for k, b in p["by_match"].items()}
    assert by == {"cash": (340_368, near(175_406_774.86)), "customer_id": (517_427, near(363_676_185.06)),
                  "no_id": (915, near(1_088_024.12)), "unknown_id": (17_007, near(16_477_548.36))}
    assert p["credit"] == {"lines": 535_349, "cost": near(381_241_757.54)}
    assert p["not_in_master_total"]["lines"] == 17_922 and p["not_in_master_total"]["cost"] == near(17_565_572.48)
    kr = next(u for u in p["by_unit"] if u["plant"] == "HC05")
    assert kr["matched_cost_pct"] == 82.39


def test_august_payer_groups():
    s = pd.read_parquet(DATA / "formulary_summary.parquet")
    g = s[s["period"] == AUG].groupby(["payer_bucket", "payer_group"])["cost"].sum()
    want = {("CASH", "Cash"): 175_406_774.86, ("CASH(TPA)", "Corporate PSU"): 49_601_268.66,
            ("CASH(TPA)", "Corporate PVT"): 9_148_731.56, ("CASH(TPA)", "Govt-Others"): 9_089_667.90,
            ("CASH(TPA)", "Insurance(Tpa)"): 88_896_440.38, ("CASH(TPA)", "International Credit"): 1_734_058.99,
            ("GOV", "CGHS"): 14_932_271.00, ("GOV", "Corporate PSU"): 20_120_280.49, ("GOV", "ECHS"): 57_832_772.00,
            ("GOV", "ESIC"): 1_044_422.65, ("GOV", "Govt Schemes"): 100_317_940.59,
            ("GOV", "Govt-Others"): 10_958_330.84, (K.NOT_IN_PAYER_MASTER, "Not in payer master"): 17_565_572.48}
    assert set(g.index) == set(want)
    for k, v in want.items():
        assert g[k] == near(v), k


def test_every_line_is_in_one_bucket_and_group_and_the_totals_do_not_move():
    s = pd.read_parquet(DATA / "formulary_summary.parquet")
    p = pd.read_parquet(DATA / "formulary_payers.parquet")
    assert s["payer_bucket"].notna().all() and s["payer_group"].notna().all()
    for period, lines, cost in ((JUN, 839_936, 553_541_011.22), (JUL, 880_441, 581_238_298.38),
                                (AUG, 875_717, 556_648_532.40)):
        for t in (s, p):
            part = t[t["period"] == period]
            assert int(part["lines"].sum()) == lines and part["cost"].sum() == near(cost), period
    # a name month's credit lines carry no group
    jun = s[(s["period"] == JUN) & (s["payer_bucket"] != K.CASH)]
    assert set(jun["payer_group"]) == {K.NO_ID_GROUP}


def test_compliance_does_not_move_with_the_payer_method():
    for month, pooled in ((JUN, 98.0105), (JUL, 97.8907), (AUG, 97.5547)):
        assert F.formulary_overview(Month=month)["headline"]["pooled_pct"] == pytest.approx(pooled, abs=1e-4)
    rows = {r["payer"]: r for r in F.formulary_overview(Month=AUG)["by_payer"]["rows"]}
    # id method 09-12: TPA was 98.4841, GOV 98.8829 (name method); CASH unchanged
    assert {k: rows[k]["compliance_pct"] for k in rows} == {
        "CASH": pytest.approx(94.7158, abs=1e-4), "CASH(TPA)": pytest.approx(98.5379, abs=1e-4),
        "GOV": pytest.approx(98.7765, abs=1e-4), K.NOT_IN_PAYER_MASTER: pytest.approx(99.3217, abs=1e-4),
        "ALL": pytest.approx(97.5547, abs=1e-4)}


def test_revenue_by_payer_in_august():
    si = R.sales_items()
    aug = si[si["period"] == AUG].groupby("payer_bucket")[["mrp", "cost"]].sum()
    # id method 09-12: TPA was MRP 27,06,07,... cost 17,32,1x,... (name method)
    assert aug.loc["CASH(TPA)", "cost"] == near(158_470_167.49)
    assert aug.loc["GOV", "cost"] == near(205_206_017.57)
    assert aug.loc[K.NOT_IN_PAYER_MASTER, "cost"] == near(17_565_572.48)


def test_both_agreements_with_hcgs_payer_column():
    ag = report()[AUG]["agreement"]
    assert ag["payer"]["cost_pct"] == pytest.approx(92.6878, abs=1e-4)
    assert ag["payer_name_method"]["cost_pct"] == 100.0 and ag["payer_name_method"]["lines_pct"] == 100.0


def test_the_spend_figures_move_and_hcgs_own_stay_in_hcg_method():
    sv = report("spend_validation.json", SPEND)
    # id method 09-12: Aug scheme saving missed was 60,97,509.14, cash & TPA margin missed 2,47,98,061.02
    assert sv[AUG]["scheme"]["saving_missed"] == near(6_358_565.24)
    assert sv[AUG]["cash"]["margin_loss"] == near(23_180_524.92)
    assert sv[AUG]["hcg_method"]["scheme"]["saving_missed"] == near(6_097_509.14)
    assert sv[AUG]["hcg_method"]["cash"]["margin_loss"] == near(24_798_061.02)
    assert sv[AUG]["not_in_payer_master"] == {"lines": 17_922, "cost": near(17_565_572.48)}
    for month, saving, loss in ((JUN, 6_164_843.16, 23_623_198.57), (JUL, 6_823_168.71, 25_989_914.79)):
        assert sv[month]["scheme"]["saving_missed"] == near(saving) == sv[month]["hcg_method"]["scheme"]["saving_missed"]
        assert sv[month]["cash"]["margin_loss"] == near(loss) == sv[month]["hcg_method"]["cash"]["margin_loss"]


def test_the_three_category_choices_were_used():
    used = {c["customer_id"]: (c["bucket"], c["lines"]) for c in report()[AUG]["payers"]["category_choices_used"]}
    assert used == {"69866": ("CASH(TPA)", 21), "14834": ("GOV", 397), "33260": ("CASH(TPA)", 346)}


def test_no_published_payer_name_holds_a_person():
    p = pd.read_parquet(DATA / "formulary_payers.parquet")
    names = p["payer_name"].dropna().map(K.norm_text)
    assert not names.str.contains(K.PERSON_TITLE_RE).any()
