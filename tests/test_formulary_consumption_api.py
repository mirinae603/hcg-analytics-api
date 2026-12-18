"""GET /formulary/consumption — IP and OP sales by HCG's formulary status, apart from
compliance — on the revenue tests' hand-made sales_items (13 rows, consumables and a drug not in
the Item Master included). Every expected number is worked out by hand from those rows."""
from __future__ import annotations

import pytest

from tests.test_formulary_api import write_regions
from tests.test_revenue_api import AUG, DR, JUL, KR, RAJKOT, data  # noqa: F401  (the fixture)

DRUG_COLUMNS = ["formulary", "non_formulary", "out_of_formulary", "not_in_master"]
# Aug-26, every unit: F 600 + 200 + 2000; NF 0 (rows 4, 8 cost nothing); OOF 150; not in master
# 40 (row 6, a drug); consumables 100 (row 5). IP: 600 + 150 + 100 + 40 + 2000; OP: 200.
AUG_TOTALS = {"formulary": 2800.0, "non_formulary": 0.0, "out_of_formulary": 150.0, "not_in_master": 40.0,
              "consumables": 100.0, "drugs": 2990.0, "total": 3090.0, "lines": 21}


def get(client, **params):
    r = client.get("/formulary/consumption", params=params)
    assert r.status_code == 200, r.text
    return r.json()


def keys(x) -> set:
    """Every key of a JSON answer, at any depth."""
    if isinstance(x, dict):
        return set(x) | {k for v in x.values() for k in keys(v)}
    if isinstance(x, list):
        return {k for v in x for k in keys(v)}
    return set()


def parts(b: dict) -> dict:
    return {k: b[k] for k in b if k not in ("ip", "op")}


def test_headline_ip_and_op(client, data):
    d = get(client, Month=AUG)
    assert [c["key"] for c in d["columns"]] == DRUG_COLUMNS + ["consumables"]
    assert [c["label"] for c in d["columns"]] == ["Formulary", "Non-formulary", "Out of formulary", "Not in master",
                                                  "Consumables"]
    h = d["headline"]
    assert parts(h) == AUG_TOTALS
    assert (h["ip"]["total"], h["op"]["total"]) == (2890.0, 200.0)
    assert h["ip"]["consumables"] == 100.0 and h["op"]["formulary"] == 200.0
    # no compliance figure anywhere on this tab
    assert not any("compliance" in k for k in keys(d))


def test_every_table_adds_up_to_the_headline(client, data):
    write_regions(data / "reference")
    d = get(client, Month=AUG)
    h = d["headline"]
    for table in ("by_segment", "by_unit", "by_region", "by_payer"):
        rows = d[table]
        for k in [c["key"] for c in d["columns"]] + ["total", "lines"]:
            assert sum(r[k] for r in rows) == pytest.approx(h[k]), (table, k)
        for r in rows:
            assert r["ip"]["total"] + r["op"]["total"] == pytest.approx(r["total"]), table
            assert sum(r[c["key"]] for c in d["columns"]) == pytest.approx(r["total"]), table
    assert [(r["region"], r["units"], r["total"]) for r in d["by_region"]] == [
        ("Karnataka", [KR, DR], 3090.0), ("Not assigned", [RAJKOT], 0.0)]
    assert [(r["payer"], r["label"], r["total"]) for r in d["by_payer"]] == [
        ("CASH", "Cash", 2450.0), ("CASH(TPA)", "Insurance (TPA)", 0.0), ("GOV", "GOV", 640.0)]
    seg = {r["key"]: r for r in d["by_segment"]}
    assert (seg["onco"]["formulary"], seg["onco"]["out_of_formulary"], seg["onco"]["not_in_master"]) == \
        (2600.0, 150.0, 40.0)
    assert seg["consumables"]["consumables"] == 100.0 and seg["consumables"]["drugs"] == 0.0


def test_drug_parts_agree_with_the_overviews_consumption_table(client, data):
    months = f"{JUL},{AUG}"
    seg = {r["key"]: r for r in get(client, Month=months, Type="IP")["by_segment"]}
    r = client.get("/formulary/overview", params={"Month": months, "Type": "IP"})
    rows = {x["segment"]: x for x in r.json()["consumption"]["rows"]}
    for key in ("onco", "non-onco"):
        for part in ("formulary", "out_of_formulary", "non_formulary"):
            assert seg[key][part] == rows[key][part], (key, part)


def test_units_ranking_marks_the_units_picked(client, data):
    d = get(client, Month=AUG, Plant="HC05")
    assert parts(d["headline"])["total"] == 1090.0                # KR: 600 + 150 + 200 + 0 + 100 + 40
    assert [(u["plant"], u["selected"], u["total"]) for u in d["by_unit"]] == [
        (DR, False, 2000.0), (KR, True, 1090.0), (RAJKOT, False, 0.0)]
    assert d["by_unit"][0]["share_pct"] == pytest.approx(2000 / 3090 * 100, abs=1e-4)
    assert any("units picked are marked" in n for n in d["notes"])


def test_an_edited_region_file_reaches_the_cached_answers(client, data):
    # the RUNBOOK's promise: editing plant_region.csv needs no restart, so the result caches
    # (formulary's, which the consumption, MNC and revenue views build on) key on the file
    ref = data / "reference"
    write_regions(ref)
    assert get(client, Month=AUG, Region="Karnataka")["headline"]["total"] == 3090.0
    (ref / "plant_region.csv").write_text("plant,region,source,note\nHC05,Karnataka,test,\nHC06,AP,test edited,\n")
    assert get(client, Month=AUG, Region="Karnataka")["headline"]["total"] == 1090.0     # KR only
    meta = client.get("/revenue/meta").json()
    assert {r["key"]: r["units"] for r in meta["regions"]} == {"AP": [DR], "Karnataka": [KR],
                                                                "Not assigned": [RAJKOT]}


def test_a_status_leaves_the_consumables_out(client, data):
    d = get(client, Month=AUG, Status="formulary,out-of-formulary")
    assert [c["key"] for c in d["columns"]] == ["formulary", "out_of_formulary"]
    assert parts(d["headline"]) == {"formulary": 2800.0, "out_of_formulary": 150.0, "drugs": 2950.0,
                                    "total": 2950.0, "lines": 14}
    assert [r["key"] for r in d["by_segment"]] == ["onco", "non-onco"]
    assert any("consumables have no formulary status" in n for n in d["notes"])
    assert d["scope"]["statuses"] == ["formulary", "out-of-formulary"]


def test_naming_every_status_still_leaves_the_consumables_out(client, data):
    # more statuses never bring consumables back: three (every one the data holds) and all four
    # give the drug lines only, unlike no Status at all
    three = get(client, Month=AUG, Status="formulary,non-formulary,out-of-formulary")
    four = get(client, Month=AUG, Status="formulary,non-formulary,out-of-formulary,not-in-master")
    assert three["headline"]["total"] == 2950.0 and four["headline"]["total"] == AUG_TOTALS["drugs"]
    assert "consumables" not in [c["key"] for c in four["columns"]]
    assert four["scope"]["statuses"] == ["formulary", "non-formulary", "out-of-formulary", "not-in-master"]


def test_segment_consumables_and_units_sold(client, data):
    c = get(client, Month=AUG, Segment="consumables")
    assert [x["key"] for x in c["columns"]] == ["consumables"]
    assert parts(c["headline"]) == {"consumables": 100.0, "drugs": 0.0, "total": 100.0, "lines": 4}
    q = get(client, Month=AUG, Basis="qty")
    assert q["headline"]["formulary"] == 60.0                    # 10 + 30 + 20 units
    assert q["notes"][0].startswith("Consumption = IP and OP pharmacy sales in units sold")
    assert get(client, Month=f"{JUL},{AUG}", Segment="onco,non-onco")["scope"]["segments"] == ["onco", "non-onco"]
    assert client.get("/formulary/consumption", params={"Segment": "bones"}).status_code == 400


def test_mnc_filter_needs_the_list(client, data):
    r = client.get("/formulary/consumption", params={"Mnc": "mnc-immuno"})
    assert r.status_code == 503 and "app.etl.formulary.mnc" in r.json()["detail"]
