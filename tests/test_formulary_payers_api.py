# tests/test_formulary_payers_api.py — the payer drill-down (GET /formulary/payers, the overview's
# by_payer groups), the payer group filter on the formulary page, the items' compliance block and
# the meta's payer and MNC options. On the tiny dataset of tests/line_fixtures.py.
from __future__ import annotations

import pytest

from tests.line_fixtures import AUG, JUL, get, line_data  # noqa: F401 (line_data: fixture)


def payers(client, **params):
    return get(client, "/formulary/payers", **{"Month": AUG, **params})


def test_payer_level_rows_name_each_payer_and_how_it_was_found(client, line_data):
    d = payers(client)
    rows = {(r["plant"], r["payer_id"] or r["payer_name"]): r for r in d["data"]}
    assert d["total"] == 8 and d["level"] == "payer"
    cash = rows[("HC06", "Cash")]
    assert (cash["payer_bucket"], cash["payer_group"], cash["payer_id"], cash["match"]) == ("CASH", "Cash", None, "cash")
    unknown = rows[("HC06", "9999")]
    assert (unknown["payer_name"], unknown["match_label"], unknown["payer_group_key"]) == (
        "NEW INSURER LTD", "Payer id not in the master at this unit", "NOT IN PAYER MASTER:not-in-master")
    cghs = rows[("HC05", "1003")]
    # CGHS at KR: 101001 100,000 (formulary) and the syringe 40 (consumable)
    assert (cghs["amount"], cghs["drugs"], cghs["consumables"], cghs["formulary"], cghs["pooled_pct"]) == \
        (100040.0, 100000.0, 40.0, 100000.0, 100.0)
    assert d["sums"]["amount"] == pytest.approx(609270.0) and d["sums"]["lines"] == 9
    assert [r["amount"] for r in d["data"]] == sorted((r["amount"] for r in d["data"]), reverse=True)


def test_group_level_rows_count_their_payers(client, line_data):
    d = payers(client, Level="group")
    rows = {r["payer_group_key"]: r for r in d["data"]}
    assert set(rows) == {"CASH:cash", "CASH(TPA):insurance-tpa", "CASH(TPA):corporate-psu", "GOV:cghs", "GOV:echs",
                         "GOV:corporate-psu", "NOT IN PAYER MASTER:not-in-master"}
    assert rows["CASH:cash"]["payers"] == 2                  # a cash row per unit
    assert rows["GOV:cghs"]["amount"] == 100040.0 and "plant" not in rows["GOV:cghs"]
    # out of formulary 80 against no formulary spend: 0%
    assert rows["CASH(TPA):corporate-psu"]["pooled_pct"] == 0.0


def test_the_bucket_drill_and_the_search_box(client, line_data):
    d = payers(client, Bucket="not-in-payer-master")
    assert [(r["plant"], r["payer_id"]) for r in d["data"]] == [("HC06", "9999")]
    s = payers(client, global_filter="psu")
    assert sorted(r["payer_name"] for r in s["data"]) == ["A PSU LTD", "B PSU LTD"]
    assert client.get("/formulary/payers", params={"Bucket": "GOV,CASH"}).status_code == 400
    assert client.get("/formulary/payers", params={"Payer": "CASH", "Bucket": "GOV"}).status_code == 400
    assert client.get("/formulary/payers", params={"Level": "unit"}).status_code == 400


def test_payers_add_up_to_the_overviews_by_payer(client, line_data):
    ov = get(client, "/formulary/overview", Month=AUG)
    rows = {r["payer"]: r for r in ov["by_payer"]["rows"]}
    assert list(rows) == ["CASH", "CASH(TPA)", "GOV", "NOT IN PAYER MASTER", "ALL"]
    g = payers(client, Level="group")
    for b in ("CASH", "CASH(TPA)", "GOV", "NOT IN PAYER MASTER"):
        assert sum(r["amount"] for r in g["data"] if r["payer_bucket"] == b) == pytest.approx(rows[b]["total"])
    gov = rows["GOV"]["groups"]
    assert [x["label"] for x in gov] == ["CGHS", "Corporate PSU", "ECHS"]
    assert sum(x["total"] for x in gov) == pytest.approx(rows["GOV"]["total"])
    assert rows["CASH"]["groups"] == [] and rows["NOT IN PAYER MASTER"]["groups"] == []


def test_a_month_matched_by_name_is_said(client, line_data):
    d = payers(client, Month="ALL")
    assert any(n.startswith("Jul-26: HCG's sales file has no payer id") for n in d["notes"])
    assert not any("no payer id" in n for n in payers(client)["notes"])
    jul = payers(client, Month=JUL, Bucket="GOV")
    assert [(r["payer_group"], r["payer_name"], r["match"]) for r in jul["data"]] == [
        ("Group not available (no payer id)", "ECHS", "name_master")]


def test_search_and_status_are_named_not_applied(client, line_data):
    d = payers(client, Item="101001", Status="formulary")
    assert {n["filter"] for n in d["not_applied"]} == {"Item", "Status"}
    assert d["total"] == 8


def test_the_payer_group_narrows_the_overview_per_bucket(client, line_data):
    # TPA whole (lines 3 and 7) + GOV narrowed to CGHS (lines 1 and 8): drugs A 175,000, B 80
    d = get(client, "/formulary/overview", Month=AUG, Payer="CASH(TPA),GOV", PayerGroup="GOV:cghs")
    h = d["headline"]
    assert (h["formulary"], h["out_of_formulary"]) == (175000.0, 80.0)
    assert d["scope"]["payer_groups"] == ["GOV:cghs"]
    # the scheme views take the GOV groups: restricted brands to CGHS = line 1
    assert d["scheme"]["restricted"]["cost"] == 100000.0
    other = get(client, "/formulary/overview", Month=AUG, PayerGroup="CASH(TPA):insurance-tpa")
    assert other["scheme"]["restricted"]["cost"] == 134000.0           # every GOV line: 100,000 + 25,000 + 9,000
    assert [n["filter"] for n in other["scope"]["not_applied"]] == ["PayerGroup"]
    assert client.get("/formulary/overview", params={"Payer": "CASH", "PayerGroup": "GOV:cghs"}).status_code == 400


def test_items_carry_the_compliance_of_the_items_listed(client, line_data):
    d = get(client, "/formulary/items", Month=AUG, Generic="paracetamol", Status="ALL")
    assert sorted(r["material"] for r in d["data"]) == ["201001", "201002"]
    assert d["compliance"]["formulary"] == 0.0 and d["compliance"]["out_of_formulary"] == 80.0
    assert d["compliance"]["pooled_pct"] == 0.0 and d["compliance"]["basis"] == "value"
    # whatever the status listed (here out of formulary only), the same compliance
    oof = get(client, "/formulary/items", Month=AUG, Generic="paracetamol")
    assert oof["compliance"] == d["compliance"] and [r["material"] for r in oof["data"]] == ["201002"]
    chips = get(client, "/formulary/items", Month=AUG, Item="201002", facets=1)["scope"]
    assert {"param": "Item", "label": "Item", "value": "201002", "value_label": "CROCIN 500MG TAB",
            "token": "201002"} in chips


def test_the_overview_and_doctors_name_the_search_not_applied(client, line_data):
    for path in ("/formulary/overview", "/formulary/doctors"):
        r = client.get(path, params={"Month": AUG, "Manufacturer": "MSD"})
        assert r.status_code == 200
        na = r.json()["scope"]["not_applied"] if path.endswith("overview") else r.json()["not_applied"]
        assert [n["filter"] for n in na] == ["Manufacturer"]


def test_meta_offers_the_payers_and_groups_the_data_holds(client, line_data):
    m = get(client, "/formulary/meta")
    assert m["payers"] == ["CASH", "CASH(TPA)", "GOV", "NOT IN PAYER MASTER"]
    assert m["payer_options"][-1] == {"key": "NOT IN PAYER MASTER", "label": "Not in payer master"}
    assert [g["key"] for g in m["payer_groups"]][:2] == ["CASH(TPA):corporate-psu", "CASH(TPA):insurance-tpa"]
    assert m["payer_methods"] == {JUL: "name", AUG: "id"}
    assert m["mnc_presets"] == []                                      # no MNC list in this fixture
    r = get(client, "/revenue/meta")
    assert r["payer_groups"] == m["payer_groups"] and r["payers"] == m["payers"]


def test_not_in_payer_master_counts_in_neither_the_scheme_nor_cash_and_tpa(client, line_data):
    d = get(client, "/formulary/overview", Month=AUG)
    # restricted brands: GOV lines 1, 2, 9 = 134,000; CASH and TPA lines 3, 4 = 475,000; line 5 (100, a
    # payer id not in HCG's payer master) is in neither
    assert d["scheme"]["restricted"]["cost"] == 134000.0
    assert d["scheme"]["restricted_cash_tpa"]["cost"] == 475000.0
    every = {r["segment"]: r for r in d["consumption"]["rows"]}["all"]
    assert (every["restricted_scheme"], every["restricted_cash_tpa"]) == (134000.0, 475000.0)


def test_a_payer_pick_over_a_month_matched_by_name_is_said_on_items_and_mnc(client, line_data):
    months = f"{AUG},{JUL}"
    note = "Jul-26: HCG's sales file has no payer id"
    items = get(client, "/formulary/items", Month=months, PayerGroup="GOV:cghs")
    assert note in items["compliance"]["note"]
    assert note not in get(client, "/formulary/items", Month=months)["compliance"]["note"]
    import pandas as pd
    pd.DataFrame({"material": ["101001"], "mnc_group": ["mnc-immuno"]}).to_parquet(
        line_data / "formulary" / "mnc_items.parquet", index=False)
    assert any(note in n for n in get(client, "/formulary/mnc", Month=months, PayerGroup="GOV:cghs")["notes"])
    assert not any(note in n for n in get(client, "/formulary/mnc", Month=months)["notes"])
