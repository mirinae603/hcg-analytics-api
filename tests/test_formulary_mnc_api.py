"""GET /formulary/mnc and /formulary/mnc/items — HCG's MNC and immunotherapy measures — on the
revenue tests' hand-made sales_items and a hand-made MNC list."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from tests.test_formulary_api import write_regions
from tests.test_revenue_api import AUG, DR, KR, RAJKOT, data  # noqa: F401  (the fixture)

# 100001 MNC immunotherapy (rows 1, 7), 100009 Indian immunotherapy (row 6), 200001 and the
# consumable 300001 MNC non-immunotherapy (rows 3, 5); 100002 and 200003 are not on the list.
MNC = {"100001": "mnc-immuno", "100009": "indian-immuno", "200001": "mnc-other", "300001": "mnc-other"}
# Aug-26 at cost: 600 + 2000; 40; 200 + 100; not listed 150 + 0 + 0
GROUPS = {"mnc-immuno": 2600.0, "indian-immuno": 40.0, "mnc-other": 300.0, "not-listed": 150.0}
# Overall MNC products = the whole list (HCG 09-12): 2600 + 40 + 300
MEASURES = {"overall-mnc": 2940.0, "mnc-immuno": 2600.0, "indian-immuno": 40.0, "immuno-all": 2640.0,
            "mnc-other": 300.0}


@pytest.fixture()
def mnc(data):
    folder = data / "formulary"
    pd.DataFrame({"material": list(MNC), "mnc_group": list(MNC.values())}).to_parquet(
        folder / "mnc_items.parquet", index=False)
    (folder / "mnc_validation.json").write_text(json.dumps({"source_file": "LIST OF MNC.xlsx", "items": 4,
                                                           "built_at": "2026-12-02T00:00:00+00:00",
                                                           "by_group": {"mnc-immuno": 1}}))
    write_regions(data / "reference")
    return data


def get(client, path="/formulary/mnc", **params):
    r = client.get(path, params=params)
    assert r.status_code == 200, r.text
    return r.json()


def test_groups_and_measures(client, mnc):
    d = get(client, Month=AUG)
    assert {g["key"]: g["amount"] for g in d["groups"]} == GROUPS
    assert d["total"] == {"amount": 3090.0, "ip": 2890.0, "op": 200.0, "lines": 21}
    assert sum(g["amount"] for g in d["groups"]) == d["total"]["amount"]
    m = {x["key"]: x for x in d["measures"]}
    assert {k: x["amount"] for k, x in m.items()} == MEASURES
    assert list(m) == ["overall-mnc", "mnc-immuno", "indian-immuno", "immuno-all", "mnc-other"]   # HCG's order
    assert m["overall-mnc"]["label"] == "Overall MNC products"
    assert m["overall-mnc"]["groups"] == ["mnc-immuno", "indian-immuno", "mnc-other"]
    assert m["mnc-other"]["label"] == "MNC (non-immunotherapy)"
    assert not any("to_confirm" in x for x in m.values())
    assert m["immuno-all"]["share_pct"] == pytest.approx(2640 / 3090 * 100, abs=1e-4)
    assert (m["mnc-other"]["ip"], m["mnc-other"]["op"], m["mnc-other"]["items"]) == (100.0, 200.0, 2)
    assert any("HCG's whole list" in n for n in d["notes"]) and any("Consumables on the list" in n for n in d["notes"])
    assert not any("both readings" in n for n in d["notes"])


def test_a_preset_stands_for_its_groups(client, mnc):
    d = get(client, Month=AUG, Mnc="overall-mnc")
    assert d["scope"]["mnc"] == ["mnc-immuno", "indian-immuno", "mnc-other"]
    assert d["total"]["amount"] == 2940.0
    assert get(client, Month=AUG, Mnc="immuno-all,mnc-other")["total"]["amount"] == 2940.0
    m = get(client, "/formulary/meta")
    assert m["mnc_presets"] == [
        {"key": "overall-mnc", "label": "Overall MNC products", "groups": ["mnc-immuno", "indian-immuno", "mnc-other"]},
        {"key": "immuno-all", "label": "Overall immunotherapy", "groups": ["mnc-immuno", "indian-immuno"]}]
    assert d["list"]["source_file"] == "LIST OF MNC.xlsx"


def test_units_and_regions_add_up(client, mnc):
    d = get(client, Month=AUG, Plant="HC05")
    units = {u["plant"]: u for u in d["by_unit"]}
    assert units[KR]["selected"] and not units[DR]["selected"]
    assert units[KR]["measures"] == {"overall-mnc": 940.0, "mnc-immuno": 600.0, "indian-immuno": 40.0,
                                     "immuno-all": 640.0, "mnc-other": 300.0}
    assert (units[KR]["total"], units[DR]["total"], units[RAJKOT]["total"]) == (1090.0, 2000.0, 0.0)
    every = get(client, Month=AUG)
    for k in MEASURES:
        assert sum(u["measures"][k] for u in every["by_unit"]) == pytest.approx(MEASURES[k])
        assert sum(r["measures"][k] for r in every["by_region"]) == pytest.approx(MEASURES[k])
    assert [(r["region"], r["total"]) for r in every["by_region"]] == [("Karnataka", 3090.0), ("Not assigned", 0.0)]


def test_filters(client, mnc):
    only = get(client, Month=AUG, Mnc="mnc-other")
    assert {g["key"]: g["amount"] for g in only["groups"]} == {"mnc-immuno": 0.0, "indian-immuno": 0.0,
                                                               "mnc-other": 300.0, "not-listed": 0.0}
    drugs = get(client, Month=AUG, Segment="onco,non-onco")
    assert {g["key"]: g["amount"] for g in drugs["groups"]}["mnc-other"] == 200.0     # the consumable is out
    gov = get(client, Month=AUG, Payer="GOV")
    assert {g["key"]: g["amount"] for g in gov["groups"]} == {"mnc-immuno": 600.0, "indian-immuno": 40.0,
                                                              "mnc-other": 0.0, "not-listed": 0.0}


def test_items_of_a_measure_add_up_to_it(client, mnc):
    d = get(client, Month=AUG)
    for m in d["measures"]:
        items = get(client, "/formulary/mnc/items", Month=AUG, Mnc=",".join(m["groups"]))
        assert items["sums"]["cost"] == pytest.approx(m["amount"]), m["key"]
    rows = get(client, "/formulary/mnc/items", Month=AUG, Mnc="mnc-other")["data"]
    assert [(r["material"], r["mnc_label"], r["formulary_status_label"], r["cost"]) for r in rows] == [
        ("200001", "MNC non-immunotherapy", "Formulary", 200.0),
        ("300001", "MNC non-immunotherapy", "No status (consumable)", 100.0)]
    assert set(rows[0]) == {"material", "material_desc", "generic_name", "manufacturer", "category", "mnc_group",
                            "mnc_label", "formulary_status", "formulary_status_label", "cost", "qty", "lines",
                            "hospitals", "share_pct"}


def test_before_the_list_is_built(client, data):
    for path in ("/formulary/mnc", "/formulary/mnc/items"):
        r = client.get(path)
        assert r.status_code == 503 and "python -m app.etl.formulary.mnc" in r.json()["detail"], path
    assert client.get("/revenue/overview", params={"Mnc": "mnc-immuno"}).status_code == 503
    assert get(client, "/revenue/meta")["mnc_groups"] == []
