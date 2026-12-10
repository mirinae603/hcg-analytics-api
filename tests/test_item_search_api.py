# tests/test_item_search_api.py — GET /search/options, the item / manufacturer / molecule chips'
# server-side search, on the tiny dataset of tests/line_fixtures.py.
from __future__ import annotations

import pandas as pd
import pytest

from app.api import item_search
from tests.line_fixtures import get, line_data  # noqa: F401 (line_data: fixture)


def keys(d):
    return [o["key"] for o in d["options"]]


def test_each_field_with_its_hint(client, line_data):
    d = get(client, "/search/options", Field="item", q="opdyta")
    assert d["options"] == [{"key": "101001", "label": "OPDYTA 100MG INJ VIAL", "hint": "BRISTOL MYERS · NIVOLUMAB"}]
    m = get(client, "/search/options", Field="manufacturer", q="maker")
    assert keys(m) == ["MAKER, THREE", "MAKER FOUR", "MAKER SIX"] and m["options"][0]["hint"] == "1 item"
    g = get(client, "/search/options", Field="generic", q="nivo")
    assert g["options"] == [{"key": "NIVOLUMAB", "label": "NIVOLUMAB", "hint": "3 brands · 3 manufacturers"}]


def test_ranking_exact_then_prefix_then_word_then_contains_then_cost(client, line_data):
    # 'PARA' is the start of PARACETAMOL (prefix) and a word start nowhere else
    assert keys(get(client, "/search/options", Field="generic", q="para")) == ["PARACETAMOL"]
    # 'MAKER' begins all three makers: equal matches by cost (FOUR 80, THREE 110, SIX 40)
    assert keys(get(client, "/search/options", Field="manufacturer", q="MAKER")) == [
        "MAKER, THREE", "MAKER FOUR", "MAKER SIX"]
    # a code's start finds the item; '500MG' is a word inside two descriptions (cost: CROCIN 80, PARA 110)
    assert keys(get(client, "/search/options", Field="item", q="1010")) == ["101001", "101002", "101004", "101003"]
    assert keys(get(client, "/search/options", Field="item", q="500mg")) == ["201001", "201002"]
    # an item's manufacturer or molecule ranks after its own name: 'nivo' begins NIVOMAB's description,
    # then the other two nivolumab brands (by their generic) by cost
    assert keys(get(client, "/search/options", Field="item", q="nivo")) == ["101003", "101001", "101002"]
    assert keys(get(client, "/search/options", Field="item", q="zydus")) == ["101002"]


def test_a_short_query_lists_the_biggest_by_cost(client, line_data):
    d = get(client, "/search/options", Field="item", q="o", limit=3)
    assert keys(d) == ["101001", "101002", "101004"] and d["total"] == 7 and d["limit"] == 3


def test_keys_return_labels_in_order_and_drop_unknowns(client, line_data):
    d = get(client, "/search/options", Field="item", Keys="201002,999999,101001")
    assert [(o["key"], o["label"]) for o in d["options"]] == [("201002", "CROCIN 500MG TAB"),
                                                             ("101001", "OPDYTA 100MG INJ VIAL")]
    n = get(client, "/search/options", Field="manufacturer", Keys="maker, three|ZYDUS")
    assert keys(n) == ["MAKER, THREE", "ZYDUS"]


def test_source_and_limit_bounds(client, line_data):
    assert get(client, "/search/options", Field="item", Source="purchase")["total"] == 0   # no purchase table
    assert get(client, "/search/options", Field="item", limit=500)["limit"] == item_search.SEARCH_MAX_LIMIT
    for params in ({"Field": "brand"}, {"Field": "item", "Source": "grn"}, {}):
        assert client.get("/search/options", params=params).status_code == 400


def test_purchases_join_the_catalog(client, line_data):
    (line_data / "purchase").mkdir()
    pd.DataFrame([{"period": "2026-08", "material": "209999", "material_desc": "PANTO 40MG TAB",
                   "manufacturer": "MAKER NINE", "minor_group": "PANTOPRAZOLE", "value": 5.0}]
                 ).to_parquet(line_data / "purchase" / "purchase_prices.parquet", index=False)
    d = get(client, "/search/options", Field="item", q="panto")
    assert keys(d) == ["209999"]
    assert keys(get(client, "/search/options", Field="item", q="panto", Source="sales")) == []


def test_no_catalog_name_holds_the_list_separator(line_data):
    cat = item_search.catalog()
    assert not any(item_search.NAME_LIST_SEP in n for n in [*cat.manufacturers.values(), *cat.generics.values()])


def test_a_name_holding_the_separator_stops_the_catalog(line_data):
    p = line_data / "formulary" / "sales_items.parquet"
    df = pd.read_parquet(p)
    df.loc[df["material"] == "101004", "manufacturer"] = "A|B"
    df.to_parquet(p, index=False)
    item_search.clear_caches()
    with pytest.raises(RuntimeError, match="list separator"):
        item_search.catalog()


def test_the_spend_brand_filter_still_matches_the_same_way():
    match = item_search.matches_item
    b = {"material": "101001", "material_desc": "OPDYTA 100MG INJ VIAL"}
    assert match("1010")(b) and match("opdyta inj")(b) and match(None)(b)
    assert not match("opdyta tab")(b) and not match("2010")(b)


def test_without_sales_items_the_search_is_a_503(client, line_data):
    (line_data / "formulary" / "sales_items.parquet").unlink()
    assert client.get("/search/options", params={"Field": "item"}).status_code == 503


def test_a_material_renamed_between_months_is_found_under_each_name(client, line_data):
    """TISHTHA (101002) is written NIVOLUMAB BIOSIMILAR in Jul-26 and NIVOLUMAB in Aug-26: each name
    is a choice, and a pick keeps the rows written under it (a molecule view shows the one picked)."""
    p = line_data / "formulary" / "sales_items.parquet"
    df = pd.read_parquet(p)
    df.loc[(df["material"] == "101002") & (df["period"] == "2026-07"), "generic_name"] = "NIVOLUMAB BIOSIMILAR"
    df.to_parquet(p, index=False)
    item_search.clear_caches()
    assert keys(get(client, "/search/options", Field="generic", q="biosimilar")) == ["NIVOLUMAB BIOSIMILAR"]
    assert get(client, "/search/options", Field="generic", q="nivolumab")["options"][1]["hint"] == "1 brand · 1 manufacturer"
    months = "2026-07,2026-08"

    def molecules(generic):
        return {r["molecule"]: r["cost"] for r in get(client, "/revenue/molecules", Month=months, Generic=generic)["data"]}
    assert molecules("NIVOLUMAB") == {"NIVOLUMAB": 600100.0}               # Aug's three brands, not Jul's TISHTHA
    assert molecules("nivolumab biosimilar") == {"NIVOLUMAB BIOSIMILAR": 2600.0}
