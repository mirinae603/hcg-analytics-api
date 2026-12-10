# tests/test_line_filters.py — the payer group and the item search every dashboard shares
# (app/api/line_filters.py): parsing, the per-bucket narrowing, the fixed buckets of a view and the
# materials a search picks. On the tiny dataset of tests/line_fixtures.py.
from __future__ import annotations

import pandas as pd
import pytest
from fastapi import HTTPException

from app.api import item_search
from app.api import line_filters as LF
from tests.line_fixtures import line_data, lines  # noqa: F401 (line_data: fixture)


def bad(fn, *args, match):
    with pytest.raises(HTTPException) as e:
        fn(*args)
    assert e.value.status_code == 400
    assert match in e.value.detail, e.value.detail


def test_payer_buckets_take_the_new_bucket_and_every_bucket_is_none():
    assert LF.payers_arg("GOV,not-in-payer-master") == ("GOV", "NOT IN PAYER MASTER")
    assert LF.payers_arg("CASH,CASH(TPA),GOV,NOT IN PAYER MASTER") is None
    assert LF.payers_arg("ALL") is None and LF.payers_arg(None) is None
    bad(LF.payers_arg, "PRIVATE", match="Invalid Payer 'PRIVATE'")


def test_payer_group_keys_are_checked_against_the_data(line_data):
    assert LF.payer_groups_arg(None, "gov:CGHS") == (("GOV", "CGHS"),)
    bad(LF.payer_groups_arg, None, "GOV:esic", match="GOV:cghs")              # the valid keys of the bucket
    bad(LF.payer_groups_arg, ("CASH(TPA)",), "GOV:cghs", match="under GOV, which is not picked")


def test_every_group_of_a_bucket_is_the_whole_bucket_and_the_order_is_canonical(line_data):
    every_gov = "GOV:no-id,GOV:corporate-psu,GOV:echs,GOV:cghs"
    assert LF.payer_groups_arg(("GOV",), every_gov) is None
    assert LF.payer_groups_arg(("CASH(TPA)", "GOV"), every_gov + ",CASH(TPA):insurance-tpa") == (
        ("CASH(TPA)", "Insurance(Tpa)"),)
    # without Payer the groups name the buckets: every GOV group is GOV alone, never every payer
    alone = LF.payer_groups_arg(None, every_gov)
    assert {b for b, _ in alone} == {"GOV"} and len(alone) == 4
    df = lines()
    assert list(LF.payer_mask(df, None, LF.LineFilters(payer_groups=alone))) == list(df["payer_bucket"] == "GOV")
    assert LF.payer_groups_arg(None, "GOV:echs,CASH(TPA):corporate-psu,GOV:cghs") == (
        ("CASH(TPA)", "Corporate PSU"), ("GOV", "CGHS"), ("GOV", "ECHS"))


def test_groups_narrow_per_bucket(line_data):
    df = lines()
    lf = LF.LineFilters(payer_groups=(("GOV", "CGHS"),))
    # Payer TPA (whole) + GOV narrowed to CGHS: lines 3, 7 (TPA) and 1, 8 (GOV CGHS)
    m = LF.payer_mask(df, ("CASH(TPA)", "GOV"), lf)
    assert list(df.index[m] + 1) == [1, 3, 7, 8]
    # no Payer: the buckets of the groups picked
    assert list(df.index[LF.payer_mask(df, None, lf)] + 1) == [1, 8]
    # a view of fixed buckets (cash & TPA) keeps its buckets; the GOV pick is outside it
    cash = LF.payer_mask(df, None, LF.NO_FILTERS, buckets=("CASH", "CASH(TPA)"))
    assert list(df.index[cash] + 1) == [3, 4, 6, 7, 11]
    out = LF.groups_outside(lf, ("CASH", "CASH(TPA)"))
    assert out.filter == "PayerGroup" and "Cash and Insurance (TPA) lines only" in out.why
    assert LF.groups_outside(lf, ("GOV",)) is None


def test_payer_and_group_options_are_data_driven(line_data):
    df = lines()
    assert [o["key"] for o in LF.payer_options(df)] == ["CASH", "CASH(TPA)", "GOV", "NOT IN PAYER MASTER"]
    groups = LF.payer_group_options(df)
    assert [(g["bucket"], g["label"]) for g in groups] == [
        ("CASH(TPA)", "Corporate PSU"), ("CASH(TPA)", "Insurance(Tpa)"), ("GOV", "CGHS"), ("GOV", "Corporate PSU"),
        ("GOV", "ECHS"), ("GOV", "Group not available (no payer id)")]        # one-group buckets offer none
    assert groups[0]["key"] == "CASH(TPA):corporate-psu" and groups[0]["bucket_label"] == "Insurance (TPA)"
    assert LF.payer_group_options(df.drop(columns="payer_group")) == []


def test_search_lists_names_with_commas_and_ignores_case(line_data):
    lf = LF.search_arg("101001.0,101002", "maker, three|zydus", None)
    assert lf.items == ("101001", "101002") and lf.manufacturers == ("MAKER, THREE", "ZYDUS")
    assert lf.searching and not LF.NO_FILTERS.searching
    assert LF.search_arg(None, None, "nivolumab").generics == ("NIVOLUMAB",)


def test_unknown_or_too_many_picks_are_a_400(line_data):
    bad(LF.search_arg, "999999", None, None, match="Unknown Item 999999")
    bad(LF.search_arg, None, "ACME", None, match="Unknown Manufacturer 'ACME'")
    bad(LF.search_arg, ",".join(str(100000 + i) for i in range(LF.SEARCH_MAX_PICKS + 1)), None, None,
        match="at most 50 values")


def test_fields_and_together_values_or(line_data):
    assert item_search.materials_for(None, None, ("NIVOLUMAB",)) == {"101001", "101002", "101003"}
    assert item_search.materials_for(None, ("ZYDUS", "MSD"), ("NIVOLUMAB",)) == {"101002"}
    assert item_search.materials_for(("101004", "201001"), ("MSD",), None) == {"101004"}
    df = lines()
    m = LF.search_mask(df, LF.LineFilters(generics=("PARACETAMOL",)))
    assert list(df.index[m] + 1) == [6, 7, 11]


def test_not_applying_names_each_filter_given(line_data):
    lf = LF.LineFilters(payer_groups=(("GOV", "CGHS"),), items=("101001",), generics=("NIVOLUMAB",))
    cleared, na = LF.not_applying(lf, payer_group="why groups", search="why search")
    assert cleared == LF.NO_FILTERS
    assert [(n.filter, n.why) for n in na] == [("PayerGroup", "why groups"), ("Item", "why search"),
                                               ("Generic", "why search")]
    assert LF.not_applying(LF.NO_FILTERS, payer_group="x", search="y") == (LF.NO_FILTERS, ())


def test_payer_methods_and_the_name_month_note():
    reports = {"2026-07": {"payers": {"method": "name"}}, "2026-08": {"payers": {"method": "id"}}, "2026-06": {}}
    assert LF.payer_methods(reports, ["2026-06", "2026-07", "2026-08"]) == {"2026-07": "name", "2026-08": "id"}
    assert LF.no_id_note(reports, ["2026-07", "2026-08"], str).startswith("2026-07: HCG's sales file has no payer id")
    assert LF.no_id_note(reports, ["2026-08"], str) is None


def test_a_table_built_before_payer_groups_has_no_group_pairs(line_data):
    s = pd.read_parquet(line_data / "formulary" / "formulary_summary.parquet").drop(columns="payer_group")
    s.to_parquet(line_data / "formulary" / "formulary_summary.parquet", index=False)
    assert LF.group_pairs() == ()
    bad(LF.payer_groups_arg, None, "GOV:cghs", match="Invalid PayerGroup")


def test_groups_outside_a_views_buckets_leave_it_whole(line_data):
    df = lines()
    lf = LF.LineFilters(payer_groups=(("CASH(TPA)", "Insurance(Tpa)"),))
    gov = LF.payer_mask(df, None, lf, buckets=("GOV",))
    assert list(df.index[gov] + 1) == [1, 2, 8, 9, 10]
