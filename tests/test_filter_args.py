"""The dashboards' shared argument readers (app/api/formulary.py): comma lists, several units,
regions, Indian financial years and months, and the scope chips that echo them."""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.api import formulary as F
from app.core import table_query as tq
from app.core.config import settings
from tests.test_formulary_api import write_hospital_map

ALLOWED = {"CASH": "CASH", "CASH(TPA)": "CASH(TPA)", "GOV": "GOV"}
PERIODS = ["2025-12", "2026-01", "2026-03", "2026-04", "2026-06", "2026-08"]
REGIONS = "plant,region,source,note\nHC05,Karnataka,test,\nHC06,Karnataka,test,\nHS01,Gujrath,test,\n"


@pytest.fixture()
def reference(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REFERENCE_DIR", str(tmp_path))
    write_hospital_map(tmp_path)
    (tmp_path / "plant_region.csv").write_text(REGIONS)
    return tmp_path


def bad(fn, *args, **kw) -> HTTPException:
    with pytest.raises(HTTPException) as e:
        fn(*args, **kw)
    return e.value


# --- comma lists -------------------------------------------------------------------------------
def test_choices_reads_a_comma_list_in_the_allowed_order():
    assert F._choices("GOV, cash ,GOV", ALLOWED, "Payer") == ("CASH", "GOV")
    assert F._choices("cash(tpa)", ALLOWED, "Payer") == ("CASH(TPA)",)


@pytest.mark.parametrize("value", [None, "", " ", "ALL", "all", "CASH,ALL", ",", "GOV,CASH,CASH(TPA)"])
def test_choices_none_means_no_filter(value):
    assert F._choices(value, ALLOWED, "Payer") is None


def test_choices_names_the_first_value_not_allowed():
    e = bad(F._choices, "CASH,TPA,X", ALLOWED, "Payer")
    assert e.status_code == 400 and e.detail == "Invalid Payer 'TPA'. Use one of: ALL, CASH, CASH(TPA), GOV"


def test_a_handler_called_directly_reads_an_untouched_query_default_as_not_given():
    from fastapi import Query
    assert F._choices(Query(None), ALLOWED, "Payer") is None
    assert F._plants_arg(Query(None)) is None and F._regions_arg(Query(None)) is None
    assert F._fys_arg(Query(None), PERIODS) is None


def test_status_keeps_every_status_named():
    every = ("formulary", "non-formulary", "out-of-formulary", "not-in-master")
    assert F._statuses_arg(",".join(every)) == every
    assert F._statuses_arg("c,a") == ("formulary", "non-formulary")
    assert F._statuses_arg("ALL") is None and F._statuses_arg(None) is None


def test_type_collapses_to_one_or_none():
    assert F._type_arg("ip") == "IP" and F._type_arg("IP,OP") is None and F._type_arg(None) is None
    assert bad(F._type_arg, "ER").detail == "Invalid Type 'ER'. Use one of: ALL, IP, OP"


# --- units -------------------------------------------------------------------------------------
def test_plants_arg(reference):
    assert F._plants_arg("HC05") == ("HC05",)
    assert F._plants_arg("KABHK") == ("HC05",)                       # HIS code
    assert F._plants_arg("HCG KR, Bangalore") == ("HC05",)           # a name with a comma, read whole
    assert F._plants_arg("HC06, HC05,HC05") == ("HC05", "HC06")
    assert F._plants_arg("KABHK,HC06") == ("HC05", "HC06")
    assert F._plants_arg("HC05,ALL") is None and F._plants_arg("All Hospitals") is None
    e = bad(F._plants_arg, "HC05,NOPE")
    assert e.status_code == 404 and "Unknown hospital 'NOPE'" in e.detail


def test_one_unit_only():
    assert F._one(("HC05",)) == "HC05"
    assert F._one(("HC05", "HC06")) is None and F._one(None) is None


def test_plants_chip(reference):
    assert tq.plants_chip(None).value == "ALL"
    assert tq.plants_chip(("HC05",)) == tq.plant_chip("HC05")
    two = tq.plants_chip(("HC05", "HC06"))
    assert (two.value, two.token) == ("HC05,HC06", "HC05+HC06")
    assert " + " in two.value_label
    many = tq.plants_chip(("HC05", "HC06", "HS01", "HC24"))
    assert many.value_label == "4 hospitals"


# --- regions -----------------------------------------------------------------------------------
def test_regions_arg(reference):
    assert F._regions_arg("karnataka") == ("Karnataka",)
    assert F._regions_arg("Not Assigned,Gujrath") == ("Gujrath", "Not assigned")
    assert F._regions_arg("Gujrath,Karnataka,Not assigned") is None          # every region
    assert bad(F._regions_arg, "Kerala").detail == \
        "Invalid Region 'Kerala'. Use one of: ALL, Gujrath, Karnataka, Not assigned"


# --- financial years and months ----------------------------------------------------------------
def test_fy_label_and_fys_arg():
    assert F.fy_label("2026-27") == "FY 2026-27"
    assert F._fys_arg("FY 2026-27", PERIODS) == ("2026-27",)
    assert F._fys_arg("fy2025-26, 2026-27", PERIODS) == ("2025-26", "2026-27")
    assert F._fys_arg("ALL", PERIODS) is None
    assert bad(F._fys_arg, "FY 2026-28", PERIODS).detail.startswith("Invalid FY 'FY 2026-28'")
    assert bad(F._fys_arg, "2026", PERIODS).status_code == 400
    assert bad(F._fys_arg, "2024-25", PERIODS, "sales").detail == \
        "No sales data in FY 2024-25. Financial years with data: FY 2025-26, FY 2026-27"


def test_months_with_a_financial_year():
    fys = ("2025-26",)
    # no Month: every month of the year; ALL: the same
    assert F._months_arg(None, PERIODS, fys=fys) == ("2025-12", "2026-01", "2026-03")
    assert F._months_arg("ALL", PERIODS, fys=fys) == ("2025-12", "2026-01", "2026-03")
    assert F._months_arg("2026-01,2025-12", PERIODS, fys=fys) == ("2025-12", "2026-01")
    e = bad(F._months_arg, "2026-04", PERIODS, fys=fys)
    assert e.detail == ("Apr-26 is not in FY 2025-26. Pick months of the year chosen, or leave Month out for "
                        "the whole year")
    # March is the old year, April the new one
    assert F._months_arg(None, PERIODS, fys=("2026-27",)) == ("2026-04", "2026-06", "2026-08")


def test_months_without_a_year_are_unchanged():
    assert F._months_arg(None, PERIODS) == ("2026-08",)
    assert F._months_arg("ALL", PERIODS) == tuple(PERIODS)
    assert bad(F._months_arg, "2026-05", PERIODS).detail.startswith("No formulary data for 2026-05")


def test_list_chip():
    c = tq.list_chip("Status", "Formulary status", ("non-formulary", "out-of-formulary"),
                     {"non-formulary": "Non-formulary", "out-of-formulary": "Out of formulary"})
    assert (c.value, c.value_label, c.token) == ("non-formulary,out-of-formulary",
                                                 "Non-formulary + Out of formulary",
                                                 "non-formulary+out-of-formulary")
