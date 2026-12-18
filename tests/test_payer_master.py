# tests/test_payer_master.py — HCG's payer master workbook read by payer id (masters.load_payer_book).
#
# A miniature of HCG's 'Customer VS Agreement ... Payer Master' (written with openpyxl): a notes
# sheet first, the id sheet ('Updated Payer data dump Frm HIS') and HCG's old name sheet, found by
# their headers wherever they sit. Customers and agreements are keyed by unit; the rows HCG marks
# 'Nill', the '#N/A' category, a customer under two categories and the choices file are each
# checked. No real payer is named.
from __future__ import annotations

import pytest

from app.etl.formulary import classify as K
from app.etl.formulary import config as C
from app.etl.formulary.discover import BuildError
from app.etl.formulary.masters import load_payer_book, load_payer_category_choices
from tests.test_formulary_pipeline import PAYER_IDS, write_payer_master

CHOICES_HEADER = "unit_code,customer_id,customer_name,bucket,source\n"


def book_of(tmp_path, rows=PAYER_IDS, choices=None, **kw):
    path = tmp_path / "Customer VS Agreement data_Payer Master Nov 2026.xlsx"
    write_payer_master(path, rows, **kw)
    return load_payer_book(path, choices or {})


def test_the_sheets_are_found_by_header_wherever_they_sit(tmp_path):
    b = book_of(tmp_path)
    assert (b.id_sheet, b.name_sheet) == ("Updated Payer data dump Frm HIS", "OLD Payer Master")
    assert b.names["ECHS"] == "GOV" and b.bucket_column == "FINAL AFTER DISCUSSION 5.2.2026"
    assert b.conflicts[0]["name"] == "CENTRAL GOVERNMENT HEALTH SCHEME (CGHS)"


def test_no_id_sheet_or_two_stop_the_build(tmp_path):
    with pytest.raises(BuildError, match="expected exactly one sheet with UNIT CODE"):
        book_of(tmp_path, id_sheets=2)
    with pytest.raises(BuildError, match="found none"):
        book_of(tmp_path, id_sheets=0)


def test_the_name_sheet_is_optional(tmp_path):
    b = book_of(tmp_path, name_sheet=False)
    assert b.name_sheet is None and b.names == {} and len(b.customers) == 5


def test_nill_rows_are_counted_and_skipped_and_an_exact_duplicate_is_folded(tmp_path):
    b = book_of(tmp_path)
    assert (b.report["nill_rows"], b.report["duplicates"]) == (1, 1)
    assert b.rows == 6 and len(b.customers) == 5 and len(b.agreements) == 5
    assert all(p != "NILL" for p, _ in b.customers)


def test_customers_and_agreements_are_keyed_by_unit(tmp_path):
    b = book_of(tmp_path)
    e = b.customers[("HC05", "1001")]
    assert (e.name, e.group, e.bucket, e.categories) == ("ECHS", "ECHS", "GOV", frozenset({"GOV"}))
    a = b.agreements[("HC05", "5002")]
    assert (a.customer_id, a.agreement_id, a.group, a.bucket) == ("1002", "5002", "Govt Schemes", "GOV")
    assert ("HC06", "1001") not in b.customers          # the same id at another unit is another payer
    assert b.customers[("HC06", "2002")].group == "Insurance(Tpa)"


def test_a_customer_whose_only_category_is_na_has_no_bucket(tmp_path):
    rows = PAYER_IDS + [("HC38", 8786, 995, "A RELIEF FUND", "Govt Schemes", "#N/A")]
    b = book_of(tmp_path, rows)
    e = b.customers[("HC38", "8786")]
    assert e.bucket is None and e.categories == frozenset()
    assert b.report["category_na"] == [{"plant": "HC38", "customer_id": "8786", "name": "A RELIEF FUND",
                                        "group": "Govt Schemes"}]
    assert b.report["na_rows"] == 1


def test_na_beside_a_real_category_takes_the_real_one(tmp_path):
    rows = PAYER_IDS + [("HC05", 1001, 5009, "ECHS", "ECHS", "#N/A")]
    b = book_of(tmp_path, rows)
    assert b.customers[("HC05", "1001")].bucket == "GOV"
    assert b.agreements[("HC05", "5009")].bucket is None          # that agreement row's own category


def test_a_customer_under_two_categories_needs_a_choice(tmp_path):
    rows = PAYER_IDS + [("HO01", 3001, 7001, "A PSU LTD", "Corporate PSU", "CASH(TPA)"),
                        ("HO01", 3001, 7002, "A PSU LTD", "Corporate PSU", "GOV")]
    b = book_of(tmp_path, rows)
    assert b.customers[("HO01", "3001")].bucket is None
    assert b.report["dual_category"] == [{"plant": "HO01", "customer_id": "3001", "name": "A PSU LTD",
                                          "categories": ["CASH(TPA)", "GOV"], "choice": None}]
    chosen = book_of(tmp_path, rows, choices={("HO01", "3001"): "GOV"})
    assert chosen.customers[("HO01", "3001")].bucket == "GOV"
    assert chosen.agreements[("HO01", "7001")].bucket == "CASH(TPA)"      # an agreement keeps its own


def test_a_customer_with_two_groups_stops_the_build(tmp_path):
    rows = PAYER_IDS + [("HC05", 1001, 5010, "ECHS", "CGHS", "GOV")]
    with pytest.raises(BuildError, match="customer 1001 at HC05 has two payer groups"):
        book_of(tmp_path, rows)


def test_an_agreement_listed_twice_with_another_category_stops_the_build(tmp_path):
    rows = PAYER_IDS + [("HC05", 1003, 5001, "CGHS", "CGHS", "CASH(TPA)")]
    with pytest.raises(BuildError, match="agreement 5001 at HC05"):
        book_of(tmp_path, rows)


def test_an_unknown_category_or_a_blank_group_stops_the_build(tmp_path):
    with pytest.raises(BuildError, match="unknown Payer Category Type 'CREDIT'"):
        book_of(tmp_path, PAYER_IDS + [("HC05", 1004, 5004, "X", "Corporate PVT", "CREDIT")])
    with pytest.raises(BuildError, match="no Payer Group Mapping"):
        book_of(tmp_path, PAYER_IDS + [("HC05", 1004, 5004, "X", None, "GOV")])


def test_choices_file(tmp_path):
    assert load_payer_category_choices(tmp_path) == {}
    f = tmp_path / C.PAYER_CATEGORY_CHOICES_FILE
    f.write_text(CHOICES_HEADER + "ho01,3001,A PSU LTD,Gov,HCG's WS column; to confirm\n")
    assert load_payer_category_choices(tmp_path) == {("HO01", "3001"): K.GOV}
    for bad in ("HO01,3001,A PSU LTD,CASH,src\n", "HO01,,A PSU LTD,GOV,src\n", "HO01,3001,A PSU LTD,GOV,\n"):
        f.write_text(CHOICES_HEADER + bad)
        with pytest.raises(BuildError, match="line 2: needs unit_code, customer_id, a bucket in CASH\\(TPA\\), GOV"):
            load_payer_category_choices(tmp_path)
    f.write_text(CHOICES_HEADER + "HO01,3001,A,GOV,s\nHO01,3001.0,A,CASH(TPA),s\n")
    with pytest.raises(BuildError, match="line 3: HO01 customer 3001 is listed twice"):
        load_payer_category_choices(tmp_path)


def test_a_choice_for_a_customer_with_one_category_is_reported_not_needed(tmp_path):
    b = book_of(tmp_path, choices={("HC05", "1001"): "CASH(TPA)"})
    assert b.customers[("HC05", "1001")].bucket == "GOV"
    assert b.report["choices_not_needed"] == ["HC05:1001"]


def test_the_committed_choices_are_exactly_the_masters_dual_customers():
    """payer_category_choices.csv holds one row per customer HCG's Nov-2026 master lists under both
    CASH(TPA) and GOV (measured 09-12: 3), each with HCG's own column's reading."""
    choices = load_payer_category_choices()
    assert choices == {("HC33", "69866"): K.CASH_TPA, ("HO01", "14834"): K.GOV, ("HO01", "33260"): K.CASH_TPA}
