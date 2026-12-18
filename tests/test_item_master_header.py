"""HCG's Item Master code column: 'Material' to May-26, 'Material code' from the June-26
re-issue (23-10-2026), which also added an empty 'MNC' column. Both read the same.

Synthetic workbooks only, written in tmp_path; the raw files are never opened here.
"""
from __future__ import annotations

import pytest

from app.etl.formulary import config as C
from app.etl.formulary import excel as X
from app.etl.formulary.discover import BuildError
from app.etl.formulary.masters import load_item_master
from tests.test_formulary_pipeline import MASTER, write_master


# --- find_header and first_index ---------------------------------------------------------------
def test_find_header_takes_alternatives():
    rows = [["Report"], ["Material code", "Category", "MNC"], [101001, "R", None]]
    assert X.find_header(iter(rows), [C.ITEM_MASTER_CODE_HEADERS, "CATEGORY"]) == \
        (1, ["MATERIAL CODE", "CATEGORY", "MNC"])
    rows = [[" material ", "Category"]]
    assert X.find_header(iter(rows), [C.ITEM_MASTER_CODE_HEADERS, "CATEGORY"]) == \
        (0, ["MATERIAL", "CATEGORY"])


def test_find_header_with_plain_names_is_unchanged():
    rows = [["x"], ["CUSTOMERNAME", "Type"]]
    assert X.find_header(iter(rows), ["CUSTOMERNAME"]) == (1, ["CUSTOMERNAME", "TYPE"])
    # every plain name must be present
    assert X.find_header(iter([["Material"]]), ["MATERIAL", "CATEGORY"]) == (None, None)


def test_find_header_without_either_alternative():
    rows = [["Code", "Category"], ["Item", "Category"]]
    assert X.find_header(iter(rows), [C.ITEM_MASTER_CODE_HEADERS, "CATEGORY"]) == (None, None)


def test_first_index_follows_the_order_of_names():
    hdr = ["MATERIAL CODE", "MATERIAL", "CATEGORY"]
    assert X.first_index(hdr, C.ITEM_MASTER_CODE_HEADERS) == 1
    assert X.first_index(["MATERIAL CODE", "CATEGORY"], C.ITEM_MASTER_CODE_HEADERS) == 0
    assert X.first_index(["CATEGORY"], C.ITEM_MASTER_CODE_HEADERS) is None


# --- the Item Master reader --------------------------------------------------------------------
def _items(path):
    return {code: (it.formulary_class, it.material_desc, it.minor_group, it.manufacturer)
            for code, it in load_item_master(path).items.items()}


def test_material_code_header_and_an_empty_mnc_column_read_the_same(tmp_path):
    old, new = tmp_path / "old.xlsx", tmp_path / "new.xlsx"
    write_master(old)
    write_master(new, code_header="Material code", extra_headers=("MNC",))
    assert _items(new) == _items(old)
    got = _items(new)
    assert sorted(got) == sorted(str(c) for c in MASTER)
    assert got["101001"] == ("FORMULARYR", "MASTER DESC 101001", "MINOR 101001", "ACME PHARMA")
    assert got["201002"][0] == "FORMULARYP-OPD"


def test_a_header_with_neither_code_name_names_both(tmp_path):
    path = tmp_path / "bad.xlsx"
    write_master(path, code_header="Item code")
    with pytest.raises(BuildError, match=r"no header row with Material \(or Material code\) "
                                         r"and Category"):
        load_item_master(path)
