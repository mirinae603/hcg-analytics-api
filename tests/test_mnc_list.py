"""The MNC list step (python -m app.etl.formulary.mnc): HCG's list of MNC and immunotherapy
products -> mnc_items (material code -> group) and its report.

Synthetic workbooks written in tmp_path; the committed table is checked at the end (skipped
when it has not been built).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

from app.core.config import settings
from app.etl.formulary import classify as K
from app.etl.formulary import config as C
from app.etl.formulary import mnc as M
from app.etl.formulary.discover import BuildError

NAME = "LIST OF MNC AND IMMUNOTHERAPHY PRODUCTS.xlsx"
REAL_REFERENCE = Path(settings.REFERENCE_DIR)
HEADERS = ["Material", "Material Description", "Minor Group", "Manufacturer", "Remarks", None]
# (code, remark) as HCG types them: Excel float codes, odd case and spaces, both spellings.
ROWS = [
    (101313.0, "MNC IMMUNOTHERAPHY"),
    (201001.0, " mnc "),
    (101500.0, "Indian Immunotherapy"),
    (None, "MNC"),                          # a blank code: counted, skipped
    (201001.0, "MNC"),                      # the same code again, same group: kept once
    (300042, "MNC"),                        # a consumable on the list
]
EXPECTED = pd.DataFrame({"material": ["101313", "101500", "201001", "300042"],
                         "mnc_group": ["mnc-immuno", "indian-immuno", "mnc-other", "mnc-other"]})


def write_list(path: Path, rows=ROWS, code_header="Material") -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append([code_header, *HEADERS[1:]])
    for code, remark in rows:
        ws.append([code, f"DESC {code}", "MINOR", "MAKER LTD", remark, None])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


@pytest.fixture()
def raw(tmp_path):
    return tmp_path / "raw" / "1829e863"


def groups():
    return M.load_mnc_groups(REAL_REFERENCE)


# --- reading ---------------------------------------------------------------------------------
def test_golden_read(raw):
    df, rep = M.read_mnc_list(write_list(raw / NAME), groups())
    pd.testing.assert_frame_equal(df, EXPECTED)
    assert rep == {"source_file": NAME, "sheet": "Sheet1", "header_row": 1, "rows_read": 6,
                   "blank_codes": 1, "duplicates_same_group": 1}


def test_material_code_header_reads_the_same(raw):
    df, _ = M.read_mnc_list(write_list(raw / NAME, code_header="Material code"), groups())
    pd.testing.assert_frame_equal(df, EXPECTED)


def test_an_unknown_remark_is_named_with_its_row(raw):
    path = write_list(raw / NAME, rows=[(101313.0, "MNC"), (101314.0, "BIOSIMILAR")])
    with pytest.raises(BuildError, match=r"row 3: material 101314 has the remark 'BIOSIMILAR'"):
        M.read_mnc_list(path, groups())


def test_one_code_in_two_groups_aborts(raw):
    path = write_list(raw / NAME, rows=[(101313.0, "MNC"), (101313.0, "MNC IMMUNOTHERAPY")])
    with pytest.raises(BuildError, match="material 101313 is listed as both mnc-other and mnc-immuno"):
        M.read_mnc_list(path, groups())


# --- finding the file ------------------------------------------------------------------------
def test_found_at_the_root_or_in_a_sub_folder_and_lock_files_ignored(raw):
    write_list(raw / NAME)
    (raw / f".~lock.{NAME}#").write_text("lock")
    assert M.find_mnc_list(raw.parent) == raw / NAME
    (raw / NAME).unlink()
    write_list(raw / "MNC" / NAME)
    assert M.find_mnc_list(raw.parent) == raw / "MNC" / NAME


def test_two_lists_or_none_abort(raw):
    write_list(raw / NAME)
    write_list(raw / "old" / NAME)
    with pytest.raises(BuildError, match="more than one MNC list"):
        M.find_mnc_list(raw.parent)
    (raw / NAME).unlink()
    (raw / "old" / NAME).unlink()
    (raw / "LIST OF MNC AND IMMUNOTHERAPHY PRODUCTS.xls").write_text("old format")
    with pytest.raises(BuildError, match=r"no MNC list found.*not read: 'LIST OF MNC AND IMMUNOTHERAPHY "
                                         r"PRODUCTS.xls' \(an Excel 97-2003"):
        M.find_mnc_list(raw.parent)


# --- publishing ------------------------------------------------------------------------------
def test_build_publishes_codes_only(raw, tmp_path):
    write_list(raw / NAME)
    data = tmp_path / "data"
    rep = M.build(raw=raw.parent, data=data, reference=REAL_REFERENCE, log=lambda *_: None)
    t = pd.read_parquet(data / f"{C.MNC_ITEMS}.parquet")
    assert list(t.columns) == ["material", "mnc_group"]
    pd.testing.assert_frame_equal(t.astype(str), EXPECTED)
    saved = json.loads((data / C.MNC_VALIDATION_FILE).read_text())
    assert saved["items"] == 4 and saved["generator"] == "app.etl.formulary.mnc"
    assert saved["by_group"] == {"mnc-immuno": 1, "indian-immuno": 1, "mnc-other": 2}
    assert saved["by_series"] == {"1": 2, "2": 1, "3": 1}
    assert rep["source_file"] == NAME


def test_an_empty_list_publishes_nothing(raw, tmp_path):
    write_list(raw / NAME, rows=[(None, "MNC")])
    with pytest.raises(BuildError, match="read 0 items"):
        M.build(raw=raw.parent, data=tmp_path / "data", reference=REAL_REFERENCE, log=lambda *_: None)
    assert not (tmp_path / "data").exists()


def test_main_says_nothing_was_published(raw, capsys):
    raw.mkdir(parents=True)
    assert M.main(["--raw", str(raw.parent)]) == 1
    assert "MNC build aborted, nothing published" in capsys.readouterr().err


# --- the reference file ----------------------------------------------------------------------
def test_mnc_groups_csv_contract():
    with open(REAL_REFERENCE / C.MNC_GROUPS_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["remark", "mnc_group", "source", "note"]
    assert {r["mnc_group"] for r in rows} == set(C.MNC_GROUP_KEYS)
    remarks = [K.norm_text(r["remark"]) for r in rows]
    assert len(remarks) == len(set(remarks))
    assert all(r["source"].strip() for r in rows)


def test_a_group_outside_the_keys_is_refused(tmp_path):
    (tmp_path / C.MNC_GROUPS_FILE).write_text("remark,mnc_group,source,note\nMNC,mnc,x,\n")
    with pytest.raises(BuildError, match="group 'mnc' is not one of"):
        M.load_mnc_groups(tmp_path)


# --- the committed table ---------------------------------------------------------------------
COMMITTED = Path(settings.FORMULARY_DATA_DIR) / f"{C.MNC_ITEMS}.parquet"


@pytest.mark.skipif(not COMMITTED.exists(), reason="the MNC list has not been built")
def test_the_committed_table():
    t = pd.read_parquet(COMMITTED)
    assert list(t.columns) == ["material", "mnc_group"]
    assert len(t) == 4155 and t["material"].is_unique
    assert t["mnc_group"].value_counts().to_dict() == {"mnc-other": 3974, "indian-immuno": 137, "mnc-immuno": 44}
    assert t["material"].str[:1].value_counts().to_dict() == {"2": 1901, "3": 1866, "1": 388}
