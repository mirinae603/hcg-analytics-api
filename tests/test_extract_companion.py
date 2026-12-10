# tests/test_extract_companion.py — PAYER1ID taken from the companion line sheet by row position.
#
# HCG's Aug-26 workbook keeps PAYER1ID on its Raw sheet and HCG's lookup columns on its WS sheet,
# the same lines in the same order. The reader streams both side by side, pairs their non-blank
# rows and checks on every row that they are the same line; the first difference (or a sheet
# ending first) stops the build without printing a value. Tiny made-up workbooks only.
from __future__ import annotations

import json

import pandas as pd
import pytest
from openpyxl import Workbook

from app.etl.formulary import config as C
from app.etl.formulary.discover import BuildError
from app.etl.formulary.extract import extract_month, read_sidecar
from tests.test_formulary_pipeline import HCG_COLS, KR, LINE_COLS, LINES, _sales_rows

PERIOD = "2026-08"


def workbook(path, lines, *, raw_lines=None, blank_ws=(), blank_raw=(), raw_ids=True, strength=True):
    """A WS sheet (HCG's columns, no PAYER1ID) and a Raw sheet (PAYER1ID unless raw_ids=False) of
    the same lines; `blank_ws` / `blank_raw`: data positions before which an empty row is written."""
    wb = Workbook()
    ws = wb.active
    ws.title = "IP&OP Con WS August 26"
    cols = LINE_COLS + (["STRENGTH"] if strength else []) + HCG_COLS
    ws.append(cols)
    for i, r in enumerate(_sales_rows(lines, PERIOD, hcg=True)):
        if i in blank_ws:
            ws.append([None] * len(cols))
        ws.append([{**r, "STRENGTH": f"{i + 1}MG"}.get(c) for c in cols])
    raw = wb.create_sheet("IP&OP Con Raw August 26")
    raw_cols = LINE_COLS + (["PAYER1ID"] if raw_ids else [])
    raw.append(raw_cols)
    for i, r in enumerate(_sales_rows(raw_lines or lines, PERIOD, hcg=False, payer_ids=raw_ids)):
        if i in blank_raw:
            raw.append([None] * len(raw_cols))
        raw.append([r.get(c) for c in raw_cols])
    wb.save(path)
    return path


def read(tmp_path, path):
    meta = extract_month(path, PERIOD, cache=tmp_path / "cache", log=lambda *_: None)
    return meta, pd.read_parquet(tmp_path / "cache" / f"lines_{PERIOD}.parquet")


def test_payer1id_is_taken_by_row_position_across_blank_rows(tmp_path):
    path = workbook(tmp_path / "IP & OP Consolidated File August 26.xlsx", LINES,
                    blank_ws=(3, 9), blank_raw=(0, 12))
    meta, lines = read(tmp_path, path)
    assert meta["sheet"] == "IP&OP Con WS August 26" and meta["has_hcg_columns"] is True
    assert meta["payer_id_source"] == {"sheet": "IP&OP Con Raw August 26",
                                       "how": "companion sheet by row position", "rows_checked": len(LINES)}
    want = [None if ln["pid"] is None else str(ln["pid"]) for ln in LINES]
    assert [None if pd.isna(v) else v for v in lines["payer1_id"]] == want
    assert meta["payer_id_lines"] == sum(p is not None for p in want)
    # a credit bill (payer written) without an id: DR's last ECHS line
    assert meta["credit_lines_without_id"] == 1
    assert meta["reader_version"] == C.SALES_READER_VERSION and meta["blank_rows_skipped"] == 2
    assert meta["strength_read"] is True and list(lines["strength"])[:2] == ["1MG", "2MG"]


def test_a_swapped_row_stops_the_build_naming_the_row_not_the_value(tmp_path):
    raw = list(LINES)
    raw[4], raw[5] = raw[5], raw[4]                     # 201003 and 300001 trade places
    path = workbook(tmp_path / "f.xlsx", LINES, raw_lines=raw)
    with pytest.raises(BuildError) as e:
        read(tmp_path, path)
    msg = str(e.value)
    assert "differ at data row 5 (MATERIALCODE)" in msg and "PAYER1ID cannot be taken by row position" in msg
    assert "201003" not in msg and "300001" not in msg
    assert not (tmp_path / "cache" / f"lines_{PERIOD}.parquet").exists()


def test_a_longer_or_shorter_companion_sheet_stops_the_build(tmp_path):
    longer = workbook(tmp_path / "a.xlsx", LINES, raw_lines=LINES + LINES[:2])
    with pytest.raises(BuildError, match="has 17 data rows but 'IP&OP Con WS August 26' has 15"):
        read(tmp_path, longer)
    shorter = workbook(tmp_path / "b.xlsx", LINES, raw_lines=LINES[:-1])
    with pytest.raises(BuildError, match="ends at data row 14 but 'IP&OP Con WS August 26' goes on"):
        read(tmp_path, shorter)


def test_a_month_without_payer1id_anywhere_builds_with_a_warning(tmp_path):
    path = workbook(tmp_path / "f.xlsx", LINES, raw_ids=False, strength=False)
    meta, lines = read(tmp_path, path)
    assert meta["payer_id_source"] is None and lines["payer1_id"].isna().all()
    assert meta["strength_read"] is False and lines["strength"].isna().all()
    assert any("no sheet carries PAYER1ID" in w for w in meta["warnings"])


def test_payer1id_on_the_chosen_sheet_is_read_inline(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Lines"
    cols = LINE_COLS + ["PAYER1ID"]
    ws.append(cols)
    for r in _sales_rows([dict(LINES[0])], PERIOD, hcg=False, payer_ids=True):
        ws.append([r.get(c) for c in cols])
    wb.save(tmp_path / "f.xlsx")
    meta, lines = read(tmp_path, tmp_path / "f.xlsx")
    assert meta["payer_id_source"] == {"sheet": "Lines", "how": "same sheet", "rows_checked": 0}
    assert list(lines["payer1_id"]) == ["1001"]


def test_a_cache_written_by_an_older_reader_is_refused(tmp_path):
    path = workbook(tmp_path / "f.xlsx", [LINES[0]])
    read(tmp_path, path)
    assert read_sidecar(tmp_path / "cache", PERIOD)["reader_version"] == C.SALES_READER_VERSION
    side = tmp_path / "cache" / f"lines_{PERIOD}.json"
    meta = json.loads(side.read_text())
    del meta["reader_version"]
    side.write_text(json.dumps(meta))
    with pytest.raises(BuildError, match="read by an older reader .* rebuild without --from-cache"):
        read_sidecar(tmp_path / "cache", PERIOD)


def test_the_cache_never_keeps_patient_columns(tmp_path):
    _, lines = read(tmp_path, workbook(tmp_path / "f.xlsx", LINES))
    assert not {c.upper() for c in lines.columns} & {"UHID", "PATNAME", "IP_OPNUMBER", "SALESINVOICENO",
                                                      "BATCHCODE", "ISSUECODE", "EXPIRYDATE"}
    assert set(lines["his_code"]) == {KR[0], "KABHD"}
