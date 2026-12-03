"""app/data/reference/plant_region.csv (HCG's region table of 02-12-2026) and app.core.regions."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from app.core import regions as R
from app.core.config import settings

REAL = Path(settings.REFERENCE_DIR) / R.REGION_FILE
# HCG's table by plant code, as HCG spells the regions. HC40 was blank there: Karnataka per
# HCG's Sep-26 MIS, to confirm. HO02 (Ratlam) is not in HCG's table.
HCG_TABLE = {
    "AH01": "Maharastra", "HC05": "Karnataka", "HC06": "Karnataka", "HC13": "East India",
    "HC16": "Gujrath", "HC17": "East India", "HC22": "Gujrath", "HC24": "Karnataka",
    "HC25": "Karnataka", "HC26": "AP", "HC27": "AP", "HC31": "Gujrath", "HC32": "AP",
    "HC33": "Maharastra", "HC35": "MP", "HC38": "Maharastra", "HC40": "Karnataka",
    "HE01": "East India", "HM01": "Gujrath", "HO01": "Gujrath", "HS01": "Gujrath", "SH01": "Karnataka",
}


@pytest.fixture()
def ref(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "REFERENCE_DIR", str(tmp_path))
    return tmp_path


def write(folder: Path, body: str) -> None:
    (folder / R.REGION_FILE).write_text(body)


# --- the committed file ------------------------------------------------------------------------
def test_the_committed_file_is_hcgs_table():
    with open(REAL, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == R.COLUMNS
    assert {r["plant"]: r["region"] for r in rows} == HCG_TABLE
    assert [r["plant"] for r in rows] == sorted(r["plant"] for r in rows)
    assert all(r["source"] for r in rows)
    hc40 = next(r for r in rows if r["plant"] == "HC40")
    assert "to confirm" in hc40["note"] and "Sep-26 MIS" in hc40["source"]


def test_a_unit_missing_from_the_file_is_not_assigned():
    assert R.region_of("HO02") == R.NOT_ASSIGNED
    assert R.region_of("ZZ99") == R.NOT_ASSIGNED
    assert R.region_of("HC05") == "Karnataka"
    s = R.regions_of(pd.Series(["HC26", "HO02", "HC35"]))
    assert s.tolist() == ["AP", R.NOT_ASSIGNED, "MP"]


def test_display_order_puts_not_assigned_last():
    assert R.known_regions() == ("AP", "East India", "Gujrath", "Karnataka", "Maharastra", "MP",
                                 R.NOT_ASSIGNED)
    assert R.region_options(["HO02", "HC05", "HC06", "HC26"]) == [
        {"key": "AP", "label": "AP", "units": ["HC26"]},
        {"key": "Karnataka", "label": "Karnataka", "units": ["HC05", "HC06"]},
        {"key": R.NOT_ASSIGNED, "label": R.NOT_ASSIGNED, "units": ["HO02"]}]
    # Not assigned only when it holds a unit
    assert [o["key"] for o in R.region_options(["HC05"])] == ["Karnataka"]


COMMITTED = Path(settings.FORMULARY_DATA_DIR)


@pytest.mark.skipif(not (COMMITTED / "sales_items.parquet").exists(), reason="sales not built")
def test_every_unit_with_sales_has_a_region_except_ho02():
    for t in ("formulary_summary", "sales_items"):
        plants = set(pd.read_parquet(COMMITTED / f"{t}.parquet", columns=["plant"])["plant"].astype(str))
        assert plants - set(HCG_TABLE) == {"HO02"}, t


# --- reading and validation --------------------------------------------------------------------
def test_an_absent_file_makes_every_unit_not_assigned(ref):
    assert R.region_map() == {}
    assert R.region_of("HC05") == R.NOT_ASSIGNED
    assert R.known_regions() == (R.NOT_ASSIGNED,)


def test_an_edited_file_is_picked_up(ref):
    write(ref, "plant,region,source,note\nHC05,South,test,\n")
    assert R.region_of("HC05") == "South"
    write(ref, "plant,region,source,note\nHC05,Karnataka,test edited,\n")
    assert R.region_of("HC05") == "Karnataka"


def test_the_file_stamp_is_in_every_dashboards_cache_key(ref):
    from app.api import formulary as F
    from app.api import purchase_insights as PI
    from app.api import revenue as RV
    from app.api import spend as S
    versions = (F._version, RV.version, S._version, PI._version)
    write(ref, "plant,region,source,note\nHC05,South,test,\n")
    before = [v() for v in versions]
    write(ref, "plant,region,source,note\nHC05,Karnataka,test edited,\n")
    assert R.stamp() is not None
    assert all(v() != b for v, b in zip(versions, before))
    (ref / R.REGION_FILE).unlink()
    assert R.stamp() is None and R.region_map() == {}


@pytest.mark.parametrize("body, error", [
    ("plant,region\nHC05,Karnataka\n", "line 1: the header must be plant,region,source,note"),
    ("plant,region,source,note\nKR,Karnataka,x,\n", "line 2: 'KR' is not a SAP plant code"),
    ("plant,region,source,note\nHC05,Karnataka,x,\nHC05,AP,x,\n", "line 3: plant HC05 is listed twice"),
    ("plant,region,source,note\nHC05,,x,\n", "line 2: plant HC05 needs a region and a source"),
    ("plant,region,source,note\nHC05,Karnataka,,\n", "line 2: plant HC05 needs a region and a source"),
    ("plant,region,source,note\nHC05,not assigned,x,\n", "line 2: 'Not assigned' is what a unit"),
    ("plant,region,source,note\nHC05,Karnataka,x\n", "line 2: 3 fields, expected 4"),
])
def test_a_malformed_file_names_the_line(ref, body, error):
    write(ref, body)
    with pytest.raises(ValueError, match=error):
        R.region_map()
