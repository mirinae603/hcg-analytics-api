"""Which region each hospital belongs to: app/data/reference/plant_region.csv.

The file is HCG's region table of 02-12-2026, one row per SAP plant, keyed by plant code only
(the table's Unit Name column was jumbled), with HCG's own spellings (Gujrath, Maharastra, AP,
MP, East India, Karnataka) and the source of each row. HC40 (Indore) was blank there and is
Karnataka per HCG's Sep-26 MIS, to confirm. HO02 (Ratlam) is not in HCG's table, so it is not
in the file either: it is never guessed.

A unit missing from the file is "Not assigned", never dropped, so the region totals always add
up to the all-units total. A deploy without the file shows every unit as Not assigned.
"""
from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from app.core.config import settings

REGION_FILE = "plant_region.csv"
COLUMNS = ("plant", "region", "source", "note")
NOT_ASSIGNED = "Not assigned"
_PLANT_RE = re.compile(r"^[A-Z]{2}\d{2}$")


def _path() -> Path:
    return Path(settings.REFERENCE_DIR) / REGION_FILE


@lru_cache(maxsize=4)
def _region_map_at(path: str, stamp: tuple) -> dict:
    """{plant: region} for one version of the file. Keyed on its path, mtime and size so an
    edited file, or a test pointing REFERENCE_DIR elsewhere, is picked up without a restart.
    A malformed file raises ValueError naming the line."""
    out: dict = {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        header = next(rows, None)
        if tuple(h.strip() for h in header or ()) != COLUMNS:
            raise ValueError(f"{REGION_FILE} line 1: the header must be {','.join(COLUMNS)}")
        for line, r in enumerate(rows, start=2):
            if not any(c.strip() for c in r):
                continue
            if len(r) != len(COLUMNS):
                raise ValueError(f"{REGION_FILE} line {line}: {len(r)} fields, expected {len(COLUMNS)}")
            plant, region, source, _ = (c.strip() for c in r)
            if not _PLANT_RE.match(plant):
                raise ValueError(f"{REGION_FILE} line {line}: {plant!r} is not a SAP plant code")
            if plant in out:
                raise ValueError(f"{REGION_FILE} line {line}: plant {plant} is listed twice")
            if not region or not source:
                raise ValueError(f"{REGION_FILE} line {line}: plant {plant} needs a region and a source")
            if region.casefold() == NOT_ASSIGNED.casefold():
                raise ValueError(f"{REGION_FILE} line {line}: '{NOT_ASSIGNED}' is what a unit "
                                 f"missing from the file shows; leave the unit out instead")
            out[plant] = region
    return out


def stamp():
    """(mtime_ns, size) of the file, None when absent: part of every result-cache key whose
    answer groups or filters units by region, so an edited file is picked up without a restart."""
    try:
        st = _path().stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size


def region_map() -> dict:
    """{plant: region}; {} when the file is absent."""
    file_stamp = stamp()
    return {} if file_stamp is None else _region_map_at(str(_path()), file_stamp)


def region_of(plant: str) -> str:
    return region_map().get(str(plant), NOT_ASSIGNED)


def regions_of(plants: pd.Series) -> pd.Series:
    """Region of each plant of a column (vectorised)."""
    return plants.astype(str).map(region_map()).fillna(NOT_ASSIGNED)


def _order(regions) -> list:
    """Display order: the labels sorted case-insensitively, then Not assigned."""
    named = sorted({r for r in regions if r != NOT_ASSIGNED}, key=str.casefold)
    return named + ([NOT_ASSIGNED] if NOT_ASSIGNED in regions else [])


def known_regions() -> tuple:
    """Every region a filter may name: the file's, then Not assigned."""
    return tuple(_order(set(region_map().values()) | {NOT_ASSIGNED}))


def region_options(plants) -> list:
    """[{key, label, units}] for the regions that hold any of `plants`, in display order
    (Not assigned last, and only when it holds a unit)."""
    units: dict = {}
    for p in sorted({str(p) for p in plants}):
        units.setdefault(region_of(p), []).append(p)
    return [{"key": r, "label": r, "units": units[r]} for r in _order(units)]
