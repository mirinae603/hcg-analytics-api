"""Two tags of a sales or purchase line's item, shared by the dashboards' filters.

Formulary status: HCG's status of a drug line from its month's Item Master (the tables'
formulary_group A / C / B / X). Consumables have none: HCG's formulary covers drugs.

MNC group: HCG's list of MNC and immunotherapy products (received 31-10-2026), published by
`python -m app.etl.formulary.mnc` as mnc_items (material -> group). One list is applied to every
month, matched on material code. Until the list is built every MNC filter or view answers 503.

The module reads its one table itself (it is 4k rows, keyed on the file's stamp) and imports no
API module, so formulary, revenue and spend can all import it.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import HTTPException

from app.core.config import settings
from app.etl.formulary import classify as K
from app.etl.formulary import config as C

# HCG's formulary status of a drug line, from its month's Item Master (formulary_group). In the
# chip's order: Formulary / Non-formulary / Out of formulary, then Not in master.
STATUSES = {"formulary": "Formulary", "non-formulary": "Non-formulary",
            "out-of-formulary": "Out of formulary", "not-in-master": "Not in master"}
STATUS_OF_GROUP = {"A": "formulary", "C": "non-formulary", "B": "out-of-formulary", "X": "not-in-master"}
# Status= accepts the keys (any case) and the group letters.
STATUS_IN = {**{k.upper(): k for k in STATUSES}, **STATUS_OF_GROUP}
# An item list's status label for a consumable (no formulary status).
NO_STATUS_LABEL = "No status (consumable)"
NOTE_STATUS_DRUGS_ONLY = ("A formulary status is picked: consumables have no formulary status, "
                          "so they are left out.")

MNC_GROUPS = {"mnc-immuno": "MNC immunotherapy", "indian-immuno": "Indian immunotherapy",
              "mnc-other": "MNC non-immunotherapy"}
NOT_LISTED = "not-listed"
MNC_FILTER = {**MNC_GROUPS, NOT_LISTED: "Not on MNC list"}
MNC_IN = {k.upper(): k for k in MNC_FILTER}
# HCG's measures (09-12: "overall is 100; within that split"), in HCG's order, each a set of
# disjoint groups. Overall MNC products is the WHOLE list: MNC immunotherapy, Indian immunotherapy
# and MNC non-immunotherapy.
MNC_MEASURES = (
    ("overall-mnc", "Overall MNC products", ("mnc-immuno", "indian-immuno", "mnc-other")),
    ("mnc-immuno", "MNC immunotherapy", ("mnc-immuno",)),
    ("indian-immuno", "Indian immunotherapy", ("indian-immuno",)),
    ("immuno-all", "Overall immunotherapy", ("mnc-immuno", "indian-immuno")),
    ("mnc-other", "MNC (non-immunotherapy)", ("mnc-other",)),
)
# The measures holding several groups: offered as presets on the MNC chip, and accepted by Mnc=.
MNC_PRESETS = tuple(m for m in MNC_MEASURES if len(m[2]) > 1)
MNC_NOT_BUILT = "The MNC list has not been built yet — run python -m app.etl.formulary.mnc"


# ── Formulary status ──────────────────────────────────────────────────────────
def _categories(df: pd.DataFrame) -> pd.Series:
    if "category" in df.columns:
        return df["category"].astype(str)
    # a table without a category column: the build's own first-digit rule
    return df["material"].astype(str).str[:1].map(K.CATEGORY_BY_DIGIT).fillna("")


def status_of(df: pd.DataFrame) -> pd.Series:
    """Status key of each row; None for consumables, which have no formulary status."""
    s = df["formulary_group"].astype(str).map(STATUS_OF_GROUP)
    return s.where(_categories(df) != K.CONSUMABLES, None)


def status_mask(df: pd.DataFrame, statuses) -> pd.Series:
    return status_of(df).isin(statuses)


def status_options(df: pd.DataFrame) -> list:
    """[{key, label}] of the statuses drug rows of `df` hold, in STATUSES order."""
    held = set(status_of(df).dropna())
    return [{"key": k, "label": v} for k, v in STATUSES.items() if k in held]


# ── MNC list ──────────────────────────────────────────────────────────────────
def _data_dir() -> Path:
    return Path(settings.FORMULARY_DATA_DIR)


def _file_stamp(p: Path) -> Optional[tuple]:
    try:
        st = p.stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size


def _items_path() -> Path:
    return _data_dir() / f"{C.MNC_ITEMS}.parquet"


def stamp() -> tuple:
    """(mnc_items stamp, mnc_validation stamp): part of every result-cache key that reads them."""
    return _file_stamp(_items_path()), _file_stamp(_data_dir() / C.MNC_VALIDATION_FILE)


@lru_cache(maxsize=4)
def _groups_at(path: str, file_stamp: tuple) -> dict:
    t = pd.read_parquet(path)
    return dict(zip(t["material"].astype(str), t["mnc_group"].astype(str)))


def mnc_built() -> bool:
    return _file_stamp(_items_path()) is not None


def require_built() -> None:
    if not mnc_built():
        raise HTTPException(status_code=503, detail=MNC_NOT_BUILT)


def mnc_table() -> dict:
    """{material: group key} of HCG's list; 503 MNC_NOT_BUILT before the list is built."""
    p = _items_path()
    st = _file_stamp(p)
    if st is None:
        raise HTTPException(status_code=503, detail=MNC_NOT_BUILT)
    return _groups_at(str(p), st)


def mnc_of(materials: pd.Series) -> pd.Series:
    """Group key of each material; NOT_LISTED when it is not on HCG's list."""
    return materials.astype(str).map(mnc_table()).fillna(NOT_LISTED)


def mnc_mask(df: pd.DataFrame, keys) -> pd.Series:
    return mnc_of(df["material"]).isin(keys)


def mnc_options() -> list:
    """The MNC filter's options; [] before the list is built (the page hides the chip)."""
    return [{"key": k, "label": v} for k, v in MNC_FILTER.items()] if mnc_built() else []


def mnc_measures() -> list:
    """HCG's measures as [{key, label, groups}]; [] before the list is built."""
    return ([{"key": k, "label": label, "groups": list(groups)} for k, label, groups in MNC_MEASURES]
            if mnc_built() else [])


def mnc_presets() -> list:
    """The MNC chip's presets (the measures of several groups) as [{key, label, groups}]; [] before
    the list is built."""
    return ([{"key": k, "label": label, "groups": list(groups)} for k, label, groups in MNC_PRESETS]
            if mnc_built() else [])


def mnc_list_meta() -> Optional[dict]:
    """Which list the groups come from: file, when it was read, items per group."""
    try:
        r = json.loads((_data_dir() / C.MNC_VALIDATION_FILE).read_text())
    except (FileNotFoundError, ValueError):
        return None
    return {k: r.get(k) for k in ("source_file", "built_at", "items", "by_group")}
