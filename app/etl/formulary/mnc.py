"""HCG's list of MNC and immunotherapy products -> a small reference table of material codes.

HCG sent 'LIST OF MNC AND IMMUNOTHERAPHY PRODUCTS.xlsx' on 31-10-2026: one sheet, one row per
material code, with its description, minor group, manufacturer and, in 'Remarks', its group
(MNC, MNC IMMUNOTHERAPHY, INDIAN IMMUNOTHERAPY). It is a product list, not a consumption report:
the app joins it to the sales tables by material code to show MNC and immunotherapy consumption.

The workbook is found by name anywhere under FORMULARY_RAW_DIR (config.MNC_FILE_RE), so HCG's
folder layout does not matter. HCG's Remarks wording is mapped to our group keys by
app/data/reference/mnc_groups.csv (config.MNC_GROUP_KEYS): a remark the file does not list stops
the build and is named, never guessed.

Published to FORMULARY_DATA_DIR (codes only: no description, maker or anything else):
  mnc_items              material, mnc_group
  mnc_validation.json    what was read: file, sheet, rows, blank codes, duplicates, counts

Run:  python -m app.etl.formulary.mnc           (reads the list and publishes)
      python -m app.etl.formulary.mnc --list    (shows which file it would read)
Re-run when HCG sends a new list.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from app.etl.formulary import classify as K
from app.etl.formulary import config as C
from app.etl.formulary import excel as X
from app.etl.formulary.build import _check_columns
from app.etl.formulary.discover import BuildError, SkippedFile, not_read, skip_reason

COLUMNS = ["material", "mnc_group"]
GENERATOR = "app.etl.formulary.mnc"


def find_mnc_list(raw=None, skipped: Optional[list] = None) -> Path:
    """HCG's MNC list: the one workbook under FORMULARY_RAW_DIR whose name is like it. A file
    named like it in another format goes into `skipped` (discover.SkippedFile) and is named if
    no workbook is found; lock and temp files are passed over."""
    root = C.raw_dir(raw)
    if not root.is_dir():
        raise BuildError(f"FORMULARY_RAW_DIR does not exist: {root}")
    found, passed = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or not C.MNC_FILE_RE.search(p.stem) or C.IGNORED_FILE_RE.search(p.name):
            continue
        reason = skip_reason(p)
        if reason is None:
            found.append(p)
        else:
            passed.append(SkippedFile(p.parent.name, p.name, reason))
    if skipped is not None:
        skipped += passed
    if not found:
        raise BuildError(f"no MNC list found: put HCG's 'LIST OF MNC AND IMMUNOTHERAPHY PRODUCTS.xlsx' "
                         f"anywhere under {root}" + not_read(passed))
    if len(found) > 1:
        raise BuildError("more than one MNC list found; keep only the latest: "
                         + "; ".join(str(p.relative_to(root)) for p in found))
    return found[0]


def load_mnc_groups(ref_dir=None) -> dict:
    """mnc_groups.csv -> {HCG's remark (normalised): group key}."""
    path = C.reference_dir(ref_dir) / C.MNC_GROUPS_FILE
    if not path.exists():
        raise BuildError(f"{path} is missing: it maps HCG's Remarks to the MNC groups")
    out: dict = {}
    with open(path, newline="", encoding="utf-8") as f:
        for line, r in enumerate(csv.DictReader(f), start=2):
            remark, group = K.norm_text(r.get("remark")), (r.get("mnc_group") or "").strip()
            if not remark:
                raise BuildError(f"{C.MNC_GROUPS_FILE} line {line}: no remark")
            if group not in C.MNC_GROUP_KEYS:
                raise BuildError(f"{C.MNC_GROUPS_FILE} line {line}: group {group!r} is not one of "
                                 f"{', '.join(C.MNC_GROUP_KEYS)}")
            if out.get(remark, group) != group:
                raise BuildError(f"{C.MNC_GROUPS_FILE} line {line}: {remark!r} is mapped twice")
            out[remark] = group
    return out


def read_mnc_list(path, groups: dict) -> tuple:
    """(frame of material, mnc_group; report) from HCG's workbook. Codes are Excel floats
    (101313.0 -> '101313'); a row with a blank code is counted and skipped; the same code twice
    in the same group is kept once and counted; a remark `groups` does not hold, or one code in
    two groups, stops the build."""
    path = Path(path)
    with X.Workbook(path) as wb:
        sheet = C.ITEM_MASTER_SHEET if C.ITEM_MASTER_SHEET in wb.sheet_names else wb.sheet_names[0]
        rows = wb.rows(sheet)
        at, hdr = X.find_header(rows, [C.ITEM_MASTER_CODE_HEADERS, C.MNC_GROUP_HEADER])
        if hdr is None:
            raise BuildError(f"{path.name}: no header row with Material (or Material code) and Remarks")
        i_code, i_group = X.first_index(hdr, C.ITEM_MASTER_CODE_HEADERS), hdr.index(C.MNC_GROUP_HEADER)
        out: dict = {}
        read = blank = same = 0
        for row_no, r in enumerate(rows, start=at + 2):
            if not r or not any(v is not None and str(v).strip() for v in r):
                continue
            read += 1
            code = X.code(r[i_code] if i_code < len(r) else None)
            if not code:
                blank += 1
                continue
            remark = K.norm_text(r[i_group] if i_group < len(r) else None)
            group = groups.get(remark)
            if group is None:
                raise BuildError(f"{path.name} row {row_no}: material {code} has the remark {remark or '(blank)'!r}, "
                                 f"which {C.MNC_GROUPS_FILE} does not map to a group")
            old = out.get(code)
            if old is not None and old != group:
                raise BuildError(f"{path.name} row {row_no}: material {code} is listed as both {old} and {group}")
            same += old is not None
            out[code] = group
    df = pd.DataFrame(sorted(out.items()), columns=COLUMNS).astype(str)
    report = {"source_file": path.name, "sheet": sheet, "header_row": at + 1, "rows_read": read,
              "blank_codes": blank, "duplicates_same_group": same}
    return df, report


def publish(df: pd.DataFrame, report: dict, data=None) -> dict:
    """mnc_items.parquet and mnc_validation.json, each written to a temp file and moved in."""
    _check_columns(C.MNC_ITEMS, df)
    d = C.data_dir(data)
    d.mkdir(parents=True, exist_ok=True)
    df = df[COLUMNS].astype(str).sort_values("material", kind="stable").reset_index(drop=True)
    tmp = d / f".{C.MNC_ITEMS}.parquet.tmp"
    try:
        df.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, d / f"{C.MNC_ITEMS}.parquet")
    finally:
        if tmp.exists():
            tmp.unlink()
    tmp = d / f".{C.MNC_VALIDATION_FILE}.tmp"
    tmp.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, d / C.MNC_VALIDATION_FILE)
    return report


def build(*, raw=None, data=None, reference=None, log=print) -> dict:
    skipped: list = []
    path = find_mnc_list(raw, skipped)
    log(f"MNC list: {path.name}")
    for s in skipped:
        log(f"note: {s}")
    df, read = read_mnc_list(path, load_mnc_groups(reference))
    if df.empty:
        raise BuildError(f"{path.name}: the MNC list read 0 items")
    outside = sorted(set(df["mnc_group"]) - set(C.MNC_GROUP_KEYS))
    if outside:
        raise BuildError(f"{path.name}: groups outside {', '.join(C.MNC_GROUP_KEYS)}: {outside}")
    report = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "generator": GENERATOR,
              **read, "items": int(len(df)),
              "by_group": {g: int((df["mnc_group"] == g).sum()) for g in C.MNC_GROUP_KEYS},
              "by_series": {k: int(v) for k, v in sorted(df["material"].str[:1].value_counts().items())},
              "warnings": [str(s) for s in skipped]}
    publish(df, report, data)
    log(f"published {C.MNC_ITEMS}: {report['items']} items "
        f"({', '.join(f'{g} {n}' for g, n in report['by_group'].items())}); "
        f"{report['blank_codes']} blank codes, {report['duplicates_same_group']} duplicates skipped")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.etl.formulary.mnc",
                                 description="Read HCG's list of MNC and immunotherapy products into a "
                                             "reference table of material codes.")
    ap.add_argument("--list", action="store_true", help="show the MNC list found and exit")
    ap.add_argument("--raw", help="override FORMULARY_RAW_DIR")
    ap.add_argument("--data", help="override FORMULARY_DATA_DIR")
    ap.add_argument("--reference", help="override REFERENCE_DIR")
    a = ap.parse_args(argv)
    try:
        if a.list:
            skipped: list = []
            print(find_mnc_list(a.raw, skipped))
            for s in skipped:
                print(f"note: {s}")
            return 0
        build(raw=a.raw, data=a.data, reference=a.reference)
        return 0
    except BuildError as e:
        print(f"MNC build aborted, nothing published:\n  {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
