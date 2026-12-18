"""Stream one month's consolidated sales sheet into the line-level cache.

FORMULARY_CACHE_DIR/lines_YYYY-MM.parquet (+ .json sidecar: source file, sheet, rows,
totals) holds one row per sales line with only the columns the formulary tables need.
It lives OUTSIDE the repo. Not kept, ever: UHID, PATNAME, IP_OPNUMBER, the full invoice
number (only its hospital prefix), BATCHCODE, ISSUECODE, EXPIRYDATE.

PAYER1ID (the payer's HIS customer id) and STRENGTH are optional (config.SALES_OPTIONAL_COLUMNS).
When HCG's worksheet has no PAYER1ID but another line sheet of the workbook does (Aug-26: the
Raw sheet beside the WS sheet), the two sheets are streamed side by side and PAYER1ID is taken by
row position, after a check on every row that both sheets hold the same line
(config.COMPANION_KEY_COLUMNS): the first difference stops the build.
"""
from __future__ import annotations

import json
import operator
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from app.etl.formulary import classify as K
from app.etl.formulary import config as C
from app.etl.formulary import excel as X
from app.etl.formulary.discover import BuildError

CONVERT = {
    "patient_type": X.upper,
    "hospital_name": X.text,
    "his_code": X.invoice_prefix,
    "sales_date": X.to_date,
    "bill_category": X.upper,
    "doctor_id": X.code,
    "doctor_name": X.name,
    "material": X.code,
    "material_desc": X.text,
    "brand_name": X.text,
    "generic_name": X.text,
    "qty": X.number,
    "total_mrp": X.money,
    "total_cost": X.number,
    "payer1": X.text,
    "manufacturer": X.name,
    "payer1_id": X.code,
    "strength": X.text,
    "hcg_category": X.text,
    "hcg_payer": X.text,
    "hcg_segment": X.text,
}
_FLOAT = ("qty", "total_mrp", "total_cost")
SCHEMA = pa.schema(
    [("period", pa.string())]
    + [(c, pa.date32() if c == "sales_date" else pa.float64() if c in _FLOAT else pa.string())
       for c in CONVERT])


def cache_paths(cache, period: str) -> tuple:
    d = C.cache_dir(cache)
    return d / f"lines_{period}.parquet", d / f"lines_{period}.json"


def hcg_columns(hdr: list) -> dict:
    """Positions of HCG's three lookup columns in a normalised header (missing -> absent)."""
    out = {}
    for i, h in enumerate(hdr):
        if "hcg_category" not in out and C.HCG_CATEGORY_RE.match(h):
            out["hcg_category"] = i
        elif h == C.HCG_PAYER_HEADER and "hcg_payer" not in out:
            out["hcg_payer"] = i
        elif h == C.HCG_SEGMENT_HEADER and "hcg_segment" not in out:
            out["hcg_segment"] = i
    return out


def choose_sheet(wb: X.Workbook) -> tuple:
    """(sheet, header row index, header, has_hcg, warnings).

    The sheet must have every line-level column; among those, the one that also carries
    HCG's lookup columns wins (Jun 'IP&OP Sales Raw June 26 ', Jul 'IP&OP Jul 26 WS',
    Aug 'IP&OP Con WS August 26'). A future month without HCG's columns falls back to the
    line sheet and skips the agreement check, with a warning."""
    need = list(C.SALES_COLUMNS.values())
    full, plain = [], []
    for sh in wb.sheet_names:
        i, hdr = X.find_header(wb.rows(sh), need)
        if hdr is None:
            continue
        (full if len(hcg_columns(hdr)) == 3 else plain).append((sh, i, hdr))
    warnings = []
    if full:
        if len(full) > 1:
            warnings.append(f"several sheets carry HCG's columns {[s for s, _, _ in full]}; "
                            f"using {full[0][0]!r}")
        sh, i, hdr = full[0]
        return sh, i, hdr, True, warnings
    if plain:
        if len(plain) > 1:
            warnings.append(f"several line sheets {[s for s, _, _ in plain]}; using {plain[0][0]!r}")
        warnings.append(f"no sheet carries HCG's lookup columns; agreement check skipped")
        sh, i, hdr = plain[0]
        return sh, i, hdr, False, warnings
    raise BuildError(f"{wb.path.name}: no sheet has all of {', '.join(need)}")


PAYER_ID = "payer1_id"
NO_PAYER_ID_WARNING = ("no sheet carries PAYER1ID: payers matched by name (the Jun/Jul method); payer group "
                       "not available")


def companion_sheet(wb: X.Workbook, chosen: str, hdr: list) -> tuple:
    """(sheet, header row index, header, warnings) of the other line sheet PAYER1ID is taken from
    when the chosen sheet `hdr` has none: a sheet whose header holds every SALES_COLUMNS header
    and PAYER1ID (the first, with a warning, when several do). (None, None, None, warnings) when
    the chosen sheet has PAYER1ID itself or no sheet has it."""
    pid = C.SALES_OPTIONAL_COLUMNS[PAYER_ID]
    if pid in hdr:
        return None, None, None, []
    need = list(C.SALES_COLUMNS.values()) + [pid]
    found = []
    for sh in wb.sheet_names:
        if sh == chosen:
            continue
        i, h = X.find_header(wb.rows(sh), need)
        if h is not None:
            found.append((sh, i, h))
    if not found:
        return None, None, None, []
    warnings = ([f"several sheets carry PAYER1ID {[s for s, _, _ in found]}; using {found[0][0]!r}"]
                if len(found) > 1 else [])
    return (*found[0], warnings)


def _kept_rows(it, hdr_row: int, take, width: int, blank: list):
    """The rows of a sheet iterator after its header whose taken cells are not all blank, as
    tuples of those cells; `blank` counts the rows skipped (blank[0])."""
    for _ in range(hdr_row + 1):
        next(it)
    for r in it:
        if r is None:
            blank[0] += 1
            continue
        if len(r) < width:
            r = list(r) + [None] * (width - len(r))
        t = take(r)
        if t.count(None) + t.count("") == len(t):
            blank[0] += 1
            continue
        yield t


def _converted(cols: list, rows: list) -> dict:
    """{column: converted values} of a chunk, each DISTINCT value converted once: a month has
    ~880k lines but only 23 hospitals, ~30 dates, ~500 payers, ~10k items."""
    out = {}
    for c, vals in zip(cols, zip(*rows)):
        fn = CONVERT[c]
        memo = {v: fn(v) for v in set(vals)}
        out[c] = [memo[v] for v in vals]
    return out


def extract_month(sales_path, period: str, cache=None, limit: int = 0, log=print) -> dict:
    """Read the month's sheet into the cache and return the sidecar dict."""
    sales_path = Path(sales_path)
    out, side = cache_paths(cache, period)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.part")
    t0 = time.time()
    ym = (int(period[:4]), int(period[5:]))
    with X.Workbook(sales_path) as wb:
        sheet, hdr_row, hdr, has_hcg, warnings = choose_sheet(wb)
        comp, comp_row, comp_hdr, comp_warnings = companion_sheet(wb, sheet, hdr)
        warnings += comp_warnings
        log(f"[formulary] {period}: reading {sales_path.name!r} sheet {sheet!r}"
            f"{'' if has_hcg else ' (no HCG columns)'}"
            + (f", PAYER1ID from sheet {comp!r} by row position" if comp else ""))
        pos = {c: hdr.index(h) for c, h in C.SALES_COLUMNS.items()}
        pos.update({c: hdr.index(h) for c, h in C.SALES_OPTIONAL_COLUMNS.items() if h in hdr})
        pos.update(hcg_columns(hdr))
        read = [c for c in CONVERT if c in pos]
        absent = [c for c in CONVERT if c not in pos and not (comp and c == PAYER_ID)]
        width = max(pos.values()) + 1
        take = operator.itemgetter(*(pos[c] for c in read))
        # The companion sheet's cells: the key columns checked against the chosen sheet's, then PAYER1ID.
        comp_cols = [*C.COMPANION_KEY_COLUMNS, PAYER_ID]
        comp_heads = {**C.SALES_COLUMNS, **C.SALES_OPTIONAL_COLUMNS}
        comp_pos = [comp_hdr.index(comp_heads[c]) for c in comp_cols] if comp else []
        buf: list = []
        cbuf: list = []
        st = {"rows": 0, "blank": 0, "cost": 0.0, "mrp": 0.0, "qty": 0.0,
              "no_cost": 0, "no_date": 0, "off_month": 0, "payer_ids": 0, "credit_no_id": 0}
        types: Counter = Counter()
        writer = pq.ParquetWriter(str(tmp), SCHEMA, compression="zstd")
        try:
            def flush():
                if not buf:
                    return
                n = len(buf)
                data = {"period": [period] * n, **_converted(read, buf)}
                if comp:
                    other = _converted(comp_cols, cbuf)
                    for c in C.COMPANION_KEY_COLUMNS:
                        bad = next((i for i, (a, b) in enumerate(zip(data[c], other[c])) if a != b), None)
                        if bad is not None:
                            raise BuildError(
                                f"{sales_path.name}: sheets {sheet!r} and {comp!r} differ at data row "
                                f"{st['rows'] + bad + 1:,} ({C.SALES_COLUMNS[c]}): PAYER1ID cannot be taken by "
                                f"row position — ask HCG for one sheet with PAYER1ID and its lookup columns")
                    data[PAYER_ID] = other[PAYER_ID]
                for c in absent:
                    data[c] = [None] * n
                ids = data[PAYER_ID]
                st["payer_ids"] += n - ids.count(None)
                st["credit_no_id"] += sum(1 for p, i in zip(data["payer1"], ids) if i is None and not K.is_blank(p))
                cost = data["total_cost"]
                st["no_cost"] += cost.count(None)
                st["cost"] += sum(v for v in cost if v is not None)
                st["mrp"] += sum(v for v in data["total_mrp"] if v is not None)
                st["qty"] += sum(v for v in data["qty"] if v is not None)
                for d, k in Counter(data["sales_date"]).items():
                    if d is None:
                        st["no_date"] += k
                    elif (d.year, d.month) != ym:
                        st["off_month"] += k
                types.update(data["patient_type"])
                writer.write_table(pa.table(data, schema=SCHEMA))
                st["rows"] += n
                buf.clear()
                cbuf.clear()

            blank, comp_blank = [0], [0]
            main_rows = _kept_rows(wb.rows(sheet), hdr_row, take, width, blank)
            comp_rows = (_kept_rows(wb.rows(comp), comp_row, operator.itemgetter(*comp_pos),
                                    max(comp_pos) + 1, comp_blank) if comp else None)
            limited = False
            for t in main_rows:
                buf.append(t)
                if comp:
                    c = next(comp_rows, None)
                    if c is None:
                        raise BuildError(f"{sales_path.name}: sheet {comp!r} ends at data row "
                                         f"{st['rows'] + len(buf) - 1:,} but {sheet!r} goes on: PAYER1ID "
                                         f"cannot be taken by row position")
                    cbuf.append(c)
                if limit and st["rows"] + len(buf) >= limit:
                    limited = True
                    break
                if len(buf) >= C.CHUNK_ROWS:
                    flush()
                    log(f"[formulary] {period}: {st['rows']:,} rows {time.time() - t0:.0f}s")
            flush()
            if comp and not limited:
                more = sum(1 for _ in comp_rows)
                if more:
                    raise BuildError(f"{sales_path.name}: sheet {comp!r} has {st['rows'] + more:,} data rows "
                                     f"but {sheet!r} has {st['rows']:,}: PAYER1ID cannot be taken by row "
                                     f"position")
            st["blank"] = blank[0]
        except BaseException:
            writer.close()
            tmp.unlink(missing_ok=True)
            raise
        writer.close()
    rows, blank = st["rows"], st["blank"]
    cost, mrp, qty = st["cost"], st["mrp"], st["qty"]
    no_cost, no_date, off_month = st["no_cost"], st["no_date"], st["off_month"]
    if rows == 0:
        tmp.unlink(missing_ok=True)
        raise BuildError(f"{sales_path.name} sheet {sheet!r} read 0 rows — a reader failure, "
                         f"not an empty month. Nothing was written.")
    os.replace(tmp, out)
    meta = {
        "period": period,
        "source_file": sales_path.name,
        "source_size": sales_path.stat().st_size,
        "sheet": sheet,
        "has_hcg_columns": has_hcg,
        "rows": rows,
        "blank_rows_skipped": blank,
        "limited": bool(limit),
        "cost": round(cost, 2),
        "mrp": round(mrp, 2),
        "qty": qty,
        "cost_empty_lines": no_cost,
        "dates_missing": no_date,
        "dates_outside_month": off_month,
        "patient_types": {str(k): v for k, v in sorted(types.items(), key=lambda kv: str(kv[0]))},
        "reader_version": C.SALES_READER_VERSION,
        "payer_id_source": ({"sheet": sheet, "how": "same sheet", "rows_checked": 0} if PAYER_ID in pos else
                            {"sheet": comp, "how": "companion sheet by row position", "rows_checked": rows}
                            if comp else None),
        "payer_id_lines": st["payer_ids"],
        "credit_lines_without_id": st["credit_no_id"],
        "strength_read": "strength" in pos,
        "warnings": warnings + ([] if PAYER_ID in pos or comp else [NO_PAYER_ID_WARNING]),
        "extracted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "secs": round(time.time() - t0, 1),
    }
    side_tmp = side.with_suffix(".json.part")
    side_tmp.write_text(json.dumps(meta, indent=1))
    os.replace(side_tmp, side)
    log(f"[formulary] {period}: {rows:,} rows, cost {cost:,.2f} in {meta['secs']}s")
    return meta


def read_sidecar(cache, period: str) -> dict:
    out, side = cache_paths(cache, period)
    if not out.exists() or not side.exists():
        raise BuildError(f"no cached lines for {period} in {out.parent} (run without --from-cache)")
    meta = json.loads(side.read_text())
    if meta.get("limited"):
        raise BuildError(f"the cached lines for {period} come from a --limit run; rebuild them")
    if (meta.get("reader_version") or 0) < C.SALES_READER_VERSION:
        raise BuildError(f"the cached lines for {period} were read by an older reader (no PAYER1ID / STRENGTH): "
                         f"rebuild without --from-cache")
    return meta


def cached_periods(cache=None) -> list:
    d = C.cache_dir(cache)
    if not d.is_dir():
        return []
    return sorted(p.stem[len("lines_"):] for p in d.glob("lines_*.parquet")
                  if (d / f"{p.stem}.json").exists())
