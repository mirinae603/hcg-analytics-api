"""HCG's Item Master and payer master, and our committed reference files (hospital_map.csv,
payer_overrides.csv, payer_category_choices.csv, brand_rules.csv)."""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.etl.formulary import classify as K
from app.etl.formulary import config as C
from app.etl.formulary import excel as X
from app.etl.formulary.discover import BuildError


@dataclass
class Item:
    formulary_class: str
    material_desc: str | None
    minor_group: str | None
    manufacturer: str | None


@dataclass
class ItemMaster:
    path: Path
    flag_column: str
    items: dict = field(default_factory=dict)      # material code -> Item

    def __len__(self):
        return len(self.items)


def load_item_master(path) -> ItemMaster:
    """Sheet1, header on row 1: Material (or 'Material code', HCG's header from the June-26
    re-issue), Material Description, Minor Group, Manufacturer, 'Formulary' or 'Formulary
    flagging', Category, Material type. Codes are Excel floats. Every column is looked up by
    name, so extra columns (the re-issue's empty 'MNC') are ignored."""
    path = Path(path)
    with X.Workbook(path) as wb:
        sheet = C.ITEM_MASTER_SHEET if C.ITEM_MASTER_SHEET in wb.sheet_names else wb.sheet_names[0]
        rows = wb.rows(sheet)
        _, hdr = X.find_header(rows, [C.ITEM_MASTER_CODE_HEADERS, "CATEGORY"])
        if hdr is None:
            raise BuildError(f"{path.name}: no header row with Material (or Material code) "
                             f"and Category")
        flag_cols = [i for i, h in enumerate(hdr) if h.startswith("FORMULARY")]
        if not flag_cols:
            raise BuildError(f"{path.name}: no column whose header starts with 'Formulary'")
        i_flag = flag_cols[0]

        i_code, i_cat = X.first_index(hdr, C.ITEM_MASTER_CODE_HEADERS), hdr.index("CATEGORY")
        i_desc = X.first_index(hdr, ("MATERIAL DESCRIPTION",))
        i_group = X.first_index(hdr, ("MINOR GROUP",))
        i_mfr = X.first_index(hdr, ("MANUFACTURER",))
        m = ItemMaster(path=path, flag_column=hdr[i_flag])

        def get(r, i):
            return r[i] if i is not None and i < len(r) else None

        for r in rows:
            if not r:
                continue
            code = X.code(get(r, i_code))
            if not code:
                continue
            try:
                cls = K.formulary_class(X.text(get(r, i_flag)) or "", get(r, i_cat))
            except ValueError as e:
                raise BuildError(f"{path.name}: material {code}: {e}") from None
            old = m.items.get(code)
            if old is not None and old.formulary_class != cls:
                raise BuildError(f"{path.name}: material {code} listed twice with different "
                                 f"classes ({old.formulary_class}, {cls})")
            m.items[code] = Item(cls, X.text(get(r, i_desc)), X.name(get(r, i_group)),
                                 X.name(get(r, i_mfr)))
    if not m.items:
        raise BuildError(f"{path.name}: the Item Master read 0 rows")
    return m


@dataclass(frozen=True)
class BrandRule:
    """One measure of brand_rules.csv: sales of these classes, to these payers (None = any)
    and patient types (None = both), are a breach / a watched figure / information."""
    measure: str
    label: str
    classes: frozenset
    payers: frozenset | None
    patient_types: frozenset | None
    verdict: str
    by_doctor: bool                 # published per doctor x material (formulary_rule_breach)
    alternatives: frozenset         # letters that count as an acceptable alternative brand
    rule_ref: str
    note: str

    def as_dict(self) -> dict:
        return {"measure": self.measure, "label": self.label, "classes": sorted(self.classes),
                "payers": sorted(self.payers) if self.payers else ["*"],
                "patient_types": sorted(self.patient_types) if self.patient_types else ["*"],
                "verdict": self.verdict, "by_doctor": self.by_doctor,
                "alternatives": sorted(self.alternatives), "rule_ref": self.rule_ref,
                "note": self.note}


def _list(v) -> list:
    return [x.strip() for x in str(v or "").split(";") if x.strip()]


def load_brand_rules(ref_dir=None) -> list:
    """brand_rules.csv -> [BrandRule]. HCG's guidelines say which brands are wrong for which
    patients; the file holds them as data so HCG's answers change one file, not the code.
    A missing file means no brand-rule measures."""
    path = C.reference_dir(ref_dir) / C.BRAND_RULES_FILE
    if not path.exists():
        return []
    out, seen = [], set()
    with open(path, newline="", encoding="utf-8") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            key = (row.get("measure") or "").strip()
            where = f"{path.name} line {n}"
            if not key or key in seen:
                raise BuildError(f"{where}: needs a unique measure name")
            seen.add(key)
            classes = []
            for c in _list(row.get("classes")):
                cls = K.rule_class(c)
                if cls is None:
                    raise BuildError(f"{where}: {c!r} is not a formulary class (FORMULARY + one of "
                                     f"{', '.join(K.LETTERS)}, OUT OF FORMULARY or NON FORMULARY)")
                classes.append(cls)
            if not classes:
                raise BuildError(f"{where}: needs at least one class")
            payers = [K.norm_bucket(p) or p for p in _list(row.get("payers"))]
            if payers != ["*"] and (not payers or any(p not in K.PAYER_BUCKETS for p in payers)):
                raise BuildError(f"{where}: payers must be * or ; separated {', '.join(K.PAYER_BUCKETS)}")
            types = [t.upper() for t in _list(row.get("patient_types"))]
            if types != ["*"] and (not types or any(t not in ("IP", "OP") for t in types)):
                raise BuildError(f"{where}: patient_types must be *, IP, OP or IP;OP")
            verdict = (row.get("verdict") or "").strip().lower()
            if verdict not in K.VERDICTS:
                raise BuildError(f"{where}: verdict must be one of {', '.join(K.VERDICTS)}")
            by_doctor = (row.get("by_doctor") or "").strip().lower()
            if by_doctor not in ("yes", "no"):
                raise BuildError(f"{where}: by_doctor must be yes or no")
            alts = [K.canonical_category(a) for a in _list(row.get("alternatives"))]
            bad = [a for a in alts if a not in K.LETTERS]
            if bad:
                raise BuildError(f"{where}: unknown alternative letters {bad}")
            out.append(BrandRule(
                measure=key, label=(row.get("label") or key).strip(), classes=frozenset(classes),
                payers=None if payers == ["*"] else frozenset(payers),
                patient_types=None if types == ["*"] else frozenset(types), verdict=verdict,
                by_doctor=by_doctor == "yes", alternatives=frozenset(alts),
                rule_ref=(row.get("rule_ref") or "").strip(), note=(row.get("note") or "").strip()))
    return out


@dataclass(frozen=True)
class PayerEntry:
    """One payer of the id sheet: a customer (all its rows at one unit) or one agreement row."""
    customer_id: str
    agreement_id: Optional[str]     # None on a customer-level entry
    plant: str
    name: str                       # CUSTOMERNAME (the customer's most frequent spelling)
    group: str                      # 'Payer Group Mapping', whitespace-collapsed
    bucket: Optional[str]           # CASH(TPA) / GOV; None: '#N/A' only, or two categories unchosen
    categories: frozenset           # the categories its rows carry, '#N/A' left out


@dataclass
class PayerBook:
    """HCG's payer master: the id sheet keyed (unit, id), and the name sheet of the name method."""
    path: Path
    id_sheet: str
    name_sheet: Optional[str]
    rows: int                       # id-sheet rows read
    customers: dict                 # (plant, customer_id) -> PayerEntry
    agreements: dict                # (plant, agreement_id) -> PayerEntry (that row's own category)
    names: dict                     # name sheet: normalised CUSTOMERNAME -> bucket of its first row
    conflicts: list                 # name sheet: names whose rows map to more than one bucket
    name_rows: int = 0              # name-sheet rows read
    bucket_column: Optional[str] = None     # the name sheet's 'Final after Discussion ...' header
    report: dict = field(default_factory=dict)


def _payer_sheets(wb, path: Path) -> tuple:
    """(id sheet, its header row, header; name sheet or None, its header row, header), found by
    header: exactly one sheet must hold every PAYER_ID_HEADERS column; the name sheet holds
    PAYER_NAME_HEADERS and one 'Final after Discussion' column."""
    ids, names = [], []
    for sh in wb.sheet_names:
        i, hdr = X.find_header(wb.rows(sh), list(C.PAYER_ID_HEADERS.values()))
        if hdr is not None:
            ids.append((sh, i, hdr))
            continue
        i, hdr = X.find_header(wb.rows(sh), list(C.PAYER_NAME_HEADERS))
        if hdr is not None and any(h.startswith(C.PAYER_BUCKET_PREFIX) for h in hdr):
            names.append((sh, i, hdr))
    if len(ids) != 1:
        raise BuildError(f"{path.name}: expected exactly one sheet with {', '.join(C.PAYER_ID_HEADERS.values())}, "
                         f"found {[s for s, _, _ in ids] or 'none'} among {wb.sheet_names}")
    if len(names) > 1:
        raise BuildError(f"{path.name}: more than one payer name sheet ('Final after Discussion'): "
                         f"{[s for s, _, _ in names]}")
    return ids[0], (names[0] if names else (None, None, None))


def _name_sheet(rows, hdr: list, path: Path) -> tuple:
    """HCG's name method on the name sheet: (names, conflicts, rows read, bucket column)."""
    cols = [i for i, h in enumerate(hdr) if h.startswith(C.PAYER_BUCKET_PREFIX)]
    if len(cols) != 1:
        raise BuildError(f"{path.name}: expected exactly one column starting with "
                         f"'Final after Discussion', found {len(cols)}")
    i_name, i_b = hdr.index("CUSTOMERNAME"), cols[0]
    pairs, n = [], 0
    for r in rows:
        nm = r[i_name] if r and i_name < len(r) else None
        if X.text(nm) is None:
            continue
        raw_b = r[i_b] if i_b < len(r) else None
        b = K.norm_bucket(raw_b)
        if b is None and X.text(raw_b) is not None:
            raise BuildError(f"{path.name}: unknown bucket {raw_b!r} for payer {nm!r}")
        pairs.append((nm, b))
        n += 1
    names, conflicts = K.first_row_buckets(pairs)
    if not names:
        raise BuildError(f"{path.name}: the payer name sheet read 0 payer rows")
    return names, sorted(conflicts, key=lambda c: c["name"]), n, hdr[i_b]


def _most_frequent(values) -> str:
    """The most frequent value (ties: alphabetical)."""
    return sorted(Counter(values).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def load_payer_book(path, choices: Optional[dict] = None) -> PayerBook:
    """HCG's payer master workbook. The id sheet's rows: Unit Code (HCG's 'Nill' rows, units
    outside the dashboard, are counted and skipped), CUSTOMERID, AGREEMENTID, CUSTOMERNAME,
    'Payer Group Mapping' and 'Payer Category Type' (CASH(TPA), GOV, or HCG's one '#N/A').

    A customer is keyed (unit, CUSTOMERID) with its one group (two groups stop the build) and
    its bucket: its one category; for a customer under both CASH(TPA) and GOV, its row in
    payer_category_choices.csv (`choices`, (unit, customer id) -> bucket), else None (reported);
    None also for a customer whose rows all say '#N/A'. An agreement is keyed (unit,
    AGREEMENTID) with its own row's category and group. Ids are never keyed across units."""
    path = Path(path)
    choices = choices or {}
    with X.Workbook(path) as wb:
        (id_sheet, id_row, hdr), (name_sheet, name_row, name_hdr) = _payer_sheets(wb, path)
        col = {k: hdr.index(h) for k, h in C.PAYER_ID_HEADERS.items()}
        width = max(col.values()) + 1
        seen, rows, nill, duplicates = set(), [], 0, 0
        it = wb.rows(id_sheet)
        for _ in range(id_row + 1):
            next(it)
        for n, r in enumerate(it, start=id_row + 2):
            if not r or all(X.text(v) is None for v in r):
                continue
            r = list(r) + [None] * (width - len(r))
            plant = (X.text(r[col["unit"]]) or "").upper()
            if not plant or plant in C.PAYER_UNIT_NONE:
                nill += 1
                continue
            cid, aid = X.code(r[col["customer_id"]]), X.code(r[col["agreement_id"]])
            if cid is None:
                raise BuildError(f"{path.name} sheet {id_sheet!r} row {n}: no CUSTOMERID")
            try:
                category = K.norm_category(r[col["category"]])
            except ValueError as e:
                raise BuildError(f"{path.name} sheet {id_sheet!r} row {n}: {e}") from None
            group = K.norm_group(r[col["group"]])
            if group is None:
                raise BuildError(f"{path.name} sheet {id_sheet!r} row {n}: no Payer Group Mapping")
            row = (plant, cid, aid, X.text(r[col["customer_name"]]) or cid, group, category)
            if row in seen:
                duplicates += 1
                continue
            seen.add(row)
            rows.append(row)
        if name_sheet is not None:
            it = wb.rows(name_sheet)
            for _ in range(name_row + 1):
                next(it)
            names, conflicts, name_rows, bucket_column = _name_sheet(it, name_hdr, path)
        else:
            names, conflicts, name_rows, bucket_column = {}, [], 0, None
    if not rows:
        raise BuildError(f"{path.name}: the payer master's id sheet {id_sheet!r} read 0 rows")

    by_customer: dict = {}
    for row in rows:
        by_customer.setdefault(row[:2], []).append(row)
    customers, dual, category_na = {}, [], []
    for (plant, cid), rs in by_customer.items():
        groups = {r[4] for r in rs}
        if len(groups) > 1:
            raise BuildError(f"{path.name}: customer {cid} at {plant} has two payer groups {sorted(groups)}")
        name = _most_frequent(r[3] for r in rs)
        cats = frozenset(r[5] for r in rs if r[5] is not None)
        if len(cats) == 1:
            bucket = next(iter(cats))
        elif len(cats) > 1:
            bucket = choices.get((plant, cid))
            dual.append({"plant": plant, "customer_id": cid, "name": name, "categories": sorted(cats),
                         "choice": bucket})
        else:
            bucket = None
            category_na.append({"plant": plant, "customer_id": cid, "name": name, "group": rs[0][4]})
        customers[(plant, cid)] = PayerEntry(cid, None, plant, name, rs[0][4], bucket, cats)
    agreements: dict = {}
    for plant, cid, aid, name, group, category in rows:
        if aid is None:
            continue
        old = agreements.get((plant, aid))
        if old is not None and (old.bucket != category or old.group != group):
            raise BuildError(f"{path.name}: agreement {aid} at {plant} is listed twice with different "
                             f"categories or groups")
        cats = frozenset({category} - {None})
        agreements[(plant, aid)] = PayerEntry(cid, aid, plant, customers[(plant, cid)].name, group, category, cats)
    customer_ids = {cid for _, cid in customers}
    report = {
        "duplicates": duplicates, "nill_rows": nill,
        "na_rows": sum(1 for r in rows if r[5] is None),
        "category_na": sorted(category_na, key=lambda c: (c["plant"], c["customer_id"])),
        "dual_category": sorted(dual, key=lambda c: (c["plant"], c["customer_id"])),
        "id_overlap": len(customer_ids & {aid for _, aid in agreements}),
        "groups": [{"bucket": b, "group": g, "customers": n} for (b, g), n in
                   sorted(Counter((e.bucket or K.NOT_IN_PAYER_MASTER, e.group) for e in customers.values()).items())],
        "choices_not_needed": sorted(f"{p}:{c}" for p, c in choices if (p, c) not in
                                     {(d["plant"], d["customer_id"]) for d in dual}),
    }
    return PayerBook(path=path, id_sheet=id_sheet, name_sheet=name_sheet, rows=len(rows) + duplicates,
                     customers=customers, agreements=agreements, names=names, conflicts=conflicts,
                     name_rows=name_rows, bucket_column=bucket_column, report=report)


def load_payer_category_choices(ref_dir=None) -> dict:
    """payer_category_choices.csv -> {(unit code, customer id): bucket}: the category of a
    customer the payer master lists under both CASH(TPA) and GOV. A credit customer, so CASH is
    not a choice. A missing file means no choice (such customers go to NOT IN PAYER MASTER)."""
    path = C.reference_dir(ref_dir) / C.PAYER_CATEGORY_CHOICES_FILE
    if not path.exists():
        return {}
    out: dict = {}
    allowed = [b for b in K.PAYER_BUCKETS if b != K.CASH]
    with open(path, newline="", encoding="utf-8") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            plant = (row.get("unit_code") or "").strip().upper()
            cid = K.norm_code((row.get("customer_id") or "").strip())
            bucket = K.norm_bucket(row.get("bucket"))
            if not plant or not cid or bucket not in allowed or not (row.get("source") or "").strip():
                raise BuildError(f"{path.name} line {n}: needs unit_code, customer_id, a bucket in "
                                 f"{', '.join(allowed)} and a source")
            if (plant, cid) in out:
                raise BuildError(f"{path.name} line {n}: {plant} customer {cid} is listed twice")
            out[(plant, cid)] = bucket
    return out


def load_payer_overrides(ref_dir=None) -> dict:
    """payer_overrides.csv -> {normalised name: [(from, to, bucket), ...]}. Blank bounds
    are open. Two rows for one name must not cover the same month."""
    path = C.reference_dir(ref_dir) / C.PAYER_OVERRIDES_FILE
    if not path.exists():
        return {}
    out: dict = {}
    with open(path, newline="", encoding="utf-8") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            k = K.payer_key(row.get("payer_name"))
            b = K.norm_bucket(row.get("bucket"))
            lo = (row.get("from_period") or "").strip() or None
            hi = (row.get("to_period") or "").strip() or None
            if not k or b is None:
                raise BuildError(f"{path.name} line {n}: needs payer_name and a bucket in "
                                 f"{', '.join(K.PAYER_BUCKETS)}")
            for p in (lo, hi):
                if p is not None and not K.is_period(p):
                    raise BuildError(f"{path.name} line {n}: period {p!r} is not YYYY-MM")
            if lo and hi and lo > hi:
                raise BuildError(f"{path.name} line {n}: from_period is after to_period")
            for olo, ohi, _ in out.get(k, ()):
                if (lo is None or ohi is None or lo <= ohi) and (hi is None or olo is None or olo <= hi):
                    raise BuildError(f"{path.name} line {n}: overlaps another row for {k!r}")
            out.setdefault(k, []).append((lo, hi, b))
    return out


def load_hospital_map(ref_dir=None) -> dict:
    """hospital_map.csv -> {his_code: row dict}. his_code is the invoice prefix (KABHK)."""
    path = C.reference_dir(ref_dir) / C.HOSPITAL_MAP_FILE
    if not path.exists():
        raise BuildError(f"hospital map not found: {path}")
    out: dict = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = (row.get("his_code") or "").strip().upper()
            plant = (row.get("sap_plant") or "").strip().upper()
            if not k:
                continue
            if not plant:
                raise BuildError(f"{path.name}: {k} has no sap_plant")
            if k in out:
                raise BuildError(f"{path.name}: {k} listed twice")
            out[k] = {**row, "his_code": k, "sap_plant": plant}
    plants = [r["sap_plant"] for r in out.values()]
    dup = sorted({p for p in plants if plants.count(p) > 1})
    if dup:
        raise BuildError(f"{path.name}: SAP plant used by more than one hospital: {dup}")
    return out
