"""Classify one month of cached lines and aggregate them into the committed tables.

Task 4 adds two tables: formulary_rule_breach (the lines each per-doctor brand-rule measure of
brand_rules.csv counts, per doctor x material x patient type x payer) and formulary_rules (the
month's rule book: every FORMULARY item of that month's Item Master with its Category letter).
Revenue & margin adds sales_items: every line (consumables too) per item x patient type x
payer, with MRP, and how many of its lines had a blank cost price and their MRP. The payer
drill-down adds payer_group beside payer_bucket in every table that has it, and formulary_payers:
every line per payer (bucket, group, how it was matched, payer id and name). formulary_products
holds the like-for-like product of each drug sold (products.py).

Payers (payer_lookup): a month whose lines carry PAYER1ID is matched by id (classify.
resolve_payer_id), a month without by HCG's name method (classify.resolve_payer). Every line is
also classified by the name method (payer_bucket_name, in the temp table only), so the validation
can set both against HCG's own payer column and recompute HCG's emailed figures.

The classification rules run in Python on the month's DISTINCT keys only (~10k
materials, ~500 payer names, 23 hospitals); DuckDB then joins those small lookups onto
the ~900k cached lines and sums, under a memory limit. Measures: cost = sum
TOTALCOSTPRICE (empty -> 0), mrp = sum TOTALMRP, qty, lines = line count.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import pandas as pd

from app.etl.formulary import classify as K
from app.etl.formulary import config as C
from app.etl.formulary.discover import BuildError
from app.etl.formulary.extract import cache_paths
from app.etl.formulary.products import product_rows

DRUGS_SQL = "category IN ('Onco Drugs', 'Other Drugs')"
# The payer lookup's key on a line: hospital, payer text and payer id (payer_lookup).
PAYER_JOIN = ("p.his_code = coalesce(x.his_code, '') AND p.pkey = coalesce(x.payer1, '') "
              "AND p.pid = coalesce(x.payer1_id, '')")
PAYER_LOOKUP_COLUMNS = ["his_code", "pkey", "pid", "payer_bucket", "payer_group", "payer_match",
                        "payer_bucket_name", "payer_match_name", "payer_norm", "payer_id", "payer_name"]
# not_in_master rows listed in the validation report (the rest are summed in its totals).
NOT_IN_MASTER_LISTED = 200


@dataclass
class MonthResult:
    period: str
    tables: dict                                   # table name -> DataFrame
    doctor_names: pd.DataFrame                     # plant, doctor_id, doctor_name, n
    checks: dict = field(default_factory=dict)     # numbers for the validation report


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{C.DUCKDB_MEMORY_LIMIT}'")
    con.execute(f"SET threads={C.DUCKDB_THREADS}")
    con.execute("SET preserve_insertion_order=false")
    return con


def _material_lookup(con, master, src: str) -> pd.DataFrame:
    keys = con.execute(f"""
        SELECT material, mode(material_desc) AS d, mode(generic_name) AS g,
               mode(manufacturer) AS m
        FROM read_parquet('{src}') GROUP BY material""").df()
    rows = []
    for mat, d, g, m in keys.itertuples(index=False):
        it = master.items.get(mat) if mat else None
        cls = it.formulary_class if it else K.NOT_IN_MASTER
        rows.append({
            "material": mat or "",
            "category": K.category(mat),
            "formulary_class": cls,
            "formulary_group": K.formulary_group(cls),
            "m_desc": (it.material_desc if it and it.material_desc else d),
            "m_generic": (it.minor_group if it and it.minor_group else g),
            "m_manufacturer": (it.manufacturer if it and it.manufacturer else m),
        })
    return pd.DataFrame(rows, columns=["material", "category", "formulary_class",
                                       "formulary_group", "m_desc", "m_generic",
                                       "m_manufacturer"])


def payer_lookup(con, period: str, book, overrides: dict, hosp_df: pd.DataFrame, src: str, *,
                 use_ids: bool) -> pd.DataFrame:
    """One row per distinct (hospital, PAYER1, PAYER1ID) of the month's lines (~600): the
    published bucket, group and match (by id when `use_ids`, else HCG's name method with group
    'Group not available (no payer id)'), the name method's bucket and match (always), the
    payer id and the name to publish (the master's for a matched id, else the HIS text; masked
    when it holds a person's name; None for cash)."""
    keys = con.execute(f"""SELECT DISTINCT coalesce(his_code, '') AS his_code, coalesce(payer1, '') AS pkey,
                                  coalesce(payer1_id, '') AS pid FROM read_parquet('{src}')""").df()
    plant_of = dict(zip(hosp_df["his_code"], hosp_df["plant"]))
    rows = []
    for his, p, pid in keys.itertuples(index=False):
        name_bucket, name_match = K.resolve_payer(p, period, book.names, overrides)
        if use_ids:
            bucket, group, match, payer_id, master_name = K.resolve_payer_id(plant_of.get(his, ""), p, pid, book)
        else:
            bucket, match, payer_id, master_name = name_bucket, name_match, None, None
            group = K.CASH_GROUP if match == K.MATCH_CASH else K.NO_ID_GROUP
        name = None if match == K.MATCH_CASH else (master_name or p.strip())
        rows.append({"his_code": his, "pkey": p, "pid": pid, "payer_bucket": bucket, "payer_group": group,
                     "payer_match": match, "payer_bucket_name": name_bucket, "payer_match_name": name_match,
                     "payer_norm": "" if name_match == K.MATCH_CASH else K.payer_key(p),
                     "payer_id": payer_id, "payer_name": K.mask_payer_name(name, group, payer_id)})
    return pd.DataFrame(rows, columns=PAYER_LOOKUP_COLUMNS)


def _hospital_lookup(con, hospitals: dict, src: str) -> tuple:
    keys = con.execute(f"""
        SELECT coalesce(his_code, '') AS his_code, mode(hospital_name) AS hospital_name,
               count(*) AS n
        FROM read_parquet('{src}') GROUP BY 1""").df()
    rows, unmapped, renamed = [], [], []
    for code, nm, n in keys.itertuples(index=False):
        h = hospitals.get(code)
        if h is None:
            unmapped.append({"his_code": code or None, "location_name": nm, "lines": int(n)})
            continue
        mapped_name = (h.get("his_location_name") or "").strip()
        if mapped_name and nm and mapped_name != nm:
            renamed.append({"his_code": code, "map_name": mapped_name, "data_name": nm})
        rows.append({"his_code": code, "plant": h["sap_plant"], "hosp_name": nm or mapped_name})
    return pd.DataFrame(rows, columns=["his_code", "plant", "hosp_name"]), unmapped, renamed


def _rule_frame(rules) -> pd.DataFrame:
    """One row per (measure, class, payer, patient type) a per-doctor rule counts; '*' = any."""
    rows = [{"measure": r.measure, "formulary_class": c, "payer": p, "ptype": t}
            for r in rules if r.by_doctor for c in sorted(r.classes)
            for p in (sorted(r.payers) if r.payers else ["*"])
            for t in (sorted(r.patient_types) if r.patient_types else ["*"])]
    return pd.DataFrame(rows, columns=["measure", "formulary_class", "payer", "ptype"])


def rule_book(period: str, item_master, sold: set) -> pd.DataFrame:
    """Every FORMULARY item of the month's Item Master: the brand-rule universe of that month."""
    rows = [{"period": period, "material": m, "material_desc": it.material_desc,
             "molecule": it.minor_group, "manufacturer": it.manufacturer,
             "category": K.category(m), "letter": K.rule_letter(it.formulary_class),
             "formulary_class": it.formulary_class, "sold": m in sold}
            for m, it in item_master.items.items()
            if K.formulary_group(it.formulary_class) == "A"]
    return pd.DataFrame(rows, columns=["period", "material", "material_desc", "molecule", "manufacturer",
                                       "category", "letter", "formulary_class", "sold"])


def _hcg_lookup(con, column: str, fn, src: str) -> pd.DataFrame:
    keys = con.execute(f"SELECT DISTINCT coalesce({column}, '') AS k FROM read_parquet('{src}')").df()
    return pd.DataFrame({"k": keys["k"], "v": [fn(k) for k in keys["k"]]})


def _agreement(con, ours: str, lookup: str, column: str, where: str = "TRUE") -> dict:
    """Lines and cost on which our value equals HCG's, overall and per hospital, plus the
    largest disagreeing (ours, HCG) pairs."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE agree AS
        SELECT l.hospital, l.cost, {ours} AS ours, h.v AS hcg,
               coalesce({ours} = h.v, FALSE) AS ok
        FROM l JOIN {lookup} h ON coalesce(l.{column}, '') = h.k
        WHERE {where}""")
    per = con.execute("""
        SELECT hospital, count(*) AS n, count(*) FILTER (WHERE ok) AS n_ok,
               sum(cost) AS c, coalesce(sum(cost) FILTER (WHERE ok), 0) AS c_ok
        FROM agree GROUP BY hospital ORDER BY hospital""").fetchall()
    diffs = con.execute("""
        SELECT ours, hcg, count(*) AS n, sum(cost) AS c FROM agree WHERE NOT ok
        GROUP BY ALL ORDER BY c DESC, n DESC LIMIT 10""").fetchall()

    def block(n, n_ok, c, c_ok):
        return {"lines": int(n), "lines_agree": int(n_ok),
                "lines_pct": _r(K.pct(n_ok, n), 4),
                "cost": _r(c, 2), "cost_agree": _r(c_ok, 2), "cost_pct": _r(K.pct(c_ok, c), 4)}

    tot = [sum(x[i] or 0 for x in per) for i in range(1, 5)]
    out = block(*tot)
    out["by_hospital"] = {h: block(n, n_ok, c, c_ok) for h, n, n_ok, c, c_ok in per}
    out["top_differences"] = [{"ours": o, "hcg": h, "lines": int(n), "cost": _r(c, 2)}
                              for o, h, n, c in diffs]
    return out


def _r(v, nd):
    return None if v is None else round(float(v), nd)


def aggregate_month(period: str, *, cache, item_master, payer_book, overrides: dict,
                    hospitals: dict, has_hcg: bool, use_ids: bool, con=None, rules=()) -> MonthResult:
    """One month's tables and checks. `use_ids`: the month's lines carry PAYER1ID (the sidecar's
    payer_id_source), so payers are matched by id; else by HCG's name method."""
    src_path, _ = cache_paths(cache, period)
    src = str(src_path).replace("'", "''")
    own = con is None
    con = con or connect()
    try:
        mat = _material_lookup(con, item_master, src)
        hosp, unmapped, renamed = _hospital_lookup(con, hospitals, src)
        if unmapped:
            raise BuildError(
                f"{period}: hospital codes not in hospital_map.csv: "
                + ", ".join(f"{u['his_code']} ({u['location_name']}, {u['lines']:,} lines)"
                            for u in unmapped)
                + " — add them to app/data/reference/hospital_map.csv")
        if not use_ids and payer_book.name_sheet is None:
            raise BuildError(f"{period}: the sales lines carry no PAYER1ID, and a month without PAYER1ID "
                             f"needs the payer master's name sheet ('Final after Discussion'), which "
                             f"{payer_book.path.name!r} does not have")
        pay = payer_lookup(con, period, payer_book, overrides, hosp, src, use_ids=use_ids)
        con.register("mat_df", mat)
        con.register("pay_df", pay)
        con.register("hosp_df", hosp)
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE l AS
            SELECT x.period, h.plant, x.his_code AS hospital, h.hosp_name AS hospital_name,
                   x.patient_type, m.category, m.formulary_class, m.formulary_group,
                   p.payer_bucket, p.payer_group, p.payer_match, p.payer_bucket_name,
                   -- text even in a month where every value is None (matched by name)
                   p.payer_match_name, p.payer_norm, CAST(p.payer_id AS VARCHAR) AS payer_id,
                   CAST(p.payer_name AS VARCHAR) AS payer_name,
                   CASE WHEN x.doctor_id IS NULL THEN '{C.UNKNOWN_DOCTOR_ID}' ELSE x.doctor_id END
                       AS doctor_id,
                   CASE WHEN x.doctor_id IS NULL THEN NULL ELSE x.doctor_name END AS doctor_name,
                   m.material, m.m_desc AS material_desc, m.m_generic AS generic_name,
                   m.m_manufacturer AS manufacturer,
                   coalesce(x.total_cost, 0) AS cost, coalesce(x.total_mrp, 0) AS mrp,
                   coalesce(x.qty, 0) AS qty,
                   -- a blank TOTALCOSTPRICE counts as cost 0 (HCG's sheet does the same); the
                   -- flag lets revenue say how much MRP has no cost price behind it
                   x.total_cost IS NULL AS cost_missing,
                   x.hcg_category, x.hcg_payer, x.hcg_segment
            FROM read_parquet('{src}') x
            JOIN mat_df m ON m.material = coalesce(x.material, '')
            JOIN pay_df p ON {PAYER_JOIN}
            JOIN hosp_df h ON h.his_code = coalesce(x.his_code, '')""")

        summary = con.execute("""
            SELECT period, plant, hospital, hospital_name, patient_type, category,
                   payer_bucket, payer_group, formulary_class, formulary_group,
                   round(sum(cost), 2) AS cost, round(sum(mrp), 2) AS mrp,
                   sum(qty) AS qty, count(*) AS lines
            FROM l GROUP BY ALL""").df()
        by_doctor = con.execute(f"""
            SELECT period, plant, hospital, hospital_name, patient_type, category,
                   payer_bucket, payer_group, formulary_group, doctor_id,
                   round(sum(cost), 2) AS cost, sum(qty) AS qty, count(*) AS lines
            FROM l WHERE {DRUGS_SQL} GROUP BY ALL""").df()
        by_item = con.execute(f"""
            SELECT period, plant, hospital, hospital_name, patient_type, payer_bucket, payer_group,
                   material, material_desc, generic_name, manufacturer, category,
                   formulary_class, formulary_group,
                   round(sum(cost), 2) AS cost, sum(qty) AS qty, count(*) AS lines
            FROM l WHERE {DRUGS_SQL} GROUP BY ALL""").df()
        doctor_item = con.execute(f"""
            SELECT period, plant, hospital, payer_bucket, payer_group, doctor_id, material, material_desc,
                   formulary_class, formulary_group,
                   round(sum(cost), 2) AS cost, sum(qty) AS qty, count(*) AS lines
            FROM l WHERE {DRUGS_SQL} AND formulary_group IN ('B', 'C') GROUP BY ALL""").df()
        # Task 4: the per-doctor brand-rule measures. A line can count in more than one
        # measure (e.g. GOV R-OPD on an inpatient), so totals are per measure, never summed.
        con.register("rule_df", _rule_frame(rules))
        rule_breach = con.execute(f"""
            SELECT r.measure, l.period, l.plant, l.hospital, l.hospital_name, l.patient_type,
                   l.payer_bucket, l.payer_group, l.category, l.doctor_id, l.material, l.material_desc,
                   l.generic_name, l.formulary_class,
                   round(sum(l.cost), 2) AS cost, sum(l.qty) AS qty, count(*) AS lines
            FROM l JOIN rule_df r ON r.formulary_class = l.formulary_class
                 AND (r.payer = '*' OR r.payer = l.payer_bucket)
                 AND (r.ptype = '*' OR r.ptype = l.patient_type)
            WHERE {DRUGS_SQL} GROUP BY ALL""").df()
        # Revenue & margin and the sales export: every category, MRP beside cost. No doctor,
        # bill or patient column: the grain stops at item x patient type x payer group.
        sales_items = con.execute("""
            SELECT period, plant, hospital, hospital_name, patient_type, payer_bucket, payer_group,
                   material, material_desc, generic_name, manufacturer, category,
                   formulary_class, formulary_group,
                   round(sum(cost), 2) AS cost, round(sum(mrp), 2) AS mrp,
                   sum(qty) AS qty, count(*) AS lines,
                   count(*) FILTER (WHERE cost_missing) AS cost_missing_lines,
                   round(coalesce(sum(mrp) FILTER (WHERE cost_missing), 0), 2) AS mrp_cost_missing
            FROM l GROUP BY ALL""").df()
        # The payer drill-down's last level: every line, per payer. A payer is its id, or its
        # name where it has none (a month matched by name, a credit bill without an id); one name
        # per payer, the most frequent spelling.
        payers = con.execute("""
            SELECT period, plant, hospital, hospital_name, patient_type, category, payer_bucket,
                   payer_group, payer_match, payer_id, mode(payer_name) AS payer_name, formulary_group,
                   round(sum(cost), 2) AS cost, round(sum(mrp), 2) AS mrp, sum(qty) AS qty,
                   count(*) AS lines
            FROM l GROUP BY period, plant, hospital, hospital_name, patient_type, category, payer_bucket,
                            payer_group, payer_match, payer_id, coalesce(payer_id, payer_norm),
                            formulary_group""").df()
        book = rule_book(period, item_master, set(mat["material"]))
        strengths = dict(con.execute(f"""
            SELECT material, mode(strength) FROM read_parquet('{src}')
            WHERE material IS NOT NULL AND strength IS NOT NULL GROUP BY material""").fetchall())
        products = product_rows(period, mat, strengths)
        # spellings of each doctor's name on drug lines, for the most-frequent-name rule
        doctor_names = con.execute(f"""
            SELECT plant, doctor_id, doctor_name, count(*) AS n
            FROM l WHERE {DRUGS_SQL} AND doctor_name IS NOT NULL GROUP BY ALL""").df()

        checks = {
            "published_lines": int(con.execute("SELECT count(*) FROM l").fetchone()[0]),
            "drugs": dict(zip(
                ("lines", "not_in_master_lines", "not_in_master_cost"),
                con.execute(f"""
                    SELECT count(*), count(*) FILTER (WHERE formulary_class = '{K.NOT_IN_MASTER}'),
                           coalesce(sum(cost) FILTER (WHERE formulary_class = '{K.NOT_IN_MASTER}'), 0)
                    FROM l WHERE {DRUGS_SQL}""").fetchone())),
            "unclassified_lines": int(con.execute(
                f"SELECT count(*) FROM l WHERE category = '{K.UNCLASSIFIED}'").fetchone()[0]),
            "doctor_unknown_drug_lines": int(con.execute(
                f"SELECT count(*) FROM l WHERE {DRUGS_SQL} AND doctor_id = '{C.UNKNOWN_DOCTOR_ID}'"
            ).fetchone()[0]),
            "hospital_names_differ_from_map": renamed,
            "payers": _payer_checks(con, payer_book, overrides),
            # HCG's name method (the old checks, which describe it)
            "unmatched_payers": [{"name": nm, "lines": int(n), "cost": _r(c, 2)}
                                 for nm, n, c in con.execute(f"""
                                     SELECT payer_norm, count(*), sum(cost) FROM l
                                     WHERE payer_match_name = '{K.MATCH_NAME_UNMATCHED}' GROUP BY 1
                                     ORDER BY 3 DESC, 2 DESC LIMIT 50""").fetchall()],
            "unmatched_payer_names": int(con.execute(
                f"SELECT count(DISTINCT payer_norm) FROM l WHERE payer_match_name = '{K.MATCH_NAME_UNMATCHED}'"
            ).fetchone()[0]),
            "used_conflicting_payers": [
                {"name": nm, "lines": int(n), "cost": _r(c, 2)}
                for nm, n, c in con.execute(
                    f"SELECT payer_norm, count(*), sum(cost) FROM l WHERE payer_match_name = '{K.MATCH_NAME_MASTER}' "
                    "AND payer_norm IN (SELECT unnest(?)) GROUP BY 1 ORDER BY 3 DESC",
                    [[c["name"] for c in payer_book.conflicts] or [""]]).fetchall()],
            # HCG's emailed figures (scheme views, brand rules, the payer split) are on the name
            # method's buckets (validate.hcg_method_block): the summary's grain on those buckets
            "hcg_method_summary": con.execute("""
                SELECT plant, patient_type, category, payer_bucket_name AS payer_bucket, formulary_class,
                       round(sum(cost), 2) AS cost, count(*) AS lines
                FROM l GROUP BY ALL""").df(),
        }
        if has_hcg:
            con.register("hcg_cat", _hcg_lookup(con, "hcg_category", K.hcg_class, src))
            con.register("hcg_pay", _hcg_lookup(con, "hcg_payer", K.norm_bucket, src))
            con.register("hcg_seg", _hcg_lookup(con, "hcg_segment", K.hcg_segment, src))
            seg_case = ("CASE category WHEN 'Onco Drugs' THEN 'Onco' WHEN 'Other Drugs' "
                        "THEN 'Non-Onco' WHEN 'Consumables' THEN 'Consumables' END")
            checks["agreement"] = {
                "category": _agreement(con, "formulary_class", "hcg_cat", "hcg_category"),
                "payer": _agreement(con, "payer_bucket", "hcg_pay", "hcg_payer"),
                "payer_name_method": _agreement(con, "payer_bucket_name", "hcg_pay", "hcg_payer"),
                "segment": _agreement(con, seg_case, "hcg_seg", "hcg_segment"),
            }
        return MonthResult(period, {C.SUMMARY: summary, C.BY_DOCTOR: by_doctor,
                                    C.BY_ITEM: by_item, C.DOCTOR_ITEM: doctor_item,
                                    C.RULE_BREACH: rule_breach, C.RULE_BOOK: book,
                                    C.SALES_ITEMS: sales_items, C.PAYERS: payers,
                                    C.PRODUCTS: products},
                           doctor_names, checks)
    finally:
        if own:
            con.close()


def _payer_checks(con, book, overrides: dict) -> dict:
    """The payer block of the validation report, on temp table l: how lines were matched, the
    credit lines' match per unit, the lines not in the payer master (HCG's follow-up list), the
    groups, what moved from the name method and why, the category choices used, and how the
    payer_overrides.csv names fall under the ids."""
    def rows(sql, params=()):
        return con.execute(sql, params).fetchall()

    credit = "payer_match <> 'cash'"
    nim = f"payer_bucket = '{K.NOT_IN_PAYER_MASTER}'"
    matched = f"payer_match IN ('{K.MATCH_CUSTOMER}', '{K.MATCH_AGREEMENT}')"
    total_credit = con.execute(f"SELECT count(*), coalesce(sum(cost), 0) FROM l WHERE {credit}").fetchone()
    choices = [(e.plant, e.customer_id, e.name, e.bucket) for e in book.customers.values()
               if len(e.categories) > 1 and e.bucket]
    con.register("choice_df", pd.DataFrame(choices, columns=["plant", "customer_id", "name", "bucket"]))
    over = [(k, lo, hi, b) for k, spans in overrides.items() for lo, hi, b in spans]
    con.register("override_df", pd.DataFrame(over, columns=["payer_norm", "from_period", "to_period", "bucket"]))
    return {
        "by_match": {m: {"label": K.MATCH_LABELS.get(m, m), "lines": int(n), "cost": _r(c, 2), "ids": int(k)}
                     for m, n, c, k in rows("""SELECT payer_match, count(*), sum(cost), count(DISTINCT payer_id)
                                               FROM l GROUP BY 1 ORDER BY 1""")},
        "credit": {"lines": int(total_credit[0]), "cost": _r(total_credit[1], 2)},
        "by_unit": [{"plant": p, "credit_lines": int(n), "credit_cost": _r(c, 2), "matched_lines": int(mn),
                     "matched_cost": _r(mc, 2), "matched_lines_pct": _r(K.pct(mn, n), 2),
                     "matched_cost_pct": _r(K.pct(mc, c), 2), "not_in_master_cost": _r(nc, 2)}
                    for p, n, c, mn, mc, nc in rows(f"""
                        SELECT plant, count(*), sum(cost), count(*) FILTER (WHERE {matched}),
                               coalesce(sum(cost) FILTER (WHERE {matched}), 0),
                               coalesce(sum(cost) FILTER (WHERE {nim}), 0)
                        FROM l WHERE {credit} GROUP BY 1 ORDER BY 1""")],
        "not_in_master": [{"plant": p, "payer_id": pid, "payer_name": nm, "match": m, "lines": int(n),
                           "cost": _r(c, 2)}
                          for p, pid, nm, m, n, c in rows(f"""
                              SELECT plant, payer_id, mode(payer_name), payer_match, count(*), sum(cost)
                              FROM l WHERE {nim}
                              GROUP BY plant, payer_id, coalesce(payer_id, payer_norm), payer_match
                              ORDER BY 6 DESC, 5 DESC LIMIT {NOT_IN_MASTER_LISTED}""")],
        "not_in_master_total": dict(zip(("lines", "cost", "payers"), (
            lambda r: (int(r[0]), _r(r[1], 2), int(r[2])))(con.execute(f"""
                SELECT count(*), coalesce(sum(cost), 0), count(DISTINCT coalesce(payer_id, payer_norm))
                FROM l WHERE {nim}""").fetchone()))),
        "by_group": [{"bucket": b, "group": g, "lines": int(n), "cost": _r(c, 2),
                      "share_of_credit_pct": _r(K.pct(c, total_credit[1]), 2)}
                     for b, g, n, c in rows(f"""SELECT payer_bucket, payer_group, count(*), sum(cost) FROM l
                                               WHERE {credit} GROUP BY 1, 2 ORDER BY 1, 4 DESC""")],
        "moved_from_name_method": [{"name_bucket": a, "bucket": b, "name_match": m, "lines": int(n),
                                    "cost": _r(c, 2)}
                                   for a, b, m, n, c in rows("""
                                       SELECT payer_bucket_name, payer_bucket, payer_match_name, count(*), sum(cost)
                                       FROM l WHERE payer_bucket <> payer_bucket_name
                                       GROUP BY 1, 2, 3 ORDER BY 5 DESC""")],
        "category_choices_used": [{"plant": p, "customer_id": cid, "name": nm, "bucket": b, "lines": int(n),
                                   "cost": _r(c, 2)}
                                  for p, cid, nm, b, n, c in rows(f"""
                                      SELECT d.plant, d.customer_id, d.name, d.bucket, count(l.cost),
                                             coalesce(sum(l.cost), 0)
                                      FROM choice_df d LEFT JOIN l ON l.plant = d.plant AND l.payer_id = d.customer_id
                                           AND l.payer_match = '{K.MATCH_CUSTOMER}'
                                      GROUP BY 1, 2, 3, 4 ORDER BY 1, 2""")],
        "overrides_vs_ids": [{"name": k, "override_bucket": ob, "plant": p, "id_bucket": b, "id_group": g,
                              "lines": int(n), "cost": _r(c, 2)}
                             for k, ob, p, b, g, n, c in rows(f"""
                                 SELECT l.payer_norm, o.bucket, l.plant, l.payer_bucket, l.payer_group, count(*),
                                        sum(l.cost)
                                 FROM l JOIN override_df o ON o.payer_norm = l.payer_norm
                                      AND (o.from_period IS NULL OR l.period >= o.from_period)
                                      AND (o.to_period IS NULL OR l.period <= o.to_period)
                                 WHERE l.payer_match NOT LIKE 'name_%' AND l.payer_match <> 'cash'
                                 GROUP BY 1, 2, 3, 4, 5 ORDER BY 7 DESC""")],
    }


def doctor_name_map(counts: pd.DataFrame) -> dict:
    """(plant, doctor_id) -> the most frequent spelling (ties: alphabetical)."""
    if counts.empty:
        return {}
    c = (counts.groupby(["plant", "doctor_id", "doctor_name"], as_index=False)["n"].sum()
               .sort_values(["plant", "doctor_id", "n", "doctor_name"],
                            ascending=[True, True, False, True]))
    c = c.drop_duplicates(["plant", "doctor_id"])
    return {(p, d): n for p, d, n in zip(c["plant"], c["doctor_id"], c["doctor_name"])}


def apply_doctor_names(df: pd.DataFrame, names: dict) -> pd.DataFrame:
    """Write doctor_name next to doctor_id. Blank doctor -> 'Not recorded'."""
    keys = list(zip(df["plant"], df["doctor_id"]))
    df = df.copy()
    pos = list(df.columns).index("doctor_id") + 1
    if "doctor_name" in df.columns:
        df = df.drop(columns="doctor_name")
    df.insert(pos, "doctor_name", [names.get(k) or C.UNKNOWN_DOCTOR_NAME for k in keys])
    return df


def payer_name_map(payers: pd.DataFrame) -> dict:
    """(plant, payer_id) -> the most frequent name of that payer over formulary_payers rows
    (weighted by lines; ties: alphabetical), so a payer keeps one name across months."""
    d = payers[payers["payer_id"].notna() & payers["payer_name"].notna()]
    if d.empty:
        return {}
    c = (d.groupby(["plant", "payer_id", "payer_name"], as_index=False)["lines"].sum()
          .sort_values(["plant", "payer_id", "lines", "payer_name"], ascending=[True, True, False, True])
          .drop_duplicates(["plant", "payer_id"]))
    return {(p, i): n for p, i, n in zip(c["plant"], c["payer_id"], c["payer_name"])}


def apply_payer_names(df: pd.DataFrame, names: dict) -> pd.DataFrame:
    """formulary_payers with one name per (plant, payer_id); rows without an id keep theirs."""
    df = df.copy()
    keys = list(zip(df["plant"], df["payer_id"]))
    df["payer_name"] = [names.get(k, n) for k, n in zip(keys, df["payer_name"])]
    return df
