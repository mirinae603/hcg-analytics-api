# tests/test_formulary_pipeline.py — the whole formulary build on tiny made-up workbooks.
#
# HCG's real files carry patient data and never enter the repo, so this builds a miniature
# copy of their layout in tmp_path (hash-named top folder, a consolidated sales workbook with
# a Raw sheet carrying PAYER1ID, a pivot sheet and the WS sheet with HCG's lookup columns, an
# Item Master, a payer master with its id sheet and HCG's old name sheet, neither of them first)
# and runs the real build into tmp folders. August is matched by payer id (PAYER1ID from the
# Raw sheet by row position); July, written without PAYER1ID, by HCG's name method. It checks the numbers, that nothing line-level or patient-level is published, and
# the abort rules. Every directory is passed explicitly: nothing here touches app/data.
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

from app.etl.formulary import config as C
from app.etl.formulary.build import build, main
from app.etl.formulary.discover import BuildError, discover, skip_reason

DASH = "Formulary Compliance and Spend Analysis Dashboard data"
LINE_COLS = ["Type", "LOCATIONNAME", "SALESINVOICENO", "SALESDATE", "UHID", "IP_OPNUMBER",
             "BILLCATEGORY", "PATNAME", "TREATINGDOCID", "TREATINGDOCNAME", "MATERIALCODE",
             "MATERIALLINEITEM", "BRANDNAME", "QTY", "MRP", "TOTALMRP", "COSTPRICE",
             "TOTALCOSTPRICE", "PAYER1", "BATCHCODE", "EXPIRYDATE", "LOCATIONID", "GENERICNAME",
             "ISSUECODE", "MANUFACTURERNAME"]
HCG_COLS = ["FY 26-27 - CATEGORY",
            "payer as per updated Master sheet as per credit controle team-New",
            "payer+category as per updated Master sheet", "Onco/Non Onco"]
KR, DR = ("KABHK", "HCG KR, Bangalore"), ("KABHD", "HCG DR, Bangalore")

# Item Master: code -> (flag, category). Codes are written as floats, like HCG's file.
MASTER = {
    101001: ("FORMULARY", "R"),
    101002: ("OUT OF FORMULARY", None),
    101003: ("FORMULARY", "P"),
    101004: ("NON FORMULARY", None),
    201001: ("NON FORMULARY", None),
    201002: ("FORMULARY", "P-0PD"),          # typo, published as FORMULARYP-OPD
    201003: ("FORMULARY", "CONSUMABLE"),     # contrast media: group A
    201004: ("OUT OF FORMULARY", None),
    201005: ("FORMULARY", "R-OPD"),
}
HCG_CLASS = {"101001": "FORMULARYR", "101002": "OUT OF FORMULARY", "101003": "FORMULARYP",
             "101004": "NON FORMULARY", "201001": "NON FORMULARY", "201002": "FORMULARYP-0PD",
             "201003": "FORMULARYCONSUMABLE", "201004": "OUT OF FORMULARY",
             "201005": "FORMULARYR-OPD", "300001": "#N/A"}
SEGMENT = {"1": "A-Onco", "2": "B-Non Onco", "3": "C-Consumables"}

# The payer master's id sheet: (Unit Code, CUSTOMERID, AGREEMENTID, CUSTOMERNAME, Payer Group
# Mapping, Payer Category Type). A 'Nill' row (a unit outside the dashboard) and an exact
# duplicate are counted and skipped.
PAYER_IDS = [
    ("HC05", 1001, 5001, "ECHS", "ECHS", "GOV"),
    ("HC05", 1002, 5002, "SPECIAL STATE SCHEME", "Govt Schemes", "GOV"),
    ("HC05", 1003, 5003, "Central Government Health Scheme (CGHS)", "CGHS", "GOV"),
    ("HC06", 2001, 6001, "ECHS", "ECHS", "GOV"),
    ("HC06", 2002, 6002, "STAR HEALTH INSURANCE", "Insurance(Tpa)", "CASH(TPA)"),
    ("Nill", 9001, 9901, "ELSEWHERE LTD", "Corporate PVT", "CASH(TPA)"),
    ("HC05", 1001, 5001, "ECHS", "ECHS", "GOV"),
]
ID_HEADER = ["LOCATIONID SAP", "Unit Code", "LOCATIONNAME", "CUSTOMERID", "CUSTOMERNAME", "AGREEMENTID",
             "Payer Group Mapping", "Payer Category Type"]
# HCG's old name sheet, in sheet order: (CUSTOMERNAME, Type, Final after Discussion)
PAYERS = [
    ("ECHS", "GOV", "GOV"),
    ("Central Government Health Scheme (CGHS)", "GOV", "CASH(TPA)"),   # first row wins
    ("CENTRAL GOVERNMENT HEALTH SCHEME (CGHS)", "GOV", "GOV"),
    ("STAR HEALTH INSURANCE", "CASH(TPA)", "CASH(TPA)"),
]
OVERRIDES = """payer_name,bucket,from_period,to_period,note
SPECIAL STATE SCHEME,GOV,,,not in Payer Master; set by HCG
STAR HEALTH INSURANCE,GOV,2026-07,2026-07,month-scoped test row
"""
HOSPITAL_MAP = """his_code,his_location_name,his_location_id,sap_plant,sap_plant_name,confidence,note
KABHK,"HCG KR, Bangalore",10107,HC05,"HCG KR, Bangalore",high,test
KABHD,"HCG DR, Bangalore",10108,HC06,"HCG DR, Bangalore",high,test
"""


def L(hosp, typ, code, cost, payer=None, hcg_payer="CASH", doc=("D1", "Dr A"), qty=1, mrp=None,
      day=5, pid=None):
    """One sales line: (hospital, type, material, cost, payer, HCG's payer, doctor, PAYER1ID)."""
    return dict(hosp=hosp, typ=typ, code=code, cost=cost, payer=payer, hcg_payer=hcg_payer,
                doc=doc, qty=qty, mrp=mrp if mrp is not None else (cost or 0) * 1.5, day=day, pid=pid)


LINES = [
    L(KR, "IP", 101001, 1000.0, "ECHS", "GOV", pid=1001),                          # A onco, R, GOV
    L(KR, "IP", 101002, 200.0, None, "CASH"),                                      # B onco
    L(KR, "OP", 201001, 300.0, "Blank ", "CASH", doc=("D2", "Dr B")),              # C non-onco
    L(KR, "IP", 201002, 400.0, "Special  State Scheme", "GOV", doc=("D2", "DR B"),
      pid=5002),                                                                   # A, agreement id
    L(KR, "IP", 201003, 50.0, "", "CASH"),                                         # A consumable class
    L(KR, "IP", 300001, 70.0, "", "CASH"),                                         # consumable
    L(KR, "IP", 101003, 500.0, "ECHS", "GOV", doc=(None, None), pid=1001),         # A onco P GOV
    L(KR, "IP", 201004, 100.0, "New Insurer Ltd", "CASH(TPA)", doc=("D2", "Dr B"),
      pid=1099),                                                                   # B, id not in master
    L(KR, "IP", 201005, None, "Central Government Health Scheme (CGHS)", "CASH(TPA)",
      pid=1003),                                                                   # empty cost; GOV by id
    L(KR, "OP", 201001, 20.0, None, "CASH", doc=("D2", "Dr B")),                   # C
    L(DR, "IP", 101001, 800.0, "Star Health Insurance", "CASH(TPA)", doc=("D9", "Dr Z"), pid=2002),
    L(DR, "IP", 101002, 150.0, "Star Health Insurance", "CASH(TPA)", doc=("D9", "Dr Z"), pid=2002),
    L(DR, "OP", 201004, 60.0, None, "CASH", doc=("D9", "Dr Z")),
    L(DR, "OP", 101004, 40.0, None, "CASH", doc=("D9", "Dr Z")),
    L(DR, "IP", 300001, 90.0, "ECHS", "GOV", doc=("D9", "Dr Z")),                  # credit, no payer id
]
SECRET_UHIDS = {f"UH{i:06d}" for i in range(len(LINES))}


def _sales_rows(lines, period="2026-08", hcg=True, payer_ids=False):
    y, m = map(int, period.split("-"))
    out = []
    for i, ln in enumerate(lines):
        code = str(ln["code"])
        hosp_code, hosp_name = ln["hosp"]
        row = {
            "Type": ln["typ"], "LOCATIONNAME": hosp_name,
            "SALESINVOICENO": f"{hosp_code}-{ln['typ']}-{900000 + i}",
            "SALESDATE": datetime(y, m, ln["day"], 0, 0), "UHID": f"UH{i:06d}",
            "IP_OPNUMBER": f"IPN{i:05d}", "BILLCATEGORY": "CASH" if not ln["payer"] else "CREDIT",
            "PATNAME": f"Patient Name {i}", "TREATINGDOCID": ln["doc"][0],
            "TREATINGDOCNAME": ln["doc"][1], "MATERIALCODE": int(code),
            "MATERIALLINEITEM": f"ITEM {code}", "BRANDNAME": f"BRAND {code}", "QTY": ln["qty"],
            "MRP": ln["mrp"], "TOTALMRP": ln["mrp"], "COSTPRICE": ln["cost"],
            "TOTALCOSTPRICE": ln["cost"], "PAYER1": ln["payer"], "BATCHCODE": f"B{i}",
            "EXPIRYDATE": datetime(2028, 1, 1), "LOCATIONID": None, "GENERICNAME": f"GEN {code}",
            "ISSUECODE": f"PMIS{i}", "MANUFACTURERNAME": "ACME",
        }
        if hcg:
            row.update({HCG_COLS[0]: HCG_CLASS[code], HCG_COLS[1]: ln["hcg_payer"],
                        HCG_COLS[2]: "x", HCG_COLS[3]: SEGMENT[code[0]]})
        if payer_ids:
            row["PAYER1ID"] = ln["pid"]
        out.append(row)
    return out


def write_sales(path: Path, lines, period="2026-08", hcg=True, ws_name="IP&OP Con WS August 26",
                payer_ids=True):
    """HCG's consolidated workbook: the Raw line sheet (with PAYER1ID unless payer_ids=False, as
    HCG's Aug-26 file), a pivot, and the WS sheet with HCG's lookup columns but no PAYER1ID."""
    wb = Workbook()
    raw = wb.active
    raw.title = "IP&OP Con Raw August 26"          # line sheet WITHOUT HCG's columns
    raw_cols = LINE_COLS + (["PAYER1ID"] if payer_ids else [])
    raw.append(raw_cols)
    for r in _sales_rows(lines, period, hcg=False, payer_ids=payer_ids):
        raw.append([r[c] for c in raw_cols])
    pivot = wb.create_sheet("Sheet1")
    pivot.append([None])
    pivot.append(["Sum of QTY", "Column Labels"])
    if hcg:
        ws = wb.create_sheet(ws_name)
        cols = LINE_COLS + HCG_COLS
        ws.append(cols)
        for r in _sales_rows(lines, period, hcg=True):
            ws.append([r[c] for c in cols])
    wb.save(path)


def write_master(path: Path, master=MASTER, code_header="Material", extra_headers=()):
    """HCG's Item Master. `code_header` is 'Material' (to May-26) or 'Material code' (the
    June-26 re-issue); `extra_headers` are empty columns inserted before Category, like the
    re-issue's empty 'MNC'."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append([code_header, "Material Description", "Minor Group", "Manufacturer",
               "Formulary flagging", *extra_headers, "Category", "Materialtype"])
    for code, (flag, cat) in master.items():
        ws.append([float(code), f"MASTER DESC {code}", f"MINOR {code}", "ACME PHARMA", flag,
                   *(None for _ in extra_headers), cat,
                   "Onco" if str(code)[0] == "1" else "Non onco"])
    wb.save(path)


def write_payer_master(path: Path, id_rows=PAYER_IDS, id_sheets=1, name_sheet=True):
    """HCG's payer master workbook ('Customer VS Agreement ... Payer Master'): a notes sheet first,
    then `id_sheets` copies of the id sheet, then HCG's old name sheet (marker row above its
    header) unless name_sheet=False."""
    wb = Workbook()
    notes = wb.active
    notes.title = "Notes"
    notes.append(["Payer master from HIS, Nov 2026"])
    for n in range(id_sheets):
        ws = wb.create_sheet(f"Payer data copy {n}" if n else "Updated Payer data dump Frm HIS")
        ws.append(ID_HEADER)
        for unit, cid, aid, name, group, cat in id_rows:
            ws.append([10107, unit, "HCG", cid, name, aid, group, cat])
    if name_sheet:
        ws = wb.create_sheet("OLD Payer Master")
        ws.append([None, None, None, "CC", "CC", "ü"])                 # marker row
        ws.append(["LOCATIONID", "LOCATIONNAME", "CUSTOMERNAME", "Type",
                   "Final after Discussion 5.2.2026", "AGREEMENTNAME"])
        for name, typ, final in PAYERS:
            ws.append([10107, "HCG KR, Bangalore", name, typ, final, f"{name} IP"])
    wb.save(path)


@pytest.fixture()
def env(tmp_path):
    root = tmp_path / "raw" / "1829e863"
    dash = root / DASH
    (dash / "IP and OP sales").mkdir(parents=True)
    (dash / "Item Master Sheet").mkdir()
    write_sales(dash / "IP and OP sales" / "IP & OP Consolidated File August 26.xlsx", LINES)
    write_master(dash / "Item Master Sheet" /
                 "Copy of Item master for formulary complience August -26_Updated.xlsx")
    write_payer_master(dash / "Copy of Copy of Payer Master Final Sheet.xlsx")
    ref = tmp_path / "reference"
    ref.mkdir()
    (ref / C.HOSPITAL_MAP_FILE).write_text(HOSPITAL_MAP)
    (ref / C.PAYER_OVERRIDES_FILE).write_text(OVERRIDES)
    dirs = dict(raw=tmp_path / "raw", cache=tmp_path / "cache", data=tmp_path / "data",
                reference=ref)
    return dict(dirs=dirs, dash=dash, tmp=tmp_path)


def run(env, **kw):
    return build(log=lambda *_: None, **env["dirs"], **kw)


def tables(env) -> dict:
    d = env["dirs"]["data"]
    return {t: pd.read_parquet(d / f"{t}.parquet") for t in C.TABLES}


def abc(df):
    d = df[df["category"].isin(["Onco Drugs", "Other Drugs"])]
    g = d.groupby("formulary_group")["cost"].sum()
    return tuple(round(float(g.get(x, 0.0)), 2) for x in "ABC")


# --- the numbers -------------------------------------------------------------------------------
def test_build_publishes_the_four_tables_and_they_reconcile(env):
    rep = run(env)
    t = tables(env)
    s = t[C.SUMMARY]
    assert int(s["lines"].sum()) == len(LINES)
    assert s["cost"].sum() == pytest.approx(sum(ln["cost"] or 0 for ln in LINES))
    assert s["mrp"].sum() == pytest.approx(sum(ln["mrp"] for ln in LINES))
    assert set(s["period"]) == {"2026-08"}
    assert set(s["plant"]) == {"HC05", "HC06"} and set(s["hospital"]) == {"KABHK", "KABHD"}
    assert set(s["hospital_name"]) == {KR[1], DR[1]}
    # drug-only tables reconcile with the summary's drug rows
    drugs = s[s["category"] != "Consumables"]
    for name in (C.BY_DOCTOR, C.BY_ITEM):
        assert t[name]["cost"].sum() == pytest.approx(drugs["cost"].sum())
        assert int(t[name]["lines"].sum()) == int(drugs["lines"].sum())
    bc = drugs[drugs["formulary_group"].isin(["B", "C"])]
    assert t[C.DOCTOR_ITEM]["cost"].sum() == pytest.approx(bc["cost"].sum())
    assert set(t[C.DOCTOR_ITEM]["formulary_group"]) == {"B", "C"}
    assert rep["months"]["2026-08"]["published"]["cost_diff"] == 0


def test_a_master_headed_material_code_builds_the_same_tables(env):
    """HCG's June-26 re-issue: 'Material' became 'Material code' and an empty 'MNC' column
    was added. The published tables do not move."""
    run(env)
    before = tables(env)
    master = env["dash"] / "Item Master Sheet" / \
        "Copy of Item master for formulary complience August -26_Updated.xlsx"
    write_master(master, code_header="Material code", extra_headers=("MNC",))
    run(env)
    after = tables(env)
    for name in C.TABLES:
        pd.testing.assert_frame_equal(after[name], before[name], obj=name)


def test_kr_formulary_split_and_compliance(env):
    rep = run(env)
    s = tables(env)[C.SUMMARY]
    kr = s[s["plant"] == "HC05"]
    # A = 1000 + 400 + 50 + 500 + 0 (empty cost), B = 200 + 100, C = 300 + 20
    assert abc(kr) == (1950.0, 300.0, 320.0)
    k = rep["months"]["2026-08"]["kr"]
    assert k["pooled_pct"] == pytest.approx(1950 / 2250 * 100, abs=1e-4)
    assert k["onco_pct"] == pytest.approx(1500 / 1700 * 100, abs=1e-4)
    assert k["non_onco_pct"] == pytest.approx(450 / 550 * 100, abs=1e-4)
    assert k["mean_pct"] == pytest.approx((1500 / 1700 + 450 / 550) / 2 * 100, abs=1e-4)
    # all hospitals: + DR A 800, B 150 + 60, C 40
    assert abc(s) == (2750.0, 510.0, 360.0)
    assert rep["months"]["2026-08"]["all_hospitals"]["pooled_pct"] == \
        pytest.approx(2750 / 3260 * 100, abs=1e-4)


def test_classes_categories_and_consumables(env):
    run(env)
    s = tables(env)[C.SUMMARY]
    cls = dict(zip(s["formulary_class"], s["formulary_group"]))
    assert cls["FORMULARYP-OPD"] == "A"                 # 'P-0PD' canonicalised
    assert cls["FORMULARYCONSUMABLE"] == "A"
    assert cls["FORMULARYR-OPD"] == "A"
    cons = s[s["category"] == "Consumables"]
    assert set(cons["formulary_class"]) == {"NOT IN MASTER"} and set(cons["formulary_group"]) == {"X"}
    assert cons["cost"].sum() == pytest.approx(160.0)
    item = tables(env)[C.BY_ITEM]
    assert "300001" not in set(item["material"])
    row = item[item["material"] == "101001"].iloc[0]
    assert row["material_desc"] == "MASTER DESC 101001" and row["generic_name"] == "MINOR 101001"
    assert row["category"] == "Onco Drugs"


def test_payer_buckets(env):
    run(env)
    s = tables(env)[C.SUMMARY]
    kr = s[s["plant"] == "HC05"].groupby("payer_bucket")["cost"].sum()
    # August is matched by payer id. CASH: blank/'Blank '/'' payers (200 + 300 + 50 + 70 + 20);
    # GOV: ECHS 1000 + 500 (customer id), the state scheme 400 (its agreement id) and CGHS 0 (the
    # name method's first master row said CASH(TPA)); the insurer's id is not in the master: 100
    assert kr.to_dict() == pytest.approx({"CASH": 640.0, "GOV": 1900.0, "NOT IN PAYER MASTER": 100.0})


def test_payer_groups_nest_under_their_buckets(env):
    run(env)
    s = tables(env)[C.SUMMARY]
    g = s.groupby(["plant", "payer_bucket", "payer_group"])["cost"].sum().round(2).to_dict()
    assert g == {("HC05", "CASH", "Cash"): 640.0, ("HC05", "GOV", "ECHS"): 1500.0,
                 ("HC05", "GOV", "Govt Schemes"): 400.0, ("HC05", "GOV", "CGHS"): 0.0,
                 ("HC05", "NOT IN PAYER MASTER", "Not in payer master"): 100.0,
                 ("HC06", "CASH", "Cash"): 100.0, ("HC06", "CASH(TPA)", "Insurance(Tpa)"): 950.0,
                 ("HC06", "NOT IN PAYER MASTER", "Not in payer master"): 90.0}
    # every table with payer_bucket carries payer_group beside it
    for name, df in tables(env).items():
        if "payer_bucket" in df.columns:
            assert "payer_group" in df.columns and df["payer_group"].notna().all(), name


def test_formulary_payers_holds_every_line_with_its_payer(env):
    run(env)
    t = tables(env)
    p = t[C.PAYERS]
    assert int(p["lines"].sum()) == len(LINES)
    assert p["cost"].sum() == pytest.approx(t[C.SUMMARY]["cost"].sum())
    by = p.groupby("payer_match")["lines"].sum().to_dict()
    assert by == {"cash": 7, "customer_id": 5, "agreement_id": 1, "unknown_id": 1, "no_id": 1}
    row = p[p["payer_match"] == "unknown_id"].iloc[0]
    assert (row["plant"], row["payer_id"], row["payer_name"]) == ("HC05", "1099", "New Insurer Ltd")
    star = p[p["payer_id"] == "2002"]
    assert set(star["payer_name"]) == {"STAR HEALTH INSURANCE"}          # the master's name for a matched id
    assert p.loc[p["payer_match"] == "cash", "payer_name"].isna().all()
    assert {"PAYER1_ID", "PAYER1ID"}.isdisjoint({c.upper() for c in p.columns})


def test_a_month_without_payer_ids_is_matched_by_name(env):
    _add_july(env, lines=[L(DR, "IP", 101001, 800.0, "Star Health Insurance", "GOV"),
                          L(DR, "IP", 101002, 150.0, None, "CASH")])
    rep = run(env)
    s = tables(env)[C.SUMMARY]
    jul = s[s["period"] == "2026-07"]
    assert dict(zip(jul["payer_bucket"], jul["payer_group"])) == {
        "GOV": "Group not available (no payer id)", "CASH": "Cash"}       # GOV by payer_overrides.csv
    assert rep["months"]["2026-07"]["payers"]["method"] == "name"
    assert rep["months"]["2026-07"]["payers"]["id_source"] is None
    assert rep["months"]["2026-08"]["payers"]["method"] == "id"
    assert any("no sheet carries PAYER1ID" in w for w in rep["months"]["2026-07"]["warnings"])


def test_validation_report(env):
    rep = run(env)
    v = json.loads((env["dirs"]["data"] / C.VALIDATION_FILE).read_text())
    assert v["periods"] == ["2026-08"] and v["latest"] == "2026-08"
    m = v["months"]["2026-08"]
    assert m["source"]["sheet"] == "IP&OP Con WS August 26"      # not the Raw sheet
    assert m["source"]["rows_read"] == len(LINES) and m["source"]["has_hcg_columns"] is True
    assert m["item_master"]["materials"] == len(MASTER)
    assert m["drugs"]["found_in_master_pct"] == 100.0
    for what in ("category", "payer_name_method", "segment"):
        assert m["agreement"][what]["lines_pct"] == 100.0, (what, m["agreement"][what])
    # the id method parts from HCG's column where HCG's new master does: CGHS is GOV by id, the
    # insurer's id and the id-less ECHS bill are not in the master (12 of 15 lines agree)
    assert m["agreement"]["payer"]["lines_pct"] == 80.0
    assert m["agreement"]["category"]["by_hospital"]["KABHK"]["lines"] == 10
    pay = m["payers"]
    assert pay["method"] == "id"
    assert pay["id_source"] == {"sheet": "IP&OP Con Raw August 26", "how": "companion sheet by row position",
                                "rows_checked": len(LINES)}
    # HCG's name method is still reported: the names it could not find, the conflicting master rows
    assert pay["unmatched_top50"] == [{"name": "NEW INSURER LTD", "lines": 1, "cost": 100.0}]
    assert pay["conflicting_master_names_used"][0]["lines"] == 1
    assert v["payer_master"]["conflicting_names"][0]["name"] == "CENTRAL GOVERNMENT HEALTH SCHEME (CGHS)"
    assert {k: b["lines"] for k, b in pay["by_match"].items()} == {
        "agreement_id": 1, "cash": 7, "customer_id": 5, "no_id": 1, "unknown_id": 1}
    assert [(r["plant"], r["payer_id"], r["match"], r["cost"]) for r in pay["not_in_master"]] == [
        ("HC05", "1099", "unknown_id", 100.0), ("HC06", None, "no_id", 90.0)]
    assert pay["not_in_master_total"] == {"lines": 2, "cost": 190.0, "payers": 2}
    moved = {(r["name_bucket"], r["bucket"], r["name_match"]): r["lines"] for r in pay["moved_from_name_method"]}
    assert moved == {("CASH(TPA)", "NOT IN PAYER MASTER", "name_unmatched"): 1,
                     ("CASH(TPA)", "GOV", "name_master"): 1, ("GOV", "NOT IN PAYER MASTER", "name_master"): 1}
    assert pay["reconcile"]["lines"] == len(LINES)
    assert any("not in HCG's payer master" in w for w in m["warnings"])
    pm = v["payer_master"]
    assert (pm["id_sheet"], pm["name_sheet"]) == ("Updated Payer data dump Frm HIS", "OLD Payer Master")
    assert (pm["report"]["nill_rows"], pm["report"]["duplicates"]) == (1, 1)
    assert m["kr"]["scheme"] == {"restricted": 1000.0, "preferred": 500.0}
    hm = m["hcg_method"]["kr"]
    assert (hm["restricted"], hm["preferred"]) == (1000.0, 500.0)
    # every KR line once on its name bucket (all material types); the brand rules as the published
    # block reads them, all drugs and per segment
    s = tables(env)[C.SUMMARY]
    assert sum(hm["by_payer"].values()) == pytest.approx(s.loc[s["plant"] == C.KR_PLANT, "cost"].sum())
    assert set(hm["brand_rules"]) == set(m["brand_rules"]["kr"])
    assert set(hm["brand_rules_by_segment"]) == {"onco", "non-onco"}
    for measure, block in hm["brand_rules"].items():
        assert sum(hm["brand_rules_by_segment"][seg][measure]["cost"] for seg in ("onco", "non-onco")) == \
            pytest.approx(block["cost"]), measure
    assert set(v["tables"]) == set(C.TABLES)
    assert rep["months"]["2026-08"]["period"] == "2026-08"


def test_nothing_line_level_or_patient_level_is_published(env):
    run(env)
    d = env["dirs"]["data"]
    blob = (d / C.VALIDATION_FILE).read_text()
    for name, df in tables(env).items():
        cols = {c.upper() for c in df.columns}
        assert not cols & {"UHID", "PATNAME", "IP_OPNUMBER", "SALESINVOICENO", "BATCHCODE",
                           "ISSUECODE", "EXPIRYDATE", "SALESDATE", "SALES_DATE"}, name
        assert not any(pd.api.types.is_datetime64_any_dtype(df[c]) for c in df.columns), name
        blob += df.astype(str).to_csv()
    for secret in list(SECRET_UHIDS) + ["Patient Name", "IPN0", "-IP-9000", "PMIS", "2026-08-05"]:
        assert secret not in blob, secret
    assert len(tables(env)[C.SUMMARY]) < len(LINES)          # aggregated, not one row per line


def test_doctor_names_and_unknown_doctor(env):
    run(env)
    doc = tables(env)[C.BY_DOCTOR]
    names = dict(zip(doc["doctor_id"], doc["doctor_name"]))
    assert names["D2"] == "Dr B"                    # 'Dr B' x3 beats 'DR B' x1
    assert names["UNKNOWN"] == "Not recorded"
    assert names["D9"] == "Dr Z"


def test_the_line_cache_stays_outside_the_data_dir_and_drops_patient_columns(env):
    run(env)
    cache = env["dirs"]["cache"]
    lines = pd.read_parquet(cache / "lines_2026-08.parquet")
    assert len(lines) == len(LINES)
    assert not {c.upper() for c in lines.columns} & {"UHID", "PATNAME", "IP_OPNUMBER",
                                                      "SALESINVOICENO", "BATCHCODE", "ISSUECODE"}
    assert set(lines["his_code"]) == {"KABHK", "KABHD"}
    assert not list(env["dirs"]["data"].glob("lines_*"))


# --- rebuilds ------------------------------------------------------------------------------
def _add_july(env, lines=None):
    """July as HCG sent it: no PAYER1ID in any sheet, so its payers are matched by name."""
    dash = env["dash"]
    write_sales(dash / "IP and OP sales" / "IP and OP Sales Consolidated file July 2026.xlsx",
                lines or LINES[:6], period="2026-07", ws_name="IP&OP Jul 26 WS", payer_ids=False)
    write_master(dash / "Item Master Sheet" /
                 "Copy of item master for formulary complience July 2026.xlsx")


def test_rebuilding_one_month_replaces_only_that_month(env):
    _add_july(env)
    run(env)
    before = tables(env)[C.SUMMARY]
    jul_before = before[before["period"] == "2026-07"].reset_index(drop=True)
    assert set(before["period"]) == {"2026-07", "2026-08"}
    # a corrected August file arrives
    changed = [dict(ln) for ln in LINES]
    changed[0]["cost"] = 5000.0
    write_sales(env["dash"] / "IP and OP sales" / "IP & OP Consolidated File August 26.xlsx", changed)
    run(env, months=["2026-08"])
    after = tables(env)[C.SUMMARY]
    pd.testing.assert_frame_equal(after[after["period"] == "2026-07"].reset_index(drop=True),
                                  jul_before)
    aug = after[after["period"] == "2026-08"]
    assert aug["cost"].sum() == pytest.approx(sum(ln["cost"] or 0 for ln in changed))
    v = json.loads((env["dirs"]["data"] / C.VALIDATION_FILE).read_text())
    assert v["periods"] == ["2026-07", "2026-08"]


def test_overrides_are_month_scoped(env):
    # July (no payer ids) is matched by name: the July-only override row makes Star GOV there;
    # August is matched by Star's payer id (CASH(TPA)), whatever the overrides say
    _add_july(env, lines=[L(DR, "IP", 101001, 800.0, "Star Health Insurance", "GOV")])
    run(env)
    s = tables(env)[C.SUMMARY]
    star = s[(s["plant"] == "HC06") & (s["formulary_class"] == "FORMULARYR")]
    assert dict(zip(star["period"], star["payer_bucket"])) == {"2026-07": "GOV",
                                                                "2026-08": "CASH(TPA)"}


def test_the_payer_tables_must_reconcile_with_the_summary(env):
    from app.etl.formulary import validate as V
    rep = run(env, dry_run=True)["months"]["2026-08"]
    assert V.abort_reasons(rep) == []
    rep["payers"]["reconcile"]["lines"] -= 1
    rep["payers"]["reconcile"]["cost_diff_vs_summary"] = 5.0
    assert [r for r in V.abort_reasons(rep) if "formulary_payers" in r] == [
        "2026-08: formulary_payers holds 14 lines but the summary 15",
        "2026-08: formulary_payers cost differs from the summary by 5.0000, more than rounding "
        f"({rep['payers']['reconcile']['rounding_allowance']:,.4f})"]


def test_the_products_table_keys_each_drug_sold(env):
    run(env)
    p = tables(env)[C.PRODUCTS]
    sold_drugs = {str(ln["code"]) for ln in LINES if str(ln["code"])[0] in "12"}
    assert set(p["material"]) == sold_drugs and set(p["period"]) == {"2026-08"}
    # the fixture's descriptions ('MASTER DESC 101001') give no strength or form: not compared
    assert p["molecule_key"].isna().all() and set(p["molecule"]) == {f"MINOR{c}" for c in sold_drugs}


def test_a_month_without_payer_ids_needs_the_name_sheet(env):
    write_payer_master(env["dash"] / "Copy of Copy of Payer Master Final Sheet.xlsx", name_sheet=False)
    write_sales(env["dash"] / "IP and OP sales" / "IP & OP Consolidated File August 26.xlsx", LINES,
                payer_ids=False)
    with pytest.raises(BuildError, match="needs the payer master's name sheet"):
        run(env)
    assert _nothing_published(env)


def test_from_cache_gives_the_same_tables(env):
    run(env)
    first = tables(env)
    run(env, from_cache=True)
    second = tables(env)
    for t in C.TABLES:
        pd.testing.assert_frame_equal(first[t], second[t])


def _nothing_published(env):
    d = env["dirs"]["data"]
    return not d.exists() or not (list(d.glob("*.parquet")) or list(d.glob("*.json")))


def test_dry_run_and_limit_never_publish(env):
    run(env, dry_run=True)
    assert _nothing_published(env)
    rep = run(env, limit=5)
    assert rep["months"]["2026-08"]["source"]["rows_read"] == 5
    assert _nothing_published(env)
    assert not (env["dirs"]["cache"] / "lines_2026-08.parquet").exists() or \
        not json.loads((env["dirs"]["cache"] / "lines_2026-08.json").read_text())["limited"]


# --- aborts ----------------------------------------------------------------------------------


def test_a_file_that_reads_zero_rows_aborts(env):
    write_sales(env["dash"] / "IP and OP sales" / "IP & OP Consolidated File August 26.xlsx", [])
    with pytest.raises(BuildError, match="0 rows"):
        run(env)
    assert _nothing_published(env)


def test_a_month_without_its_own_item_master_aborts(env):
    (env["dash"] / "Item Master Sheet" /
     "Copy of Item master for formulary complience August -26_Updated.xlsx").rename(
        env["dash"] / "Item Master Sheet" / "Copy of item master July 2026.xlsx")
    with pytest.raises(BuildError, match="no Item Master for 2026-08"):
        run(env)
    assert _nothing_published(env)


# --- files the build does not read: named with the reason, never passed over in silence ---------
def _touch(path: Path) -> None:
    path.write_bytes(b"not a workbook")         # discovery never opens a file it does not read


def test_files_of_other_types_are_named_and_the_build_goes_on(env):
    dash = env["dash"]
    _touch(dash / "IP and OP sales" / "IP & OP Consolidated File September 26.xls")
    _touch(dash / "Item Master Sheet" / "Item Master Sep 26.csv")
    _touch(dash / "Formulary notes.pdf")
    for lock in (".~lock.IP & OP Consolidated File August 26.xlsx#", "~$IP & OP Consolidated File August 26.xlsx"):
        _touch(dash / "IP and OP sales" / lock)                       # lock files: not HCG's, no word
    m = discover(env["dirs"]["raw"])
    assert list(m.sales) == list(m.item_masters) == ["2026-08"]
    assert [(s.folder, s.name) for s in m.skipped] == [
        ("IP and OP sales", "IP & OP Consolidated File September 26.xls"),
        ("Item Master Sheet", "Item Master Sep 26.csv"), (DASH, "Formulary notes.pdf")]
    assert m.warnings[:3] == [str(s) for s in m.skipped]
    assert str(m.skipped[0]) == ("IP and OP sales/IP & OP Consolidated File September 26.xls is not read: an Excel "
                                 "97-2003 workbook (.xls), which the build does not read: open it and save it as .xlsx")
    logs: list = []
    rep = build(log=logs.append, **env["dirs"])                        # Aug is built as before
    assert f"[formulary] note: {m.skipped[1]}" in logs
    assert abc(tables(env)[C.SUMMARY]) == (2750.0, 510.0, 360.0)
    # ... and the published validation report lists them too, as the spend and purchase reports do
    v = json.loads((env["dirs"]["data"] / C.VALIDATION_FILE).read_text())
    assert v["warnings"] == rep["warnings"] == m.warnings and len(m.warnings) == 3


def test_the_report_warnings_describe_the_raw_folder_as_it_is_now(env):
    dash = env["dash"]
    run(env)                                                           # a clean folder: no warning
    path = env["dirs"]["data"] / C.VALIDATION_FILE
    assert json.loads(path.read_text())["warnings"] == []
    _touch(dash / "Item Master Sheet" / "Item Master Sep 26.xls")
    write_master(dash / "Item Master Sheet" / "Item master for formulary complience July 26.xlsx")
    rep = run(env, months=["2026-08"])
    assert rep["warnings"] == [
        "Item Master Sheet/Item Master Sep 26.xls is not read: " + C.SKIPPED_SUFFIX_REASONS[".xls"],
        "Item Master for 2026-07 has no sales file (not used)"]
    assert json.loads(path.read_text())["warnings"] == rep["warnings"]
    # the files sent again as .xlsx (and the spare master taken away): the next report says nothing,
    # it does not keep the last report's warnings
    (dash / "Item Master Sheet" / "Item Master Sep 26.xls").unlink()
    (dash / "Item Master Sheet" / "Item master for formulary complience July 26.xlsx").unlink()
    assert run(env, from_cache=True)["warnings"] == []
    assert json.loads(path.read_text())["warnings"] == []
    # a dry run's report carries them too
    _touch(dash / "Formulary notes.pdf")
    run(env, dry_run=True)
    dry = json.loads((env["dirs"]["cache"] / "formulary_validation.dry-run.json").read_text())
    assert dry["warnings"] == [f"{DASH}/Formulary notes.pdf is not read: not an Excel workbook (.pdf): "
                               "only .xlsx and .xlsb files are read"]


def test_the_failing_report_lists_the_files_not_read(env):
    _touch(env["dash"] / "IP and OP sales" / "IP & OP Consolidated File September 26.csv")
    write_sales(env["dash"] / "IP and OP sales" / "IP & OP Consolidated File August 26.xlsx",
                LINES, period="2026-07")
    with pytest.raises(BuildError, match="SALESDATE outside 2026-08"):
        run(env)
    assert _nothing_published(env)
    failed = json.loads((env["dirs"]["cache"] / "formulary_validation.failed.json").read_text())
    assert failed["warnings"] == ["IP and OP sales/IP & OP Consolidated File September 26.csv is not read: "
                                  + C.SKIPPED_SUFFIX_REASONS[".csv"]]


@pytest.mark.parametrize("name, reason", [
    ("a.xlsx", None), ("a.XLSB", None), (".~lock.a.xlsx#", None), ("~$a.xlsx", None), ("Thumbs.db", None),
    ("~WRL0001.tmp", None), ("a.xlsx.tmp", None), ("A1B2C3D4.TMP", None),       # Office's save-temp files
    ("A1B2C3D4", "not an Excel workbook (no file type): only .xlsx and .xlsb files are read"),   # named: harmless
    ("a.xls", C.SKIPPED_SUFFIX_REASONS[".xls"]), ("a.XLSM", C.SKIPPED_SUFFIX_REASONS[".xlsm"]),
    ("a.csv", C.SKIPPED_SUFFIX_REASONS[".csv"]),
    ("a.pdf", "not an Excel workbook (.pdf): only .xlsx and .xlsb files are read"),
    ("Item Master Sep 26", "not an Excel workbook (no file type): only .xlsx and .xlsb files are read"),
])
def test_why_a_file_is_not_read(name, reason):
    assert skip_reason(Path(name)) == reason


def test_a_sub_folder_of_the_sales_or_item_master_folder_is_named(env):
    # an Item Master (and a sales file) moved into a sub-folder is not read: named like a file of the
    # wrong type, so the stop for September says where it went. The dashboard folder's own
    # sub-folders, the MIS folder and any other, are other lookups' business: no word. Hidden and
    # macOS zip folders are not HCG's.
    dash = env["dash"]
    (dash / "Item Master Sheet" / "Sep 26").mkdir()
    write_master(dash / "Item Master Sheet" / "Sep 26" / "Item master for formulary complience Sep 26.xlsx")
    (dash / "IP and OP sales" / "Older").mkdir()
    _touch(dash / "IP and OP sales" / "Older" / "IP & OP Consolidated File July 26.xlsx")
    for hidden in (dash / "Item Master Sheet" / "__MACOSX", dash / "IP and OP sales" / ".git"):
        hidden.mkdir()
    (dash / "HCG MIS").mkdir()
    (dash / "Old reports").mkdir()
    m = discover(env["dirs"]["raw"])
    assert [str(s) for s in m.skipped] == [
        "IP and OP sales/Older is not read: a sub-folder (the build reads only the files directly in "
        "'IP and OP sales'): move its files up into 'IP and OP sales'",
        "Item Master Sheet/Sep 26 is not read: a sub-folder (the build reads only the files directly in "
        "'Item Master Sheet'): move its files up into 'Item Master Sheet'"]
    assert m.warnings == [str(s) for s in m.skipped] and list(m.item_masters) == ["2026-08"]
    _touch(dash / "IP and OP sales" / "IP & OP Consolidated File September 26.xlsx")
    with pytest.raises(BuildError, match=r"no Item Master for 2026-09: each sales month needs the same month's "
                                         r"master; not read: 'Sep 26' \(a sub-folder \(the build reads only"):
        run(env)
    assert _nothing_published(env)


def test_a_payer_master_in_the_wrong_format_is_named_in_the_abort(env):
    pm = env["dash"] / "Copy of Copy of Payer Master Final Sheet.xlsx"
    pm.rename(pm.with_suffix(".xls"))
    with pytest.raises(BuildError, match=r"no Payer Master \('\*Payer Master\*' as .xlsx or .xlsb\).*not read: "
                                         r"'Copy of Copy of Payer Master Final Sheet.xls' \(an Excel 97-2003"):
        run(env)
    assert _nothing_published(env)


def test_a_sales_month_whose_item_master_is_not_read_names_the_file(env):
    _touch(env["dash"] / "IP and OP sales" / "IP & OP Consolidated File September 26.xlsx")
    _touch(env["dash"] / "Item Master Sheet" / "Item master for formulary complience Sept-26.xls")
    with pytest.raises(BuildError, match=r"no Item Master for 2026-09: each sales month needs the same month's "
                                         r"master; not read: 'Item master for formulary complience Sept-26.xls'"):
        run(env)
    assert _nothing_published(env)


def test_an_unmapped_hospital_aborts(env):
    lines = LINES + [L(("MHNK1", "HCG Manavata Cancer Centre , Nashik Unit-1"), "IP", 101001, 5.0)]
    write_sales(env["dash"] / "IP and OP sales" / "IP & OP Consolidated File August 26.xlsx", lines)
    with pytest.raises(BuildError, match="MHNK1"):
        run(env)
    assert _nothing_published(env)


def test_a_sales_date_outside_the_file_month_aborts(env):
    write_sales(env["dash"] / "IP and OP sales" / "IP & OP Consolidated File August 26.xlsx",
                LINES, period="2026-07")
    with pytest.raises(BuildError, match="SALESDATE outside 2026-08"):
        run(env)
    assert _nothing_published(env)


def test_drugs_missing_from_the_master_abort(env):
    master = {k: v for k, v in MASTER.items() if k != 101001}
    write_master(env["dash"] / "Item Master Sheet" /
                 "Copy of Item master for formulary complience August -26_Updated.xlsx", master)
    with pytest.raises(BuildError, match="Item Master"):
        run(env)
    assert _nothing_published(env)


def test_overlapping_override_rows_are_rejected(env):
    ref = env["dirs"]["reference"] / C.PAYER_OVERRIDES_FILE
    ref.write_text(OVERRIDES + "Special State Scheme,CASH(TPA),2026-01,,overlaps the open row\n")
    with pytest.raises(BuildError, match="overlaps"):
        run(env)


def test_a_month_without_hcg_columns_builds_and_skips_the_agreement_check(env):
    write_sales(env["dash"] / "IP and OP sales" / "IP & OP Consolidated File August 26.xlsx",
                LINES, hcg=False)
    rep = run(env)
    m = rep["months"]["2026-08"]
    assert m["source"]["sheet"] == "IP&OP Con Raw August 26"
    assert m["agreement"] is None
    assert any("agreement" in w for w in m["warnings"])
    assert abc(tables(env)[C.SUMMARY]) == (2750.0, 510.0, 360.0)


def test_cli(env, monkeypatch, capsys):
    d = env["dirs"]
    for key, name in (("FORMULARY_RAW_DIR", "raw"), ("FORMULARY_CACHE_DIR", "cache"),
                      ("FORMULARY_DATA_DIR", "data"), ("REFERENCE_DIR", "reference")):
        monkeypatch.setenv(key, str(d[name]))
    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "2026-08 (Aug-26)" in out and "not cached" in out
    assert main(["--months", "2026-08"]) == 0
    assert (d["data"] / C.VALIDATION_FILE).exists()
    assert main(["--months", "2026-09"]) == 1
    assert "no sales data for 2026-09" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--months", "Aug-26"])
