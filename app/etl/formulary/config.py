"""Paths, file patterns, column names and thresholds for the formulary build.

Directories are resolved at CALL time from app.core.config.settings (never captured at
import), so tests can point a build at tmp folders and never touch the real app/data.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from app.core.config import settings


def raw_dir(d=None) -> Path:
    return Path(d or settings.FORMULARY_RAW_DIR).expanduser()


def cache_dir(d=None) -> Path:
    return Path(d or settings.FORMULARY_CACHE_DIR).expanduser()


def data_dir(d=None) -> Path:
    return Path(d or settings.FORMULARY_DATA_DIR).expanduser()


def reference_dir(d=None) -> Path:
    return Path(d or settings.REFERENCE_DIR).expanduser()


# --- Where HCG's files sit under FORMULARY_RAW_DIR (the top folder has a hash name) ---
DASHBOARD_DIR_RE = re.compile(r"^formulary compliance", re.I)
SALES_DIR_RE = re.compile(r"^ip\s*(and|&)\s*op\s+sales$", re.I)
ITEM_MASTER_DIR_RE = re.compile(r"^item master", re.I)
PAYER_MASTER_FILE_RE = re.compile(r"payer master", re.I)
EXCEL_SUFFIXES = (".xlsx", ".xlsb")
# Any other file in a source folder is not read: the formulary, spend and purchase builds list it
# with its reason in their log and validation report and carry on (HCG to send it as .xlsx or
# .xlsb). The reason says what to do about the types HCG is likely to send.
SKIPPED_SUFFIX_REASONS = {
    ".xls": "an Excel 97-2003 workbook (.xls), which the build does not read: open it and save it as .xlsx",
    ".xlsm": "a macro-enabled workbook (.xlsm), which the build does not read: save it as .xlsx",
    ".csv": "a CSV file, which the build does not read: it needs HCG's workbook as .xlsx or .xlsb",
}
SKIPPED_OTHER_REASON = "not an Excel workbook ({suffix}): only .xlsx and .xlsb files are read"
# A sub-folder of a folder that holds its files directly (the sales, Item Master, GRN, OOF master
# and HCG MIS folders): nothing inside it is read, so it is named like a file of the wrong type,
# e.g. an Item Master moved into 'Item Master Sheet/Sep 26/'.
SKIPPED_FOLDER_REASON = ("a sub-folder (the build reads only the files directly in '{folder}'): "
                         "move its files up into '{folder}'")
# Not HCG's files, passed over without a word: hidden files (LibreOffice's '.~lock.<name>#' while
# a workbook is open, macOS '._*' and '.DS_Store'), Office's lock and save-temp files ('~$<name>',
# '~WRL0001.tmp', any '*.tmp'), Windows' thumbnails and the '__MACOSX' folder of a zip made on a
# Mac. Excel's extension-less save-temp names ('A1B2C3D4') are left to be named "not an Excel
# workbook": a pattern for them could also hide a real file, and naming one is harmless.
IGNORED_FILE_RE = re.compile(r"^(\.|~)|\.tmp$|^(thumbs\.db|desktop\.ini|__macosx)$", re.I)

# Month in a file name: 'June 26', 'July 2026', 'JUne-26', 'August -26', 'Sept-26', 'Sep26',
# 'September 2026_Updated'. "SEP'26", '30.09.2026', a month without its year or two months
# ('Aug-26 to Sep-26') read as no month, and the build stops and names the file (RUNBOOK_HCG.md).
MONTHS = {m: i + 1 for i, m in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"))}
MONTH_IN_NAME_RE = re.compile(
    r"(?<![a-z])(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[\s._-]*(\d{4}|\d{2})(?!\d)",
    re.I)

# --- Sales workbook columns (matched trimmed and case-insensitively) -------------------
# output column -> source header. Only these are read; patient columns (UHID, PATNAME,
# IP_OPNUMBER), BATCHCODE, ISSUECODE, EXPIRYDATE and the full invoice number never leave
# the reader.
SALES_COLUMNS = {
    "patient_type": "TYPE",
    "hospital_name": "LOCATIONNAME",
    "his_code": "SALESINVOICENO",          # only the prefix before the first '-' is kept
    "sales_date": "SALESDATE",
    "bill_category": "BILLCATEGORY",
    "doctor_id": "TREATINGDOCID",
    "doctor_name": "TREATINGDOCNAME",
    "material": "MATERIALCODE",
    "material_desc": "MATERIALLINEITEM",
    "brand_name": "BRANDNAME",
    "generic_name": "GENERICNAME",
    "qty": "QTY",
    "total_mrp": "TOTALMRP",
    "total_cost": "TOTALCOSTPRICE",
    "payer1": "PAYER1",
    "manufacturer": "MANUFACTURERNAME",
}
# Read when the chosen sheet has them (PAYER1ID: or the companion line sheet beside it, see
# COMPANION_KEY_COLUMNS); a month without them still builds. PAYER1ID is the HIS customer id of
# the bill's payer (a company or scheme), not patient data: it keys the payer master by id.
# STRENGTH is the item's strength, for the duplicate-molecule products.
SALES_OPTIONAL_COLUMNS = {"payer1_id": "PAYER1ID", "strength": "STRENGTH"}
# When PAYER1ID is on another sheet than HCG's worksheet (Aug-26: 'IP&OP Con Raw August 26'
# beside 'IP&OP Con WS August 26'), it is taken by row position: these columns must be equal on
# every row of the two sheets (after the same converters), else the build stops.
COMPANION_KEY_COLUMNS = ("patient_type", "his_code", "material", "qty", "total_cost")
# The line cache's schema: v2 adds payer1_id and strength. A cache written by an older reader is
# refused (read_sidecar), so a --from-cache build never runs on lines without them.
SALES_READER_VERSION = 2
# HCG's own lookup columns in the worksheet — read ONLY to check our lookup against.
HCG_CATEGORY_RE = re.compile(r"^FY \d\d-\d\d - CATEGORY$", re.I)
HCG_PAYER_HEADER = "PAYER AS PER UPDATED MASTER SHEET AS PER CREDIT CONTROLE TEAM-NEW"
HCG_SEGMENT_HEADER = "ONCO/NON ONCO"

# --- Masters -------------------------------------------------------------------------
ITEM_MASTER_SHEET = "Sheet1"
# The Item Master's code column: 'Material' in HCG's files to May-26, 'Material code' from the
# June-26 re-issue (23-10-2026). Either is read; the first one a header holds wins.
ITEM_MASTER_CODE_HEADERS = ("MATERIAL", "MATERIAL CODE")
# The payer master workbook ('Customer VS Agreement data_Payer Master Nov 2026'): its sheets are
# found by header, never by name or position. The id sheet ('Updated Payer data dump Frm HIS')
# is the one sheet whose header holds all of PAYER_ID_HEADERS; the name sheet ('OLD Payer
# Master', HCG's earlier master) holds PAYER_NAME_HEADERS and a PAYER_BUCKET_PREFIX column.
PAYER_ID_HEADERS = {"unit": "UNIT CODE", "customer_id": "CUSTOMERID", "agreement_id": "AGREEMENTID",
                    "customer_name": "CUSTOMERNAME", "group": "PAYER GROUP MAPPING",
                    "category": "PAYER CATEGORY TYPE"}
PAYER_NAME_HEADERS = ("CUSTOMERNAME",)
PAYER_BUCKET_PREFIX = "FINAL AFTER DISCUSSION"   # 'Final after Discussion 5.2.2026'
# HCG's Unit Code for units outside the dashboard: such rows are counted, never keyed.
PAYER_UNIT_NONE = ("NILL",)

HOSPITAL_MAP_FILE = "hospital_map.csv"
PAYER_OVERRIDES_FILE = "payer_overrides.csv"
# The category of a customer the payer master lists under both CASH(TPA) and GOV.
PAYER_CATEGORY_CHOICES_FILE = "payer_category_choices.csv"
# HCG's brand rules (Task 4): which class x payer x patient type each measure counts.
BRAND_RULES_FILE = "brand_rules.csv"

# --- Outputs -------------------------------------------------------------------------
SUMMARY = "formulary_summary"
BY_DOCTOR = "formulary_by_doctor"
BY_ITEM = "formulary_by_item"
DOCTOR_ITEM = "formulary_doctor_item"
RULE_BREACH = "formulary_rule_breach"     # Task 4: brand-rule measures per doctor x material
RULE_BOOK = "formulary_rules"             # Task 4: every formulary item of each month's master
# Revenue & margin and the sales export: every category (consumables too) per item, with MRP
# and the lines whose cost price was blank. formulary_by_item stays drugs-only and cost-only:
# the compliance views and their tests are built on exactly that grain.
SALES_ITEMS = "sales_items"
# Every line (cash too) per payer: bucket, group, how it was matched, payer id and name. The
# only table with payer_match, payer ids and names; the payer drill-down's last level.
PAYERS = "formulary_payers"
# The like-for-like product (molecule | strength | form | kind) of each drug sold in a month:
# the duplicate-molecule groups.
PRODUCTS = "formulary_products"
TABLES = (SUMMARY, BY_DOCTOR, BY_ITEM, DOCTOR_ITEM, RULE_BREACH, RULE_BOOK, SALES_ITEMS, PAYERS, PRODUCTS)
VALIDATION_FILE = "formulary_validation.json"

# --- HCG's monthly PAN formulary-compliance MIS (app/etl/formulary/hcg_mis.py) ----------
# <dashboard>/HCG MIS/'Onco and Non Onco Formulary Compliance Sep 26 - MIS.xlsx', one a
# month; each holds the FY to date and the history, so only the latest is read.
MIS_DIR_RE = re.compile(r"^hcg\s*mis$", re.I)
MIS_FILE_RE = re.compile(r"formulary\s+compl\w*.*\bmis\b", re.I)
MIS_FY_SHEET_RE = re.compile(r"^FY\s*\d{2}\s*-\s*\d{2}\s+FORMULARY COMPLIANCE")   # on norm_text
MIS_HISTORY_SHEETS = {"ONCO FORMULARY CONSUMPTION": "onco", "NON ONCO FORMULARY CONSUMPTION": "non-onco"}
MIS_UNITS = "hcg_mis_units"               # one row per unit: HCG's name, region, PAN order, remark
MIS_COMPLIANCE = "hcg_mis_compliance"     # unit x month: budget, HCG's printed actual, its formula
MIS_MONTHLY = "hcg_mis_monthly"           # unit x month x segment: HCG's rupee measures
MIS_PAN = "hcg_mis_pan"                   # month: HCG's printed PAN %, and recomputed
MIS_TABLES = (MIS_UNITS, MIS_COMPLIANCE, MIS_MONTHLY, MIS_PAN)
MIS_VALIDATION_FILE = "hcg_mis_validation.json"

# --- HCG's list of MNC and immunotherapy products (app/etl/formulary/mnc.py) --------------
# 'LIST OF MNC AND IMMUNOTHERAPHY PRODUCTS.xlsx' (received 31-10-2026; HCG spells it so),
# anywhere under FORMULARY_RAW_DIR: one sheet, one row per material code, its group in 'Remarks'.
MNC_FILE_RE = re.compile(r"\bMNC\b.*\bIMMUNOTHERAP", re.I)
MNC_GROUP_HEADER = "REMARKS"
MNC_GROUPS_FILE = "mnc_groups.csv"          # reference: HCG's Remarks wording -> our group key
MNC_GROUP_KEYS = ("mnc-immuno", "indian-immuno", "mnc-other")
MNC_ITEMS = "mnc_items"                     # published: material -> mnc_group, codes only
MNC_VALIDATION_FILE = "mnc_validation.json"

# Never allowed in a committed table (checked before publishing).
FORBIDDEN_COLUMNS = frozenset({
    "UHID", "PATNAME", "PATIENTNAME", "IP_OPNUMBER", "OPNUMBER", "SALESINVOICENO", "BILLNO",
    "BATCHCODE", "BATCHSERIALCODE", "ISSUECODE", "EXPIRYDATE", "SALES_DATE", "SALESDATE",
    "PAYER1ID", "PAYER1_ID",
})

UNKNOWN_DOCTOR_ID = "UNKNOWN"
UNKNOWN_DOCTOR_NAME = "Not recorded"
KR_PLANT = "HC05"                      # HCG KR, Bangalore (HIS KABHK): the reference hospital

# --- Abort thresholds -----------------------------------------------------------------
MAX_COST_DIFF = 1.0                    # rupees, published vs read
MIN_DRUGS_IN_MASTER_PCT = 99.9
MIN_CATEGORY_AGREEMENT_PCT = 99.5

CHUNK_ROWS = 100_000
DUCKDB_MEMORY_LIMIT = "1GB"
DUCKDB_THREADS = 4


def period_label(period: str) -> str:
    """'2026-08' -> 'Aug-26' (HCG's own spelling)."""
    y, m = period.split("-")
    return f"{list(MONTHS)[int(m) - 1].title()}-{y[2:]}"


def month_from_name(name: str) -> Optional[str]:
    """'IP & OP Consolidated File August 26.xlsx' -> '2026-08'. None when the name has no
    month or more than one."""
    found = {(int(y) + (2000 if len(y) == 2 else 0), MONTHS[m.lower()[:3]])
             for m, y in MONTH_IN_NAME_RE.findall(Path(name).stem)}
    if len(found) != 1:
        return None
    y, m = found.pop()
    return f"{y:04d}-{m:02d}"
