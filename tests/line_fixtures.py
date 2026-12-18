# tests/line_fixtures.py — a tiny published dataset with payer groups, payer ids and products, for the
# payer drill-down, the item search, duplicate molecules and molecule margin tests.
#
# Eleven invented sales lines (Aug-26 matched by payer id, Jul-26 by name) aggregated into the
# formulary tables the build publishes, sales_items, formulary_payers and formulary_products, so the
# tables agree with each other the way the build's do. Every expected number in the tests is worked
# out by hand from these lines. No real payer or patient is named.
from __future__ import annotations

import json

import pandas as pd
import pytest

from app.api import formulary
from app.core.config import settings
from app.etl.formulary.products import product_of

AUG, JUL = "2026-08", "2026-07"
KR, DR = "HC05", "HC06"
HIS = {KR: ("KABHK", "HCG KR, Bangalore"), DR: ("KABHD", "HCG DR, Bangalore")}
NO_ID = "Group not available (no payer id)"
NIM = "NOT IN PAYER MASTER"
CLASS_GROUP = {"FORMULARYR": "A", "OUT OF FORMULARY": "B", "NON FORMULARY": "C", "NOT IN MASTER": "X"}
CATEGORY = {"1": "Onco Drugs", "2": "Other Drugs", "3": "Consumables"}
# material -> (description, generic, manufacturer)
ITEMS = {"101001": ("OPDYTA 100MG INJ VIAL", "NIVOLUMAB", "BRISTOL MYERS"),
         "101002": ("TISHTHA 100MG INJ VIAL", "NIVOLUMAB", "ZYDUS"),
         "101003": ("NIVOMAB 100MG INJ VIAL", "NIVOLUMAB", "SMALL LABS"),
         "101004": ("KEYTRUDA 100MG INJ VIAL", "PEMBROLIZUMAB", "MSD"),
         "201001": ("PARA 500MG TAB", "PARACETAMOL", "MAKER, THREE"),
         "201002": ("CROCIN 500MG TAB", "PARACETAMOL", "MAKER FOUR"),
         "300001": ("SYRINGE 5ML", "SYRINGE", "MAKER SIX")}
# period, plant, type, bucket, group, match, payer id, payer name, class, material, cost, mrp, qty
LINES = [
    (AUG, KR, "IP", "GOV", "CGHS", "customer_id", "1003", "CGHS", "FORMULARYR", "101001", 100000.0, 110000.0, 10),  # 1
    (AUG, KR, "IP", "GOV", "ECHS", "customer_id", "1001", "ECHS", "FORMULARYR", "101002", 25000.0, 40000.0, 10),     # 2
    (AUG, KR, "IP", "CASH(TPA)", "Insurance(Tpa)", "customer_id", "2002", "STAR HEALTH", "FORMULARYR", "101002",
     75000.0, 120000.0, 30),                                                                                       # 3
    (AUG, DR, "IP", "CASH", "Cash", "cash", None, None, "FORMULARYR", "101001", 400000.0, 440000.0, 40),           # 4
    (AUG, DR, "OP", NIM, "Not in payer master", "unknown_id", "9999", "NEW INSURER LTD", "FORMULARYR", "101003",
     100.0, 300.0, 1),                                                                                             # 5
    (AUG, KR, "OP", "CASH", "Cash", "cash", None, None, "NON FORMULARY", "201001", 50.0, 100.0, 100),              # 6
    (AUG, DR, "OP", "CASH(TPA)", "Corporate PSU", "customer_id", "2003", "A PSU LTD", "OUT OF FORMULARY", "201002",
     80.0, 150.0, 100),                                                                                            # 7
    (AUG, KR, "IP", "GOV", "CGHS", "customer_id", "1003", "CGHS", "NOT IN MASTER", "300001", 40.0, 90.0, 10),      # 8
    (AUG, KR, "IP", "GOV", "Corporate PSU", "customer_id", "1004", "B PSU LTD", "FORMULARYR", "101004",
     9000.0, 9500.0, 1),                                                                                           # 9
    (JUL, KR, "IP", "GOV", NO_ID, "name_master", None, "ECHS", "FORMULARYR", "101002", 2600.0, 4000.0, 1),         # 10
    (JUL, KR, "OP", "CASH", "Cash", "cash", None, None, "NON FORMULARY", "201001", 60.0, 100.0, 100),              # 11
]
COLUMNS = ["period", "plant", "patient_type", "payer_bucket", "payer_group", "payer_match", "payer_id", "payer_name",
           "formulary_class", "material", "cost", "mrp", "qty"]


def lines() -> pd.DataFrame:
    df = pd.DataFrame(LINES, columns=COLUMNS)
    df["qty"] = df["qty"].astype(float)
    df["hospital"] = df["plant"].map(lambda p: HIS[p][0])
    df["hospital_name"] = df["plant"].map(lambda p: HIS[p][1])
    df["category"] = df["material"].str[0].map(CATEGORY)
    df["formulary_group"] = df["formulary_class"].map(CLASS_GROUP)
    df["material_desc"] = df["material"].map(lambda m: ITEMS[m][0])
    df["generic_name"] = df["material"].map(lambda m: ITEMS[m][1])
    df["manufacturer"] = df["material"].map(lambda m: ITEMS[m][2])
    df["doctor_id"], df["doctor_name"] = "D1", "Dr Asha"
    df["lines"] = 1
    df["cost_missing_lines"], df["mrp_cost_missing"] = 0, 0.0
    return df


def _agg(df, keys, measures=("cost", "qty", "lines")):
    return df.groupby(keys, as_index=False, dropna=False)[list(measures)].sum()


def write_tables(folder) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    df = lines()
    drugs = df[df["category"].isin(["Onco Drugs", "Other Drugs"])]
    where = ["period", "plant", "hospital", "hospital_name", "patient_type"]
    _agg(df, where + ["category", "payer_bucket", "payer_group", "formulary_class", "formulary_group"],
         ("cost", "mrp", "qty", "lines")).to_parquet(folder / "formulary_summary.parquet", index=False)
    _agg(drugs, where + ["category", "payer_bucket", "payer_group", "formulary_group", "doctor_id", "doctor_name"]
         ).to_parquet(folder / "formulary_by_doctor.parquet", index=False)
    item = ["material", "material_desc", "generic_name", "manufacturer", "category", "formulary_class",
            "formulary_group"]
    _agg(drugs, where + ["payer_bucket", "payer_group"] + item).to_parquet(folder / "formulary_by_item.parquet",
                                                                          index=False)
    _agg(drugs[drugs["formulary_group"].isin(["B", "C"])],
         ["period", "plant", "hospital", "payer_bucket", "payer_group", "doctor_id", "doctor_name", "material",
          "material_desc", "formulary_class", "formulary_group"]).to_parquet(folder / "formulary_doctor_item.parquet",
                                                                            index=False)
    _agg(df, where + ["payer_bucket", "payer_group"] + item,
         ("cost", "mrp", "qty", "lines", "cost_missing_lines", "mrp_cost_missing")
         ).to_parquet(folder / "sales_items.parquet", index=False)
    _agg(df, where + ["category", "payer_bucket", "payer_group", "payer_match", "payer_id", "payer_name",
                      "formulary_group"], ("cost", "mrp", "qty", "lines")
         ).to_parquet(folder / "formulary_payers.parquet", index=False)
    sold = drugs.drop_duplicates(["period", "material"])
    pd.DataFrame([{"period": p, "material": m, **product_of(g, d)}
                  for p, m, g, d in zip(sold["period"], sold["material"], sold["generic_name"], sold["material_desc"])]
                 ).to_parquet(folder / "formulary_products.parquet", index=False)
    (folder / "formulary_validation.json").write_text(json.dumps({
        "built_at": "2026-12-09T12:00:00+00:00",
        "months": {AUG: {"source_file": "IP & OP Consolidated File August 26.xlsx", "payers": {"method": "id"}},
                   JUL: {"source_file": "IP and OP Sales Consolidated file July 2026.xlsb",
                         "payers": {"method": "name"}}}}))


def write_hospital_map(folder) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"his_code": HIS[p][0], "his_location_name": HIS[p][1], "his_location_id": "1", "sap_plant": p,
                   "sap_plant_name": HIS[p][1], "confidence": "high", "note": ""} for p in HIS]
                 ).to_csv(folder / "hospital_map.csv", index=False)
    (folder / "plant_region.csv").write_text("plant,region,source,note\nHC05,Karnataka,test,\nHC06,Karnataka,test,\n")


@pytest.fixture()
def line_data(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "FORMULARY_DATA_DIR", str(tmp_path / "formulary"))
    monkeypatch.setattr(settings, "REFERENCE_DIR", str(tmp_path / "reference"))
    monkeypatch.setattr(settings, "PURCHASE_DATA_DIR", str(tmp_path / "purchase"))
    write_tables(tmp_path / "formulary")
    write_hospital_map(tmp_path / "reference")
    formulary.clear_caches()
    yield tmp_path
    formulary.clear_caches()


def get(client, path, **params):
    r = client.get(path, params=params)
    assert r.status_code == 200, r.text
    return r.json()
