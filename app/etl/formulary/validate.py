"""The build's validation report (formulary_validation.json) and its abort rules.

Aborts (nothing is published): a month whose sales dates fall outside the file's month,
published cost != read cost (> Rs 1), < 99.9% of drug lines found in the month's Item
Master, category agreement with HCG's own column < 99.5%. (0-row files, months without
a master and unmapped hospitals abort earlier.) sales_items must hold the summary's lines,
cost, MRP and qty (to rounding) and the blank-cost lines the read counted; so must formulary_payers.
Payer and segment agreement never abort: they are reported, because HCG's payer column has hand
edits, its new payer master disagrees with it on some payers (the id method), and its Aug-26
segment column mislabels 151 onco codes. Neither do payers missing from the payer master: they are
a visible bucket, listed per unit for HCG to follow up.

The report holds totals, percentages and names of payers/hospitals only — never a sales
line, invoice, patient or day-level date.
"""
from __future__ import annotations

import pandas as pd

from app.etl.formulary import classify as K
from app.etl.formulary import config as C
from app.etl.formulary.discover import BuildError


def _r(v, nd=2):
    return None if v is None else round(float(v), nd)


def compliance_block(df: pd.DataFrame) -> dict:
    """A/B/C, pooled, onco, non-onco and mean on a slice of formulary_summary."""
    d = df[df["category"].isin(K.DRUG_CATEGORIES)]
    g = d.groupby("formulary_group")["cost"].sum()
    by = d.groupby(["category", "formulary_group"])["cost"].sum()

    def get(cat, grp):
        return float(by.get((cat, grp), 0.0))

    a, b, c = (float(g.get(x, 0.0)) for x in "ABC")
    return {
        "lines": int(d["lines"].sum()),
        "formulary": _r(a), "out_of_formulary": _r(b), "non_formulary": _r(c),
        "pooled_pct": _r(K.pooled_pct(a, b), 4),
        "onco_pct": _r(K.pooled_pct(get(K.ONCO, "A"), get(K.ONCO, "B")), 4),
        "non_onco_pct": _r(K.pooled_pct(get(K.OTHER, "A"), get(K.OTHER, "B")), 4),
        "mean_pct": _r(K.mean_pct(get(K.ONCO, "A"), get(K.ONCO, "B"),
                                  get(K.OTHER, "A"), get(K.OTHER, "B")), 4),
    }


def scheme_block(df: pd.DataFrame) -> dict:
    """Restricted / preferred brands billed to GOV payers (drugs)."""
    d = df[df["category"].isin(K.DRUG_CATEGORIES) & (df["payer_bucket"] == K.GOV)]
    return {
        "restricted": _r(d.loc[d["formulary_class"].isin(K.RESTRICTED_CLASSES), "cost"].sum()),
        "preferred": _r(d.loc[d["formulary_class"].isin(K.PREFERRED_CLASSES), "cost"].sum()),
    }


def rule_mask(df: pd.DataFrame, rule) -> pd.Series:
    """Rows of a formulary_summary-like frame that a BrandRule counts (drugs only)."""
    m = df["category"].isin(K.DRUG_CATEGORIES) & df["formulary_class"].isin(rule.classes)
    if rule.payers:
        m &= df["payer_bucket"].isin(rule.payers)
    if rule.patient_types:
        m &= df["patient_type"].isin(rule.patient_types)
    return m


def rules_block(summary: pd.DataFrame, rules) -> dict:
    """Cost, lines and share of drug spend (all payers, HCG's denominator) per measure."""
    d = summary[summary["category"].isin(K.DRUG_CATEGORIES)]
    total = float(d["cost"].sum())
    out = {}
    for r in rules:
        m = d[rule_mask(d, r)]
        cost = float(m["cost"].sum())
        out[r.measure] = {"cost": _r(cost), "lines": int(m["lines"].sum()),
                          "share_pct": _r(K.pct(cost, total), 4)}
    return out


def rules_reconciliation(summary: pd.DataFrame, breach: pd.DataFrame, rules) -> list:
    """Per (plant, measure): the per-doctor table must hold exactly the summary's cost."""
    out = []
    for r in (r for r in rules if r.by_doctor):
        want = summary[rule_mask(summary, r)].groupby("plant")["cost"].sum()
        got = breach[breach["measure"] == r.measure].groupby("plant")["cost"].sum()
        for plant in sorted(set(want.index) | set(got.index)):
            a, b = float(want.get(plant, 0.0)), float(got.get(plant, 0.0))
            if abs(a - b) > C.MAX_COST_DIFF:
                out.append(f"{r.measure} at {plant}: per-doctor table {b:,.2f} vs summary {a:,.2f}")
    return out


# Each published row's money is rounded to 2 dp, so two groupings of the same lines can differ
# by at most half a paisa per row between them.
ROUNDING_PER_ROW = 0.005


def sales_items_block(summary: pd.DataFrame, items: pd.DataFrame) -> dict:
    """sales_items beside the summary of the same month. Both hold every line; they differ
    only by each row's rounding to the paisa, so a gap is allowed up to half a paisa per row
    (`rounding_allowance`) and anything wider aborts the build."""
    return {
        "rows": int(len(items)), "lines": int(items["lines"].sum()),
        "cost": _r(items["cost"].sum()), "mrp": _r(items["mrp"].sum()),
        "qty": _r(items["qty"].sum(), 3),
        "cost_missing_lines": int(items["cost_missing_lines"].sum()),
        "mrp_cost_missing": _r(items["mrp_cost_missing"].sum()),
        # + 0.0: a zero gap reads 0.0, never -0.0
        "cost_diff_vs_summary": _r(items["cost"].sum() - summary["cost"].sum(), 4) + 0.0,
        "mrp_diff_vs_summary": _r(items["mrp"].sum() - summary["mrp"].sum(), 4) + 0.0,
        "qty_diff_vs_summary": _r(items["qty"].sum() - summary["qty"].sum(), 4) + 0.0,
        "rounding_allowance": _r(ROUNDING_PER_ROW * (len(items) + len(summary)), 4),
    }


def payers_reconcile(summary: pd.DataFrame, payers: pd.DataFrame) -> dict:
    """formulary_payers beside the summary of the same month: both hold every line, so lines must
    be equal and cost and MRP equal to each row's rounding (as sales_items_block)."""
    return {
        "rows": int(len(payers)), "lines": int(payers["lines"].sum()),
        "cost_diff_vs_summary": _r(payers["cost"].sum() - summary["cost"].sum(), 4) + 0.0,
        "mrp_diff_vs_summary": _r(payers["mrp"].sum() - summary["mrp"].sum(), 4) + 0.0,
        "rounding_allowance": _r(ROUNDING_PER_ROW * (len(payers) + len(summary)), 4),
    }


def hcg_method_block(by_name: pd.DataFrame, rules=()) -> dict:
    """HCG's emailed and MIS figures recomputed on HCG's name method (the payer buckets its own
    figures were made with), for KR and for all hospitals: the scheme views, the brand-rule
    measures (all drugs and per segment, each share of its own drug spend) and the cost per payer
    (every material type). The check that the id method's move does not hide a reading error."""
    def views(d: pd.DataFrame) -> dict:
        return {**scheme_block(d), "brand_rules": rules_block(d, rules),
                "brand_rules_by_segment": {K.SEGMENT_KEY[c]: rules_block(d[d["category"] == c], rules)
                                           for c in K.DRUG_CATEGORIES},
                "by_payer": {str(b): _r(c) for b, c in d.groupby("payer_bucket")["cost"].sum().items()}}
    return {"method": "name (payer_overrides.csv, then the Payer Master's 'Final after Discussion')",
            "kr": views(by_name[by_name["plant"] == C.KR_PLANT]), "all_hospitals": views(by_name)}


def month_report(*, period, sidecar, item_master, result, rules=()) -> dict:
    s = result.tables[C.SUMMARY]
    ck = result.checks
    drugs = ck["drugs"]
    found_pct = K.pct(drugs["lines"] - drugs["not_in_master_lines"], drugs["lines"])
    kr = s[s["plant"] == C.KR_PLANT]
    rep = {
        "period": period,
        "label": C.period_label(period),
        "source": {
            "file": sidecar["source_file"], "sheet": sidecar["sheet"],
            "has_hcg_columns": sidecar["has_hcg_columns"],
            "rows_read": sidecar["rows"], "blank_rows_skipped": sidecar["blank_rows_skipped"],
            "cost_read": sidecar["cost"], "mrp_read": sidecar["mrp"], "qty_read": sidecar["qty"],
            "cost_empty_lines": sidecar["cost_empty_lines"],
            "dates_missing": sidecar["dates_missing"],
            "dates_outside_month": sidecar["dates_outside_month"],
            "patient_types": sidecar["patient_types"],
            "extracted_at": sidecar.get("extracted_at"),
        },
        "published": {
            "lines": int(s["lines"].sum()), "cost": _r(s["cost"].sum()),
            "mrp": _r(s["mrp"].sum()), "qty": _r(s["qty"].sum(), 3),
            "cost_diff": _r(s["cost"].sum() - sidecar["cost"]),
        },
        "item_master": {"file": item_master.path.name, "materials": len(item_master),
                        "flag_column": item_master.flag_column},
        "drugs": {"lines": int(drugs["lines"]),
                  "not_in_master_lines": int(drugs["not_in_master_lines"]),
                  "not_in_master_cost": _r(drugs["not_in_master_cost"]),
                  "found_in_master_pct": _r(found_pct, 4)},
        "unclassified_lines": ck["unclassified_lines"],
        "doctor_unknown_drug_lines": ck["doctor_unknown_drug_lines"],
        "hospitals": {"count": int(s["hospital"].nunique()), "unmapped": [],
                      "names_differ_from_map": ck["hospital_names_differ_from_map"]},
        "payers": {"method": "id" if sidecar.get("payer_id_source") else "name",
                   "id_source": sidecar.get("payer_id_source"), **ck["payers"],
                   # HCG's name method (every month): names it could not find, conflicting rows used
                   "unmatched_names": ck["unmatched_payer_names"],
                   "unmatched_top50": ck["unmatched_payers"],
                   "conflicting_master_names_used": ck["used_conflicting_payers"]},
        "hcg_method": hcg_method_block(ck["hcg_method_summary"], rules),
        "agreement": ck.get("agreement"),
        "kr": {"plant": C.KR_PLANT, **compliance_block(kr), "scheme": scheme_block(kr)},
        "all_hospitals": compliance_block(s),
        "brand_rules": {
            "kr": rules_block(kr, rules), "all_hospitals": rules_block(s, rules),
            "rule_book_items": int(len(result.tables.get(C.RULE_BOOK, ()))),
            "per_doctor_rows": int(len(result.tables.get(C.RULE_BREACH, ()))),
            "reconciliation": rules_reconciliation(s, result.tables[C.RULE_BREACH], rules)
            if C.RULE_BREACH in result.tables else [],
        },
        "warnings": list(sidecar.get("warnings") or []),
    }
    if C.SALES_ITEMS in result.tables:
        rep["sales_items"] = sales_items_block(s, result.tables[C.SALES_ITEMS])
    if C.PAYERS in result.tables:
        rep["payers"]["reconcile"] = payers_reconcile(s, result.tables[C.PAYERS])
    if not sidecar["has_hcg_columns"]:
        rep["warnings"].append("no HCG lookup columns in this month's sheet: agreement not checked")
    if sidecar["dates_missing"]:
        rep["warnings"].append(f"{sidecar['dates_missing']:,} lines have no SALESDATE")
    odd = {k: v for k, v in sidecar["patient_types"].items() if k not in ("IP", "OP")}
    if odd:
        rep["warnings"].append(f"Type values other than IP/OP: {odd}")
    if ck["unclassified_lines"]:
        rep["warnings"].append(f"{ck['unclassified_lines']:,} lines have a material code not "
                               f"starting with 1, 2 or 3 (category Unclassified)")
    if ck["hospital_names_differ_from_map"]:
        rep["warnings"].append("hospital names differ from hospital_map.csv: "
                               + ", ".join(r["his_code"] for r in ck["hospital_names_differ_from_map"]))
    pay = ck["payers"]
    if rep["payers"]["method"] == "name":
        if ck["unmatched_payer_names"]:
            u = pay["by_match"].get(K.MATCH_NAME_UNMATCHED, {})
            rep["warnings"].append(f"{ck['unmatched_payer_names']} payer names are in neither the "
                                   f"Payer Master nor payer_overrides.csv ({u.get('lines', 0):,} lines, "
                                   f"cost {u.get('cost') or 0:,.2f}); counted as CASH(TPA)")
    else:
        nim = pay["not_in_master_total"]
        if nim["lines"]:
            rep["warnings"].append(f"{nim['lines']:,} credit lines, {nim['cost'] / 1e5:,.2f} L, are billed to payer ids "
                                   f"not in HCG's payer master: see payers.not_in_master per unit")
        for m in (K.MATCH_CATEGORY_NA, K.MATCH_CATEGORY_AMBIGUOUS):
            b = pay["by_match"].get(m)
            if b:
                rep["warnings"].append(f"{b['lines']:,} lines ({b['cost'] or 0:,.2f}) are of payers with "
                                       f"'{K.MATCH_LABELS[m]}': counted as Not in payer master")
        for o in pay["overrides_vs_ids"]:
            if o["override_bucket"] != o["id_bucket"]:
                rep["warnings"].append(f"payer_overrides.csv says {o['name']} is {o['override_bucket']}, the payer "
                                       f"master's id says {o['id_bucket']} ({o['id_group']}) at {o['plant']} "
                                       f"({o['lines']:,} lines): the id is used; for HCG to settle")
    ag = ck.get("agreement") or {}
    for what in ("payer", "payer_name_method", "segment"):
        a = ag.get(what)
        if a and (a["lines_pct"] or 0) < 100:
            why = (" — expected where HCG's new payer master disagrees with HCG's own column"
                   if what == "payer" and rep["payers"]["method"] == "id" else "")
            rep["warnings"].append(f"{what} agrees with HCG's column on {a['lines_pct']}% of lines "
                                   f"/ {a['cost_pct']}% of cost (reported, not an error){why}")
    si = rep.get("sales_items")
    if si and si["cost_missing_lines"]:
        rep["warnings"].append(f"{si['cost_missing_lines']:,} lines have a blank cost price (MRP "
                               f"{si['mrp_cost_missing']:,.2f}); counted as cost 0, as HCG's sheet does")
    return rep


def abort_reasons(rep: dict) -> list:
    p, out = rep["period"], []
    src = rep["source"]
    if src["dates_outside_month"]:
        out.append(f"{p}: {src['dates_outside_month']:,} lines have a SALESDATE outside {p} "
                   f"(file {src['file']!r})")
    if rep["published"]["lines"] != src["rows_read"]:
        out.append(f"{p}: published {rep['published']['lines']:,} lines but read {src['rows_read']:,}")
    if abs(rep["published"]["cost_diff"] or 0) > C.MAX_COST_DIFF:
        out.append(f"{p}: published cost {rep['published']['cost']:,.2f} != read cost "
                   f"{src['cost_read']:,.2f}")
    found = rep["drugs"]["found_in_master_pct"]
    if found is not None and found < C.MIN_DRUGS_IN_MASTER_PCT:
        out.append(f"{p}: only {found}% of drug lines are in the {p} Item Master "
                   f"({rep['item_master']['file']!r}); need {C.MIN_DRUGS_IN_MASTER_PCT}%")
    si = rep.get("sales_items")
    if si:
        if si["lines"] != rep["published"]["lines"]:
            out.append(f"{p}: sales_items holds {si['lines']:,} lines but the summary "
                       f"{rep['published']['lines']:,}")
        for k in ("cost", "mrp"):
            if abs(si[f"{k}_diff_vs_summary"] or 0) > si["rounding_allowance"]:
                out.append(f"{p}: sales_items {k} differs from the summary by "
                           f"{si[f'{k}_diff_vs_summary']:,.4f}, more than rounding "
                           f"({si['rounding_allowance']:,.4f})")
        if abs(si["qty_diff_vs_summary"] or 0) > 1e-6:
            out.append(f"{p}: sales_items qty differs from the summary by {si['qty_diff_vs_summary']}")
        if si["cost_missing_lines"] != src["cost_empty_lines"]:
            out.append(f"{p}: sales_items counts {si['cost_missing_lines']:,} blank-cost lines but "
                       f"the read found {src['cost_empty_lines']:,}")
    pr = (rep.get("payers") or {}).get("reconcile")
    if pr:
        if pr["lines"] != rep["published"]["lines"]:
            out.append(f"{p}: formulary_payers holds {pr['lines']:,} lines but the summary "
                       f"{rep['published']['lines']:,}")
        for k in ("cost", "mrp"):
            if abs(pr[f"{k}_diff_vs_summary"] or 0) > pr["rounding_allowance"]:
                out.append(f"{p}: formulary_payers {k} differs from the summary by {pr[f'{k}_diff_vs_summary']:,.4f}, "
                           f"more than rounding ({pr['rounding_allowance']:,.4f})")
    for problem in (rep.get("brand_rules") or {}).get("reconciliation") or []:
        out.append(f"{p}: brand rules do not reconcile: {problem}")
    cat = (rep.get("agreement") or {}).get("category")
    if cat:
        for k in ("lines_pct", "cost_pct"):
            if cat[k] is not None and cat[k] < C.MIN_CATEGORY_AGREEMENT_PCT:
                out.append(f"{p}: our formulary class agrees with HCG's column on only "
                           f"{cat[k]}% ({k.split('_')[0]}); need {C.MIN_CATEGORY_AGREEMENT_PCT}%")
    return out


def check(reports: list) -> None:
    reasons = [r for rep in reports for r in abort_reasons(rep)]
    if reasons:
        raise BuildError("validation failed, nothing published:\n  " + "\n  ".join(reasons))


def payer_master_report(book, overrides: dict, choices: dict) -> dict:
    """The payer master as read: its id sheet (customers and agreements keyed by unit, the
    duplicates, 'Nill' and '#N/A' rows, the customers under two categories with the choice used,
    the ids that are both a CUSTOMERID and an AGREEMENTID, the groups), its name sheet (HCG's
    name method), payer_overrides.csv and payer_category_choices.csv."""
    return {
        "file": book.path.name, "id_sheet": book.id_sheet, "name_sheet": book.name_sheet,
        "rows": book.rows, "customers": len(book.customers), "agreements": len(book.agreements),
        "report": book.report,
        "rule": "id months: (unit, PAYER1ID) -> CUSTOMERID, then AGREEMENTID at the same unit",
        "name_rule": "first row in sheet order per normalised CUSTOMERNAME",
        "name_rows": book.name_rows, "bucket_column": book.bucket_column, "names": len(book.names),
        "conflicting_names": book.conflicts,
        "overrides": sum(len(v) for v in overrides.values()),
        "category_choices": [{"plant": p, "customer_id": c, "bucket": b} for (p, c), b in sorted(choices.items())],
    }
