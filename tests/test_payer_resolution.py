# tests/test_payer_resolution.py — the payer of one sales line by payer id (classify.resolve_payer_id),
# the payer group keys and the masking of payer names that hold a person's name. Pure functions.
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.etl.formulary import classify as K
from app.etl.formulary.masters import PayerEntry


def entry(cid, plant, group, bucket, cats, aid=None, name="A PAYER"):
    return PayerEntry(cid, aid, plant, name, group, bucket, frozenset(cats))


BOOK = SimpleNamespace(
    customers={("HC05", "1001"): entry("1001", "HC05", "ECHS", "GOV", {"GOV"}, name="ECHS"),
               ("HC38", "8786"): entry("8786", "HC38", "Govt Schemes", None, set()),
               ("HO01", "3001"): entry("3001", "HO01", "Corporate PSU", None, {"GOV", "CASH(TPA)"})},
    agreements={("HC05", "5002"): entry("1002", "HC05", "Govt Schemes", "GOV", {"GOV"}, aid="5002",
                                        name="STATE SCHEME")})


@pytest.mark.parametrize("payer1", [None, "", "Blank ", "\xa0"])
def test_a_blank_payer_is_a_cash_bill_whatever_its_id(payer1):
    assert K.resolve_payer_id("HC05", payer1, None, BOOK) == ("CASH", "Cash", "cash", None, None)
    assert K.resolve_payer_id("HC05", payer1, "1001", BOOK)[:3] == ("CASH", "Cash", "cash")


def test_a_credit_bill_without_an_id_is_not_in_the_payer_master():
    assert K.resolve_payer_id("HC05", "ECHS", None, BOOK) == (
        "NOT IN PAYER MASTER", "Not in payer master", "no_id", None, None)


def test_the_customer_id_at_the_unit():
    assert K.resolve_payer_id("HC05", "Echs Kr", 1001.0, BOOK) == ("GOV", "ECHS", "customer_id", "1001", "ECHS")


def test_the_agreement_id_at_the_unit_when_no_customer_has_it():
    assert K.resolve_payer_id("HC05", "x", "5002", BOOK) == ("GOV", "Govt Schemes", "agreement_id", "5002",
                                                             "STATE SCHEME")


def test_the_same_id_at_another_unit_is_unknown():
    assert K.resolve_payer_id("HC06", "ECHS", "1001", BOOK) == (
        "NOT IN PAYER MASTER", "Not in payer master", "unknown_id", "1001", None)


def test_a_customer_without_a_single_category_is_not_in_the_payer_master():
    assert K.resolve_payer_id("HC38", "x", "8786", BOOK)[:3] == ("NOT IN PAYER MASTER", "Not in payer master",
                                                                 "category_na")
    assert K.resolve_payer_id("HO01", "x", "3001", BOOK)[2] == "category_ambiguous"


def test_the_name_method_reports_its_match():
    assert K.resolve_payer("", "2026-07") == ("CASH", K.MATCH_CASH)
    assert K.resolve_payer("X", "2026-07", {"X": "GOV"}) == ("GOV", K.MATCH_NAME_MASTER)
    assert K.resolve_payer("X", "2026-07", {}, {"X": [(None, None, "GOV")]}) == ("GOV", K.MATCH_NAME_OVERRIDE)
    assert K.resolve_payer("Y", "2026-07", {}) == ("CASH(TPA)", K.MATCH_NAME_UNMATCHED)
    assert set(K.MATCH_LABELS) >= {K.MATCH_CASH, K.MATCH_NAME_UNMATCHED, K.MATCH_CATEGORY_AMBIGUOUS}


@pytest.mark.parametrize("bucket, group, key", [
    ("GOV", "CGHS", "GOV:cghs"), ("CASH(TPA)", "Insurance(Tpa)", "CASH(TPA):insurance-tpa"),
    ("GOV", "Corporate PSU", "GOV:corporate-psu"), ("CASH(TPA)", "Corporate PSU", "CASH(TPA):corporate-psu"),
    ("GOV", "Govt-Others", "GOV:govt-others"), ("CASH", "Cash", "CASH:cash"),
    ("NOT IN PAYER MASTER", "Not in payer master", "NOT IN PAYER MASTER:not-in-master"),
    ("GOV", "Group not available (no payer id)", "GOV:no-id"),
])
def test_payer_group_keys(bucket, group, key):
    assert K.payer_group_key(bucket, group) == key


def test_a_name_holding_a_person_is_withheld():
    assert K.mask_payer_name("Dr A Sample Research", "Corporate PVT", "123") == \
        "Corporate PVT payer 123 (name withheld)"
    assert K.mask_payer_name("MRS. B SAMPLE", "Individuals", None) == "Individuals payer without id (name withheld)"
    for company in ("CGHS", "Star Health and Allied Insurance", "M/S Acme Ltd", "ADRIAN SYSTEMS", None):
        assert K.mask_payer_name(company, "x", "1") == company


@pytest.mark.parametrize("raw, want", [("CASH(TPA)", "CASH(TPA)"), ("Cash (TPA)", "CASH(TPA)"), (" gov", "GOV"),
                                       ("#N/A", None), (None, None), ("", None)])
def test_norm_category(raw, want):
    assert K.norm_category(raw) == want


def test_an_unknown_category_is_an_error():
    for bad in ("CASH", "CREDIT"):
        with pytest.raises(ValueError, match="unknown Payer Category Type"):
            K.norm_category(bad)
