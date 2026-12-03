"""The AI report tools (app/ai/hcg_reports.py, app/ai/kpi_registry.py) call the dashboard handlers
directly as Python functions, with the keywords they had before the v8 filters (Region, FY, Status,
Mnc, list values). Every new parameter must read its untouched Query(None) default as "not given",
so a direct call answers exactly as the HTTP call without the new parameters does."""
from __future__ import annotations

import inspect

import pytest
from fastapi.encoders import jsonable_encoder

from app.ai import hcg_reports as H
from app.api import brand_rules as B
from app.api import formulary as F
from app.api import spend as S
from app.core.config import settings
from tests.test_brand_rules_api import rules_data  # noqa: F401  (the fixture, used by `reports`)
from tests.test_hcg_reports import reports  # noqa: F401
from tests.test_spend_oof_purchase_api import write_oof_tables

AUG = "2026-08"
# (handler, its route, the keywords the report tools send)
CALLS = [
    (F.formulary_overview, "/formulary/overview", {"Plant": "HC05", "Month": AUG, "Type": "IP", "Method": "mean"}),
    (F.formulary_doctors, "/formulary/doctors", {"Month": AUG, "Segment": "onco", "Payer": "GOV"}),
    (F.formulary_doctors, "/formulary/doctors", {"Month": AUG, "Material": "100002"}),
    (F.formulary_items, "/formulary/items", {"Month": AUG, "Group": "C"}),
    (F.formulary_items, "/formulary/items", {"Plant": "HC05", "Month": AUG, "Doctor": "D1"}),
    (F.formulary_scheme_items, "/formulary/scheme/items", {"Month": AUG, "Kind": "preferred"}),
    (B.rules_overview, "/formulary/rules/overview", {"Plant": "HC05", "Month": AUG}),
    (B.rules_items, "/formulary/rules/items", {"Month": AUG, "Measure": "restricted_scheme"}),
    (B.rules_doctors, "/formulary/rules/doctors", {"Month": AUG, "Measure": "restricted_scheme"}),
    (B.rules_book, "/formulary/rules/book", {"Month": AUG}),
    (S.spend_scheme_overview, "/spend/scheme/overview", {"Month": AUG, "Type": "IP"}),
    (S.spend_scheme_items, "/spend/scheme/items", {"Month": AUG, "Group": "attis"}),
    (S.spend_scheme_doctors, "/spend/scheme/doctors", {"Month": AUG}),
    (S.spend_attis_overview, "/spend/attis/overview", {"Plant": "HC05", "Month": AUG}),
    (S.spend_attis_items, "/spend/attis/items", {"Month": AUG}),
    (S.spend_attis_doctors, "/spend/attis/doctors", {"Month": AUG}),
    (S.spend_attis_consumption, "/spend/attis/consumption", {"Month": AUG, "Payer": "GOV"}),
    (S.spend_cash_overview, "/spend/cash/overview", {"Month": AUG, "Payer": "CASH"}),
    (S.spend_cash_items, "/spend/cash/items", {"Month": AUG}),
    (S.spend_cash_doctors, "/spend/cash/doctors", {"Month": AUG}),
    (S.spend_oof_overview, "/spend/oof/overview", {"Month": AUG, "Type": "IP"}),
    (S.spend_oof_items, "/spend/oof/items", {"Month": AUG}),
    (S.spend_oof_vendors, "/spend/oof/vendors", {"Month": AUG}),
]


@pytest.fixture()
def handlers(reports, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "PURCHASE_DATA_DIR", str(reports / "purchase"))
    write_oof_tables(reports / "purchase")
    S.clear_caches()
    return reports


@pytest.mark.parametrize("fn,path,kw", CALLS, ids=[f"{c[1]}:{'+'.join(c[2])}" for c in CALLS])
def test_a_direct_call_with_the_old_keywords_answers_as_the_route(fn, path, kw, handlers, client):
    paged = "request" in inspect.signature(fn).parameters
    direct = fn(H._req(page=0, page_size=25), **kw) if paged else fn(**kw)
    r = client.get(path, params={**kw, **({"page": 0, "page_size": 25} if paged else {})})
    assert r.status_code == 200, r.text
    assert jsonable_encoder(direct) == r.json()


def test_every_new_parameter_is_a_query_default():
    for fn, _, _ in CALLS:
        params = inspect.signature(fn).parameters
        for name in ("Region", "FY", "Status", "Mnc"):
            if name in params:
                assert params[name].default is not inspect.Parameter.empty, (fn.__name__, name)
