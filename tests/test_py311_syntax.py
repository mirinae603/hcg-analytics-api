# tests/test_py311_syntax.py — production runs on python:3.11-slim (Dockerfile) while development
# may run a newer Python: every module of the app must parse as Python 3.11 (no `type` aliases,
# no PEP 695 generics, nothing newer).
from __future__ import annotations

import ast
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
SOURCES = sorted(APP.rglob("*.py"))


def test_there_are_sources():
    assert len(SOURCES) > 50


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(APP)))
def test_every_app_module_parses_as_python_3_11(path):
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 11))
