# tests/test_voice_live_config.py — the live conversation's settings (app/ai/voice_live_config.py):
# defaults, every bad value (live voice off, the variable named, its value never logged), the
# switch, the ranges, the endpoint/key pair, that the URL never holds the key, and the speaking rate
# (a bad one falls back to the default instead of turning live voice off).
from __future__ import annotations

import logging

import pytest

from app.ai import voice_live_config as C

KEY = "speech-key-0123456789abcdef-SECRET"
VARIABLES = ("VOICE_LIVE", "AZURE_VOICELIVE_MODEL", "AZURE_VOICELIVE_VOICE", "AZURE_VOICELIVE_RATE",
             "AZURE_VOICELIVE_API_VERSION",
             "AZURE_VOICELIVE_ENDPOINT", "AZURE_VOICELIVE_KEY", "VOICE_LIVE_IDLE_S", "VOICE_LIVE_MAX_S",
             "VOICE_LIVE_MAX_CONVERSATIONS")


@pytest.fixture(autouse=True)
def speech(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", KEY)
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralindia")
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(C, "_warned", set())


def test_the_defaults():
    cfg = C.settings()
    assert cfg == C.Settings(KEY, "centralindia.api.cognitive.microsoft.com", "microsoft-realtime-flash-1",
                             "en-IN-Priya:MAI-Voice-2.1-Flash", "2026-04-10", 120, 900, 4, "1.15")
    assert cfg.rate == C.DEFAULT_RATE == "1.15"
    assert C.configured() and C.problem() is None


def test_the_url_has_the_region_version_and_model_and_never_the_key():
    cfg = C.settings()
    assert C.url(cfg) == ("wss://centralindia.api.cognitive.microsoft.com/voice-live/realtime"
                          "?api-version=2026-04-10&model=microsoft-realtime-flash-1")
    assert KEY not in C.url(cfg) and C.headers(cfg)["api-key"] == KEY


@pytest.mark.parametrize("value", ["off", "OFF", "0", "false", "no"])
def test_off_turns_it_off_without_a_warning(monkeypatch, caplog, value):
    monkeypatch.setenv("VOICE_LIVE", value)
    with caplog.at_level(logging.WARNING):
        assert not C.configured() and C.problem() is None
    assert caplog.text == ""


@pytest.mark.parametrize("missing", ["AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION"])
def test_not_set_up_without_the_speech_key_or_region(monkeypatch, missing):
    monkeypatch.delenv(missing)
    assert not C.configured() and C.problem() is None


@pytest.mark.parametrize("name, value", [
    ("VOICE_LIVE", "maybe"),
    ("AZURE_SPEECH_REGION", "Central India"),
    ("AZURE_VOICELIVE_MODEL", "gpt 4o"), ("AZURE_VOICELIVE_MODEL", "-flash"), ("AZURE_VOICELIVE_MODEL", "m" * 65),
    ("AZURE_VOICELIVE_MODEL", "model&key=x"),
    ("AZURE_VOICELIVE_VOICE", "Priya"), ("AZURE_VOICELIVE_VOICE", "en-IN-Priya<x"),
    ("AZURE_VOICELIVE_API_VERSION", "latest"), ("AZURE_VOICELIVE_API_VERSION", "2026-04-10&x=1"),
    ("VOICE_LIVE_IDLE_S", "29"), ("VOICE_LIVE_IDLE_S", "601"), ("VOICE_LIVE_IDLE_S", "two"),
    ("VOICE_LIVE_MAX_S", "59"), ("VOICE_LIVE_MAX_S", str(C.MAX_ALLOWED_S + 1)), ("VOICE_LIVE_MAX_S", "-5"),
    ("VOICE_LIVE_MAX_CONVERSATIONS", "0"), ("VOICE_LIVE_MAX_CONVERSATIONS", "21"),
])
def test_a_bad_value_turns_it_off_and_names_the_variable_once_never_the_value(monkeypatch, caplog, name, value):
    monkeypatch.setenv(name, value)
    with caplog.at_level(logging.WARNING):
        assert C.settings() is None and C.settings() is None
    assert not C.configured() and C.problem() == name
    assert caplog.text.count(f"live voice is off: {name} is not valid") == 1
    assert value not in caplog.text and KEY not in caplog.text


@pytest.mark.parametrize("name, low, high", [("VOICE_LIVE_IDLE_S", 30, 600), ("VOICE_LIVE_MAX_S", 60, 2700),
                                             ("VOICE_LIVE_MAX_CONVERSATIONS", 1, 20)])
def test_the_ranges_take_their_ends(monkeypatch, name, low, high):
    field = {"VOICE_LIVE_IDLE_S": "idle_s", "VOICE_LIVE_MAX_S": "max_s",
             "VOICE_LIVE_MAX_CONVERSATIONS": "max_conversations"}[name]
    for value in (low, high):
        monkeypatch.setenv(name, str(value))
        assert getattr(C.settings(), field) == value


def test_another_resource_needs_its_endpoint_and_key_together(monkeypatch):
    monkeypatch.setenv("AZURE_VOICELIVE_ENDPOINT", "https://hcg-foundry.services.ai.azure.com")
    assert C.settings() is None and C.problem() == "AZURE_VOICELIVE_KEY"
    monkeypatch.setenv("AZURE_VOICELIVE_KEY", "own-key")
    cfg = C.settings()
    assert cfg.host == "hcg-foundry.services.ai.azure.com" and cfg.key == "own-key"
    assert C.url(cfg).startswith("wss://hcg-foundry.services.ai.azure.com/voice-live/realtime?")
    monkeypatch.delenv("AZURE_VOICELIVE_ENDPOINT")
    assert C.settings() is None and C.problem() == "AZURE_VOICELIVE_ENDPOINT"


@pytest.mark.parametrize("endpoint", ["http://hcg.services.ai.azure.com", "https://hcg.example/path",
                                      "https://user@hcg.example", "https://hcg.example:8443", "hcg.example",
                                      "https://hcg.example/?x=1"])
def test_an_endpoint_must_be_a_plain_https_host(monkeypatch, endpoint):
    monkeypatch.setenv("AZURE_VOICELIVE_ENDPOINT", endpoint)
    monkeypatch.setenv("AZURE_VOICELIVE_KEY", "own-key")
    assert C.settings() is None and C.problem() == "AZURE_VOICELIVE_ENDPOINT"


def test_the_other_voice_is_accepted(monkeypatch):
    monkeypatch.setenv("AZURE_VOICELIVE_VOICE", "en-IN-Priya:MAI-Voice-2.1")
    monkeypatch.setenv("AZURE_VOICELIVE_MODEL", "gpt-4.1-mini")
    cfg = C.settings()
    assert (cfg.voice, cfg.model) == ("en-IN-Priya:MAI-Voice-2.1", "gpt-4.1-mini")


@pytest.mark.parametrize("value, rate", [("1.15", "1.15"), ("0.5", "0.5"), ("1.5", "1.5"), ("1", "1"),
                                         ("1.50", "1.50"), (" 1.2 ", "1.2"), ("", "1.15"), ("  ", "1.15")])
def test_the_rate_takes_a_value_in_voice_lives_range(monkeypatch, caplog, value, rate):
    monkeypatch.setenv("AZURE_VOICELIVE_RATE", value)
    with caplog.at_level(logging.WARNING):
        assert C.settings().rate == rate
    assert caplog.text == ""


@pytest.mark.parametrize("value", ["0.49", "1.51", "2", "0", "1.155", "fast", "1,15", ".9", "1.", "+1.1", "-1",
                                   "1e0", "nan", "inf", "١.٢", "1.1.1"])
def test_a_bad_rate_falls_back_to_the_default_and_is_logged_once_by_name(monkeypatch, caplog, value):
    monkeypatch.setenv("AZURE_VOICELIVE_RATE", value)
    with caplog.at_level(logging.WARNING):
        assert C.settings().rate == C.DEFAULT_RATE and C.settings().rate == C.DEFAULT_RATE
    # Live voice stays on: a wrong pace is not a reason to fall back to the HTTPS conversation.
    assert C.configured() and C.problem() is None
    # Logged once, by the variable's name only: the message holds the default, never the value.
    assert [r.getMessage() for r in caplog.records] == ["live voice rate: AZURE_VOICELIVE_RATE is not valid, using 1.15"]
