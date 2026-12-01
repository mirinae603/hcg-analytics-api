"""The live voice conversation's settings: Azure Voice Live, read from the environment at call time.

A live conversation (app/ai/voice_live_bridge.py) talks to Azure Voice Live, Microsoft's
real-time speech service, over a WebSocket from this server; the browser only ever talks to this
server, so no key reaches it. The Speech resource that speaks the HTTPS fallback's replies
(app/ai/tts.py) serves Voice Live too, so the same key and region are used unless a separate
endpoint is set.

    VOICE_LIVE                  on (the default) or off. Off = the chat's Talk uses the HTTPS
                                conversation (GET /ai/status says "live": false).
    AZURE_SPEECH_KEY            the Speech resource's key (a secret), shared with tts.py.
    AZURE_SPEECH_REGION         its region, e.g. centralindia, shared with tts.py.
    AZURE_VOICELIVE_MODEL       the model that talks and decides turns; default DEFAULT_MODEL.
    AZURE_VOICELIVE_VOICE       the Azure voice it speaks with; default DEFAULT_VOICE.
    AZURE_VOICELIVE_RATE        how fast that voice speaks, 1 = Azure's normal pace; default
                                DEFAULT_RATE, within RATE_RANGE. Unlike the others, a value that
                                is not valid only falls back to DEFAULT_RATE (logged once).
    AZURE_VOICELIVE_API_VERSION default DEFAULT_API_VERSION.
    AZURE_VOICELIVE_ENDPOINT    optional, with AZURE_VOICELIVE_KEY: another resource's https://
    AZURE_VOICELIVE_KEY         endpoint (an AI Foundry resource, say) and its key; both or neither.
    VOICE_LIVE_IDLE_S           seconds without activity before a conversation ends (IDLE_RANGE_S).
    VOICE_LIVE_MAX_S            the longest a conversation may last (MAX_RANGE_S).
    VOICE_LIVE_MAX_CONVERSATIONS conversations at once on this replica (CONVERSATIONS_RANGE).

Any other value that is set but not valid turns live conversations off (the HTTPS conversation is used)
and is logged once by its NAME, never its value. Read on every call, so a change needs only a
restart of the revision that reads it.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional
from urllib.parse import urlencode, urlsplit

from app.ai import tts

log = logging.getLogger(__name__)

# Microsoft's own real-time model, the Lite tier: the fastest to answer in the live tests of
# 2026-11-30 (0.48 s from the end of speech to its first audio, 0.32 s to a tool call), the
# cheapest, and processed in India. gpt-4.1-mini (Standard, also processed in India) is the
# alternative while this one is in preview.
DEFAULT_MODEL = "microsoft-realtime-flash-1"
# The MAI Indian English voice the HTTPS replies use (tts.DEFAULT_VOICE), in the model Microsoft
# built for real-time agents: 0.44-0.52 s to first audio against 0.93-1.02 s for
# en-IN-Priya:MAI-Voice-2.1, which stays an option.
DEFAULT_VOICE = "en-IN-Priya:MAI-Voice-2.1-Flash"
DEFAULT_API_VERSION = "2026-04-10"
# The voice speaks 15% faster than Azure's normal pace (the user's decision of 2026-12-01): the
# spoken summary stays at about 25 words and 3 figures, said in less time. Voice Live takes the
# rate as a string from "0.5" to "1.5" in session.update's voice object.
DEFAULT_RATE = "1.15"
RATE_RANGE = (Decimal("0.5"), Decimal("1.5"))
DEFAULT_IDLE_S = 120
DEFAULT_MAX_S = 900
DEFAULT_MAX_CONVERSATIONS = 4
# The ranges a setting may take. A conversation ends at the latest after MAX_ALLOWED_S: Azure ends
# a Voice Live connection after 60 minutes. Each live conversation can carry an analysis, and this
# replica's memory is sized for a few of those at once.
IDLE_RANGE_S = (30, 600)
MAX_ALLOWED_S = 2700
MAX_RANGE_S = (60, MAX_ALLOWED_S)
CONVERSATIONS_RANGE = (1, 20)

_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,63}$")
_API_VERSION = re.compile(r"^\d{4}-\d{2}-\d{2}(?:-preview)?$")
_RATE = re.compile(r"^[0-9](?:\.[0-9]{1,2})?$")
_ON = frozenset({"", "on", "1", "true", "yes"})
_OFF = frozenset({"off", "0", "false", "no"})
_PATH = "/voice-live/realtime"


@dataclass(frozen=True)
class Settings:
    key: str
    host: str
    model: str
    voice: str
    api_version: str
    idle_s: int
    max_s: int
    max_conversations: int
    rate: str = DEFAULT_RATE


class _Bad(Exception):
    """A set value that is not valid; its argument is the variable's name."""


def _number(name: str, default: int, bounds: tuple[int, int]) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    if not raw.isdigit() or not bounds[0] <= int(raw) <= bounds[1]:
        raise _Bad(name)
    return int(raw)


def _rate() -> str:
    """AZURE_VOICELIVE_RATE as Voice Live takes it: a decimal string with at most two places,
    within RATE_RANGE. A value that is not valid falls back to DEFAULT_RATE, logged once by the
    variable's name: a wrong pace is no reason to turn live conversations off."""
    raw = os.getenv("AZURE_VOICELIVE_RATE", "").strip()
    if not raw:
        return DEFAULT_RATE
    if _RATE.match(raw) and RATE_RANGE[0] <= Decimal(raw) <= RATE_RANGE[1]:
        return raw
    if "AZURE_VOICELIVE_RATE" not in _warned:
        _warned.add("AZURE_VOICELIVE_RATE")
        log.warning("live voice rate: AZURE_VOICELIVE_RATE is not valid, using %s", DEFAULT_RATE)
    return DEFAULT_RATE


def _host() -> tuple[str, str]:
    """(host, key) for the connection: AZURE_VOICELIVE_ENDPOINT's host and AZURE_VOICELIVE_KEY
    when set (both or neither), else the Speech resource's regional host and key. ("", "") when
    the Speech key or region is not set."""
    endpoint = os.getenv("AZURE_VOICELIVE_ENDPOINT", "").strip()
    own_key = os.getenv("AZURE_VOICELIVE_KEY", "").strip()
    if endpoint or own_key:
        if not (endpoint and own_key):
            raise _Bad("AZURE_VOICELIVE_ENDPOINT" if own_key else "AZURE_VOICELIVE_KEY")
        parts = urlsplit(endpoint)
        if parts.scheme != "https" or not parts.hostname or parts.path not in ("", "/") or parts.query \
                or parts.username or parts.port:
            raise _Bad("AZURE_VOICELIVE_ENDPOINT")
        return parts.hostname, own_key
    key = os.getenv("AZURE_SPEECH_KEY", "").strip()
    region = os.getenv("AZURE_SPEECH_REGION", "").strip()
    if not key or not region:
        return "", ""
    if not tts.REGION_PATTERN.match(region):
        raise _Bad("AZURE_SPEECH_REGION")
    return f"{region}.api.cognitive.microsoft.com", key


def _read() -> tuple[Optional[Settings], Optional[str]]:
    """(settings, None) when set up, (None, None) when off or not set up, (None, variable name)
    when a set value is not valid."""
    switch = os.getenv("VOICE_LIVE", "").strip().lower()
    if switch in _OFF:
        return None, None
    try:
        if switch not in _ON:
            raise _Bad("VOICE_LIVE")
        host, key = _host()
        if not host:
            return None, None
        model = os.getenv("AZURE_VOICELIVE_MODEL", "").strip() or DEFAULT_MODEL
        if not _MODEL.match(model):
            raise _Bad("AZURE_VOICELIVE_MODEL")
        voice = os.getenv("AZURE_VOICELIVE_VOICE", "").strip() or DEFAULT_VOICE
        if len(voice) > tts.MAX_VOICE_CHARS or not tts.VOICE_PATTERN.fullmatch(voice):
            raise _Bad("AZURE_VOICELIVE_VOICE")
        api_version = os.getenv("AZURE_VOICELIVE_API_VERSION", "").strip() or DEFAULT_API_VERSION
        if not _API_VERSION.match(api_version):
            raise _Bad("AZURE_VOICELIVE_API_VERSION")
        return Settings(key, host, model, voice, api_version,
                        _number("VOICE_LIVE_IDLE_S", DEFAULT_IDLE_S, IDLE_RANGE_S),
                        _number("VOICE_LIVE_MAX_S", DEFAULT_MAX_S, MAX_RANGE_S),
                        _number("VOICE_LIVE_MAX_CONVERSATIONS", DEFAULT_MAX_CONVERSATIONS,
                                CONVERSATIONS_RANGE),
                        _rate()), None
    except _Bad as bad:
        return None, bad.args[0]


# The variables already warned about, so a bad value is logged once, not on every status check.
_warned: set[str] = set()


def settings() -> Optional[Settings]:
    """The live voice's settings, or None when it is off, not set up or a value is not valid
    (problem() names it)."""
    cfg, bad = _read()
    if bad and bad not in _warned:
        _warned.add(bad)
        log.warning("live voice is off: %s is not valid", bad)
    return cfg


def problem() -> Optional[str]:
    """The name of the variable whose value is not valid, or None."""
    return _read()[1]


def configured() -> bool:
    return settings() is not None


def url(cfg: Settings) -> str:
    """The Voice Live WebSocket URL. It never holds the key, which goes in a header (headers)."""
    query = urlencode({"api-version": cfg.api_version, "model": cfg.model})
    return f"wss://{cfg.host}{_PATH}?{query}"


def headers(cfg: Settings) -> dict[str, str]:
    return {"api-key": cfg.key, "User-Agent": tts.USER_AGENT}
