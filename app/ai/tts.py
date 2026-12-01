"""Spoken replies for the AI Analyst's voice conversation: short text -> audio, through Azure AI Speech.

In a voice conversation the browser plays the reply aloud. The words are written by the server
(app/ai/speech.py build_speech, from the chat's answer); this module only turns them into
audio with an Azure AI Speech voice, through its text-to-speech REST API (one HTTPS
POST per reply, no SDK, no WebSocket).

Nothing is kept. The text goes to Azure for the one call and the audio goes back to the browser;
neither is written or logged. The only thing held in memory is the audio of the few fixed
phrases (PHRASES in app/ai/voice_reply.py), which hold no data. What is sent to Azure is the
spoken summary of an answer: figures, hospital and brand names, never patient data.

Configuration (environment, read on every call, so setting it needs only a restart of the
revision that reads it):
    AZURE_SPEECH_KEY            the Speech resource's key (a secret). Unset = spoken replies are
                                off: GET /ai/status says "speech": false and a conversation
                                shows the reply on screen instead.
    AZURE_SPEECH_REGION         the resource's region, e.g. centralindia. Required with the key.
    AZURE_SPEECH_VOICE          optional; default DEFAULT_VOICE (Indian English).
    AZURE_SPEECH_OUTPUT_FORMAT  optional; one of FORMATS, default DEFAULT_FORMAT.

A value that is set but not valid (a region with capitals, a voice name that is not valid, a
format not in FORMATS) turns spoken replies off as well, and is logged once by name, never by
value.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional
from xml.sax.saxutils import escape

import httpx

log = logging.getLogger(__name__)

# Microsoft's MAI Indian English voice: natural and fluent, about 1.3 s to synthesise a reply.
# en-IN-NeerjaNeural is faster (0.4-0.7 s) but sounds robotic; the Dragon HD voices take 3-5 s,
# too slow for a conversation (measured 2026-11-28).
DEFAULT_VOICE = "en-IN-Priya:MAI-Voice-2.1"
DEFAULT_FORMAT = "audio-24khz-48kbitrate-mono-mp3"
# The output formats allowed, and the media type each is sent with. MP3 only: every browser's
# decodeAudioData reads it, Safari included, which is not true of Ogg or WebM Opus.
FORMATS = {
    "audio-24khz-48kbitrate-mono-mp3": "audio/mpeg",
    "audio-16khz-32kbitrate-mono-mp3": "audio/mpeg",
}
# A spoken reply is one or two sentences (up to about 70 words, about 500 characters). Anything
# near this is not a spoken reply, and Azure bills per character.
MAX_TEXT_CHARS = 1000
USER_AGENT = "hcg-analytics-api"
# One synthesis may take BUDGET_S in all, retry included, so the reply is in the browser before
# its own wait runs out (12 s). httpx has no limit on a whole reply (its read timeout is the
# wait for each piece, so a reply that trickles in never trips it), so each try runs on a
# thread of its own and the caller stops waiting when the budget is spent; that thread then
# stops at the next piece of the reply, or at its read timeout if nothing more comes.
# A retry is tried only when RETRY_MIN_LEFT_S of it are left, and only for a failure that is
# likely gone a moment later (no connection, busy, rate-limited).
TIMEOUT = httpx.Timeout(6.0, connect=3.0)
BUDGET_S = 8.0
RETRY_MIN_LEFT_S = 3.0
# The most syntheses running at once in this process. Every conversation asks for one reply at
# a time, so this is many conversations; past it a reply waits for a free thread, inside its
# own budget.
MAX_PARALLEL = 8
RETRY_PAUSE_S = 0.25
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

# An Azure region name. Public: the live voice (app/ai/voice_live_config.py) reads the same
# AZURE_SPEECH_REGION and checks it the same way.
REGION_PATTERN = re.compile(r"^[a-z0-9]{3,32}$")
# A voice name, matched whole: a neural voice ("en-IN-NeerjaNeural") or a named model of one
# ("en-IN-Priya:MAI-Voice-2.1", "en-IN-Neerja:DragonHDLatestNeural"). No quote, "<", ">", "&",
# "=", "/" or space can be in one, so it can never break out of the SSML attribute. Public: the
# live voice's name (AZURE_VOICELIVE_VOICE) is checked by it too.
VOICE_PATTERN = re.compile(r"[a-z]{2,3}-[A-Z]{2}-[A-Z][A-Za-z]*(?:Neural|:[A-Za-z][A-Za-z0-9]*(?:[-.][A-Za-z0-9]+)*)")
# The longest voice name read; Azure's are well under it.
MAX_VOICE_CHARS = 64
# Characters XML 1.0 does not allow at all, not even escaped (control characters, lone
# surrogates, U+FFFE/U+FFFF). Azure refuses the whole request over one of them.
_NOT_XML = re.compile("[^\x09\x0a\x0d\x20-퟿-�\U00010000-\U0010ffff]")

NOT_SET_UP = "Spoken replies are not set up on this server."
FAILED = "Couldn't say the reply aloud."

# The clock and the pause between tries, as names the tests can replace.
_clock = time.monotonic
_sleep = time.sleep


class SpeechError(Exception):
    """A failure the user should read in plain words. `status` is the HTTP status to answer.
    `upstream` is Azure's own HTTP status when Azure answered, and `cause` a short label of
    what failed; both are for the connection check and the log, never shown to the user."""

    def __init__(self, status: int, message: str, *, upstream: Optional[int] = None,
                 cause: Optional[str] = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.upstream = upstream
        self.cause = cause


@dataclass(frozen=True)
class Settings:
    key: str
    region: str
    voice: str
    fmt: str
    mime: str


def _read() -> tuple[Optional[Settings], Optional[str]]:
    """(settings, None) when set up, (None, None) when not set up, (None, variable name) when
    a value is set but not valid."""
    key = os.getenv("AZURE_SPEECH_KEY", "").strip()
    region = os.getenv("AZURE_SPEECH_REGION", "").strip()
    if not key or not region:
        return None, None
    voice = os.getenv("AZURE_SPEECH_VOICE", "").strip() or DEFAULT_VOICE
    fmt = os.getenv("AZURE_SPEECH_OUTPUT_FORMAT", "").strip() or DEFAULT_FORMAT
    if not REGION_PATTERN.match(region):
        return None, "AZURE_SPEECH_REGION"
    if len(voice) > MAX_VOICE_CHARS or not VOICE_PATTERN.fullmatch(voice):
        return None, "AZURE_SPEECH_VOICE"
    if fmt not in FORMATS:
        return None, "AZURE_SPEECH_OUTPUT_FORMAT"
    return Settings(key, region, voice, fmt, FORMATS[fmt]), None


# The variables already warned about, so a bad value is logged once, not on every reply.
_warned: set[str] = set()


def settings() -> Optional[Settings]:
    """The text-to-speech configuration, or None when spoken replies are not set up (or a value
    is not valid; see problem())."""
    cfg, bad = _read()
    if bad and bad not in _warned:
        _warned.add(bad)
        log.warning("spoken replies are off: %s is not valid", bad)
    return cfg


def problem() -> Optional[str]:
    """The name of the variable whose value is not valid, or None (set up, or simply not set)."""
    return _read()[1]


def configured() -> bool:
    return settings() is not None


def endpoint(region: str) -> str:
    return f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"


def voices_url(region: str) -> str:
    return f"https://{region}.tts.speech.microsoft.com/cognitiveservices/voices/list"


def ssml(text: str, voice: str) -> str:
    """The SSML document Azure reads: the text, escaped, in the voice's own language (the voice
    name's first two parts, "en-IN"). The voice is escaped too, though settings() only lets a
    valid name through."""
    locale = "-".join(voice.split("-")[:2])
    body = escape(_NOT_XML.sub("", text), {'"': "&quot;", "'": "&apos;"})
    name = escape(voice, {'"': "&quot;", "'": "&apos;"})
    return (f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="{locale}">'
            f'<voice name="{name}">{body}</voice></speak>')


@lru_cache(maxsize=1)
def _client() -> httpx.Client:
    # One client for the process, so a reply does not pay a fresh TLS handshake. httpx.Client
    # is safe to share between the thread pool's threads. No redirects: Azure never sends one,
    # and the key must not follow it anywhere else.
    return httpx.Client(timeout=TIMEOUT, follow_redirects=False)


def _headers(cfg: Settings) -> dict[str, str]:
    return {"Ocp-Apim-Subscription-Key": cfg.key, "User-Agent": USER_AGENT}


def _request_id(resp: Optional[httpx.Response]) -> Optional[str]:
    if resp is None:
        return None
    return resp.headers.get("X-RequestId") or resp.headers.get("apim-request-id")


def _failed(cause: str, status: Optional[int] = None,
            request_id: Optional[str] = None) -> SpeechError:
    # The key, the headers and the text never reach the log: only what failed, Azure's status
    # and its request id, which is what Azure support asks for.
    log.warning("tts failed: %s status=%s request_id=%s", cause, status, request_id)
    return SpeechError(502, FAILED, upstream=status, cause=cause)


def _attempt_timeout(left: float) -> httpx.Timeout:
    # Each try gets what is left of the budget, split so that connecting and then waiting for
    # the reply never add up to more than that (and never more than TIMEOUT).
    connect = min(TIMEOUT.connect, left / 2)
    return httpx.Timeout(min(TIMEOUT.read, left - connect), connect=connect)


@lru_cache(maxsize=1)
def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=MAX_PARALLEL, thread_name_prefix="tts")


class _OutOfTime(Exception):
    """The budget ran out before Azure's reply was all in."""


@dataclass(frozen=True)
class _Reply:
    status: int
    audio: bytes
    request_id: Optional[str]


def _fetch(url: str, body: bytes, headers: dict[str, str], timeout: httpx.Timeout,
           deadline: float, stop: threading.Event) -> _Reply:
    """One try, on a pool thread. The reply is read piece by piece and given up as soon as the
    caller has stopped waiting or the deadline has passed, so a reply that trickles in cannot
    hold the thread past one read timeout after that."""
    if stop.is_set():                      # waited for a free thread past the budget
        raise _OutOfTime
    with _client().stream("POST", url, content=body, headers=headers, timeout=timeout) as resp:
        if resp.status_code != 200:
            return _Reply(resp.status_code, b"", _request_id(resp))
        pieces = []
        for piece in resp.iter_bytes():
            if stop.is_set() or _clock() >= deadline:
                raise _OutOfTime
            pieces.append(piece)
        return _Reply(200, b"".join(pieces), _request_id(resp))


def _try(url: str, body: bytes, headers: dict[str, str], deadline: float) -> _Reply:
    """One try that returns, or raises, by the deadline whatever Azure does."""
    left = max(deadline - _clock(), 0.0)
    stop = threading.Event()
    future = _pool().submit(_fetch, url, body, headers, _attempt_timeout(left), deadline, stop)
    try:
        return future.result(timeout=left)
    except TimeoutError:
        # The thread sees `stop` at its next piece of the reply (or before it starts, if it is
        # still queued) and lets the reply go; nobody waits for it.
        stop.set()
        future.cancel()
        raise _OutOfTime from None


def synthesise(text: str, *, retries: int = 1) -> tuple[bytes, str]:
    """The audio for `text`, as (bytes, media type). SpeechError with a plain message on every
    failure: 503 not set up, 400 nothing to say, 413 too long (neither of these sends a
    request), 502 Azure failed."""
    cfg = settings()
    if cfg is None:
        raise SpeechError(503, NOT_SET_UP)
    text = (text or "").strip()
    if not text:
        raise SpeechError(400, "There is nothing to say aloud.")
    if len(text) > MAX_TEXT_CHARS:
        raise SpeechError(413, "That reply is too long to say aloud.")
    headers = {**_headers(cfg), "Content-Type": "application/ssml+xml",
               "X-Microsoft-OutputFormat": cfg.fmt}
    body = ssml(text, cfg.voice).encode("utf-8")
    deadline = _clock() + BUDGET_S
    tries_left = retries
    while True:
        request_id = None
        try:
            reply = _try(endpoint(cfg.region), body, headers, deadline)
        except _OutOfTime:
            raise _failed("out of time") from None
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            failure, status = type(e).__name__, None
        except httpx.HTTPError as e:  # a read timeout or a broken reply: trying again rarely helps
            raise _failed(type(e).__name__) from None
        else:
            request_id = reply.request_id
            if reply.status == 200:
                if reply.audio:
                    return reply.audio, cfg.mime
                raise _failed("empty audio", 200, request_id)
            if reply.status not in RETRY_STATUSES:
                raise _failed(f"HTTP {reply.status}", reply.status, request_id)
            failure, status = f"HTTP {reply.status}", reply.status
        if tries_left <= 0 or deadline - _clock() < RETRY_MIN_LEFT_S:
            raise _failed(failure, status, request_id)
        tries_left -= 1
        _sleep(RETRY_PAUSE_S)


def voice_names(cfg: Settings) -> list[str]:
    """The voices the region offers (their ShortName), for the connection check: a free call
    that proves the key and the region without paying for a synthesis."""
    try:
        resp = _client().get(voices_url(cfg.region), headers=_headers(cfg))
    except httpx.HTTPError as e:
        raise _failed(type(e).__name__) from None
    if resp.status_code != 200:
        raise _failed(f"HTTP {resp.status_code}", resp.status_code, _request_id(resp))
    try:
        return [str(v["ShortName"]) for v in resp.json() if isinstance(v, dict) and v.get("ShortName")]
    except (ValueError, TypeError):
        raise _failed("unreadable voice list", 200, _request_id(resp)) from None


@lru_cache(maxsize=16)
def _cached(text: str, region: str, voice: str, fmt: str) -> tuple[bytes, str]:
    # Keyed on the voice settings too, so a change of voice is heard at once. A failure raises,
    # and lru_cache keeps only what returns, so a failure is tried again next time.
    return synthesise(text)


def cached_audio(text: str) -> tuple[bytes, str]:
    """synthesise(text), kept in memory: for the fixed phrases only, which every conversation
    plays and which never change."""
    cfg = settings()
    if cfg is None:
        raise SpeechError(503, NOT_SET_UP)
    return _cached(text, cfg.region, cfg.voice, cfg.fmt)
