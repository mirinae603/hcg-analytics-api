# tests/test_tts.py — spoken replies through Azure AI Speech (app/ai/tts.py). No network: the
# HTTP client is swapped for an httpx.MockTransport that records every request, so the tests
# pin what is sent to Azure (URL, headers, SSML), what comes back, the budgeted retry, and that
# neither the key nor the text ever reaches the log.
from __future__ import annotations

import logging
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from app.ai import tts as T

KEY = "speech-test-key-0123456789abcdef"
MP3 = b"ID3" + b"\x00" * 200


class FakeAzure:
    """Answers each request with the next (status, body) in `script`, or raises it when it is
    an exception; records every request."""

    def __init__(self, *script):
        self.script = list(script) or [(200, MP3)]
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        status, body = step
        return httpx.Response(status, content=body, headers={"X-RequestId": "req-123"})


@pytest.fixture()
def speech_env(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", KEY)
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralindia")
    monkeypatch.delenv("AZURE_SPEECH_VOICE", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_OUTPUT_FORMAT", raising=False)
    monkeypatch.setattr(T, "_warned", set())
    monkeypatch.setattr(T, "_sleep", lambda s: None)
    T._cached.cache_clear()
    yield
    T._cached.cache_clear()


def use(monkeypatch, fake: FakeAzure) -> FakeAzure:
    client = httpx.Client(transport=httpx.MockTransport(fake.handler))
    monkeypatch.setattr(T, "_client", lambda: client)
    return fake


# ---------- configuration ----------
def test_defaults_are_the_mai_indian_english_voice_and_mp3(speech_env):
    cfg = T.settings()
    assert cfg == T.Settings(KEY, "centralindia", "en-IN-Priya:MAI-Voice-2.1",
                             "audio-24khz-48kbitrate-mono-mp3", "audio/mpeg")
    assert T.DEFAULT_VOICE == "en-IN-Priya:MAI-Voice-2.1"
    assert T.configured() and T.problem() is None


@pytest.mark.parametrize("voice", [
    "en-IN-NeerjaNeural", "en-IN-Priya:MAI-Voice-2.1", "en-IN-Priya:MAI-Voice-2.1-Flash",
    "en-IN-Neerja:DragonHDLatestNeural", "en-US-AvaMultilingualNeural",
    "en-IN-" + "P" * (T.MAX_VOICE_CHARS - len("en-IN-Neural")) + "Neural",     # exactly the longest
])
def test_a_valid_voice_name_is_used(speech_env, monkeypatch, voice):
    monkeypatch.setenv("AZURE_SPEECH_VOICE", voice)
    assert T.settings().voice == voice and T.problem() is None


@pytest.mark.parametrize("voice", [
    "en-IN-Neerja", "en-IN-Priya:", "en-IN-:MAI", "en-IN-Priya:MAI--Voice", "en-IN-Priya:MAI-Voice-2.1.",
    "en-IN-Priya: MAI", 'en-IN-Priya"><x', "en-IN-Priya:/../x", "en-IN-Priya:&amp;", "EN-IN-NeerjaNeural",
    "en-IN-NeerjaNeural\nx", "en-IN-neerjaNeural", "en-IN-Priya:MAI=Voice",
    "en-IN-" + "P" * (T.MAX_VOICE_CHARS - len("en-IN-Neural") + 1) + "Neural",  # one too long
])
def test_an_invalid_voice_name_turns_speech_off(speech_env, monkeypatch, voice):
    monkeypatch.setenv("AZURE_SPEECH_VOICE", voice)
    assert T.settings() is None and T.problem() == "AZURE_SPEECH_VOICE"


@pytest.mark.parametrize("missing", ["AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION"])
def test_a_missing_key_or_region_is_not_set_up_and_not_a_problem(speech_env, monkeypatch, missing):
    monkeypatch.setenv(missing, "   ")
    assert T.settings() is None and not T.configured()
    assert T.problem() is None          # not set up is not a mistake


@pytest.mark.parametrize("var,value", [
    ("AZURE_SPEECH_REGION", "Central India"), ("AZURE_SPEECH_REGION", "ci"),
    ("AZURE_SPEECH_REGION", "centralindia.evil.example"),
    ("AZURE_SPEECH_VOICE", "Neerja"), ("AZURE_SPEECH_VOICE", "en-IN-Neerja"),
    ("AZURE_SPEECH_VOICE", "en-IN-Neerja<Neural"),
    ("AZURE_SPEECH_OUTPUT_FORMAT", "ogg-24khz-16bit-mono-opus"),
    ("AZURE_SPEECH_OUTPUT_FORMAT", "webm-24khz-16bit-mono-opus"),
    ("AZURE_SPEECH_OUTPUT_FORMAT", "riff-24khz-16bit-mono-pcm"),
])
def test_an_invalid_value_turns_speech_off_and_is_named_not_shown(speech_env, monkeypatch, caplog, var, value):
    monkeypatch.setenv(var, value)
    with caplog.at_level(logging.WARNING, logger="app.ai.tts"):
        assert T.settings() is None and not T.configured()
        T.settings()
    assert T.problem() == var
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 1 and var in warnings[0]          # logged once, by name
    assert value not in caplog.text and KEY not in caplog.text


def test_the_16khz_mp3_format_is_allowed(speech_env, monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_OUTPUT_FORMAT", "audio-16khz-32kbitrate-mono-mp3")
    cfg = T.settings()
    assert cfg.fmt == "audio-16khz-32kbitrate-mono-mp3" and cfg.mime == "audio/mpeg"


def test_only_mp3_formats_are_offered():
    assert set(T.FORMATS.values()) == {"audio/mpeg"}


# ---------- SSML ----------
def test_ssml_escapes_and_round_trips_the_text():
    text = 'Tom & Jerry\'s "<best>" > rest'
    doc = T.ssml(text, "en-IN-NeerjaNeural")
    root = ET.fromstring(doc)
    voice = root[0]
    assert root.get("{http://www.w3.org/XML/1998/namespace}lang") == "en-IN"
    assert voice.get("name") == "en-IN-NeerjaNeural" and voice.text == text
    for raw in ("<best>", "& J", '"<'):
        assert raw not in doc


def test_ssml_drops_characters_xml_forbids():
    doc = T.ssml("one\x00two\x07three\x1b￾four\ttab", "en-IN-PrabhatNeural")
    assert ET.fromstring(doc)[0].text == "onetwothreefour\ttab"


def test_ssml_language_follows_the_voice():
    assert 'xml:lang="hi-IN"' in T.ssml("x", "hi-IN-SwaraNeural")


def test_ssml_names_a_mai_voice_whole_and_escaped():
    root = ET.fromstring(T.ssml("Hello.", "en-IN-Priya:MAI-Voice-2.1"))
    assert root.get("{http://www.w3.org/XML/1998/namespace}lang") == "en-IN"
    assert root[0].get("name") == "en-IN-Priya:MAI-Voice-2.1"
    # settings() only lets a valid name through; the attribute is escaped all the same
    doc = T.ssml("x", 'en-IN-A"><b')
    assert ET.fromstring(doc)[0].get("name") == 'en-IN-A"><b' and '"><b' not in doc


def test_the_user_facing_failures_do_not_point_at_the_screen():
    assert T.FAILED == "Couldn't say the reply aloud." and "screen" not in T.FAILED


# ---------- the request ----------
def test_a_reply_is_sent_as_ssml_with_the_key_and_comes_back_as_audio(speech_env, monkeypatch):
    fake = use(monkeypatch, FakeAzure((200, MP3)))
    assert T.synthesise("The details are on screen.") == (MP3, "audio/mpeg")
    (req,) = fake.requests
    assert req.method == "POST"
    assert str(req.url) == "https://centralindia.tts.speech.microsoft.com/cognitiveservices/v1"
    assert req.headers["Ocp-Apim-Subscription-Key"] == KEY
    assert req.headers["Content-Type"] == "application/ssml+xml"
    assert req.headers["X-Microsoft-OutputFormat"] == "audio-24khz-48kbitrate-mono-mp3"
    assert req.headers["User-Agent"] == "hcg-analytics-api"
    assert ET.fromstring(req.content)[0].text == "The details are on screen."


def test_not_set_up_is_503_with_no_request(speech_env, monkeypatch):
    fake = use(monkeypatch, FakeAzure())
    monkeypatch.delenv("AZURE_SPEECH_KEY")
    with pytest.raises(T.SpeechError) as e:
        T.synthesise("Hello there.")
    assert e.value.status == 503 and e.value.message == T.NOT_SET_UP
    assert fake.requests == []


@pytest.mark.parametrize("text,status", [("", 400), ("   ", 400), ("a" * (T.MAX_TEXT_CHARS + 1), 413)])
def test_empty_or_too_long_text_sends_nothing(speech_env, monkeypatch, text, status):
    fake = use(monkeypatch, FakeAzure())
    with pytest.raises(T.SpeechError) as e:
        T.synthesise(text)
    assert e.value.status == status and fake.requests == []


def test_text_at_the_cap_is_sent(speech_env, monkeypatch):
    fake = use(monkeypatch, FakeAzure())
    T.synthesise("a" * T.MAX_TEXT_CHARS)
    assert len(fake.requests) == 1


# ---------- retries ----------
@pytest.mark.parametrize("first", [(503, b"busy"), (429, b"slow down"), (500, b""),
                                   httpx.ConnectError("no route"), httpx.ConnectTimeout("slow")])
def test_one_retry_on_a_passing_failure(speech_env, monkeypatch, first):
    fake = use(monkeypatch, FakeAzure(first, (200, MP3)))
    assert T.synthesise("Hello there.") == (MP3, "audio/mpeg")
    assert len(fake.requests) == 2


def test_a_second_failure_is_502_in_plain_words(speech_env, monkeypatch):
    fake = use(monkeypatch, FakeAzure((503, b""), (503, b"")))
    with pytest.raises(T.SpeechError) as e:
        T.synthesise("Hello there.")
    assert (e.value.status, e.value.message, e.value.upstream) == (502, T.FAILED, 503)
    assert len(fake.requests) == 2


@pytest.mark.parametrize("first,upstream", [((400, b"bad ssml"), 400), ((401, b"no"), 401),
                                            ((403, b"no"), 403), (httpx.ReadTimeout("slow"), None)])
def test_no_retry_on_a_refusal_or_a_read_timeout(speech_env, monkeypatch, first, upstream):
    fake = use(monkeypatch, FakeAzure(first, (200, MP3)))
    with pytest.raises(T.SpeechError) as e:
        T.synthesise("Hello there.")
    assert e.value.status == 502 and e.value.upstream == upstream
    assert len(fake.requests) == 1


def test_no_retry_when_too_little_of_the_budget_is_left(speech_env, monkeypatch):
    # A slow 503: the first try took 5.5 s of the 8 s budget, so 2.5 s are left, under the 3 s
    # a retry needs.
    now = [100.0]
    monkeypatch.setattr(T, "_clock", lambda: now[0])

    def slow_busy(request):
        now[0] += 5.5
        return httpx.Response(503)

    calls = []
    client = httpx.Client(transport=httpx.MockTransport(lambda r: calls.append(r) or slow_busy(r)))
    monkeypatch.setattr(T, "_client", lambda: client)
    with pytest.raises(T.SpeechError) as e:
        T.synthesise("Hello there.")
    assert e.value.status == 502 and len(calls) == 1


def test_the_retry_gets_only_what_is_left_of_the_budget(speech_env, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(T, "_clock", lambda: now[0])
    timeouts = []

    def handler(request):
        timeouts.append(request.extensions["timeout"]["read"])
        if len(timeouts) == 1:
            now[0] += 4.0
            return httpx.Response(503)
        return httpx.Response(200, content=MP3)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(T, "_client", lambda: client)
    T.synthesise("Hello there.")
    assert timeouts == [5.0, 2.0]       # 8 s: 3 to connect + 5 to read; 4 s left: 2 + 2


@pytest.mark.parametrize("left", [8.0, 6.0, 4.0, 3.0, 1.0, 0.2])
def test_connecting_and_reading_never_add_up_to_more_than_is_left(left):
    t = T._attempt_timeout(left)
    assert t.connect + t.read <= left + 1e-9
    assert t.connect <= T.TIMEOUT.connect and t.read <= T.TIMEOUT.read


class Trickle(httpx.SyncByteStream):
    """An Azure reply that comes in one small piece every `gap` seconds (real time)."""

    def __init__(self, pieces: int, gap: float):
        self.pieces, self.gap = pieces, gap
        self.served = 0
        self.closed = threading.Event()

    def __iter__(self):
        for _ in range(self.pieces):
            time.sleep(self.gap)
            self.served += 1
            yield b"\xff"

    def close(self):
        self.closed.set()


def test_a_reply_that_trickles_in_is_given_up_at_the_budget(speech_env, monkeypatch, caplog):
    # httpx's read timeout is the wait for each piece, so a reply that keeps coming slowly never
    # trips it. The budget is a real deadline: the caller hears back when it is spent, and the
    # thread reading the reply lets it go at its next piece. Real time, with a small budget.
    monkeypatch.setattr(T, "BUDGET_S", 0.5)
    stream = Trickle(pieces=20, gap=0.2)
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=stream)))
    monkeypatch.setattr(T, "_client", lambda: client)
    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="app.ai.tts"):
        with pytest.raises(T.SpeechError) as e:
            T.synthesise("Hello there.")
    elapsed = time.monotonic() - started
    assert (e.value.status, e.value.message, e.value.cause) == (502, T.FAILED, "out of time")
    assert elapsed < 0.5 + 0.15                        # not the 4 s the whole reply would take
    assert stream.closed.wait(2.0)                     # the reading thread let the reply go
    served = stream.served
    time.sleep(0.5)
    assert stream.served == served < stream.pieces     # and read no more of it
    assert "tts failed: out of time" in caplog.text


def test_a_reply_waiting_for_a_free_thread_past_the_budget_is_never_sent(speech_env, monkeypatch):
    # Every pool thread is busy: the reply waits inside its own budget, and once that is spent
    # it is not sent to Azure at all when a thread comes free.
    monkeypatch.setattr(T, "BUDGET_S", 0.3)
    pool = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(T, "_pool", lambda: pool)
    fake = use(monkeypatch, FakeAzure())
    release = threading.Event()
    pool.submit(release.wait)
    try:
        with pytest.raises(T.SpeechError) as e:
            T.synthesise("Hello there.")
        assert e.value.cause == "out of time"
    finally:
        release.set()
        pool.shutdown(wait=True)
    assert fake.requests == []


def test_a_reply_that_arrives_in_pieces_within_the_budget_is_whole(speech_env, monkeypatch):
    stream = Trickle(pieces=5, gap=0.0)
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=stream)))
    monkeypatch.setattr(T, "_client", lambda: client)
    assert T.synthesise("Hello there.") == (b"\xff" * 5, "audio/mpeg")


def test_retries_zero_means_one_try(speech_env, monkeypatch):
    fake = use(monkeypatch, FakeAzure((503, b""), (200, MP3)))
    with pytest.raises(T.SpeechError):
        T.synthesise("Hello there.", retries=0)
    assert len(fake.requests) == 1


def test_an_empty_200_is_a_failure(speech_env, monkeypatch):
    fake = use(monkeypatch, FakeAzure((200, b"")))
    with pytest.raises(T.SpeechError) as e:
        T.synthesise("Hello there.")
    assert e.value.status == 502 and len(fake.requests) == 1


def test_the_log_never_holds_the_key_or_the_text(speech_env, monkeypatch, caplog):
    use(monkeypatch, FakeAzure((401, b"Access denied due to invalid subscription key")))
    secret_text = "Compliance at KR was ninety-eight percent."
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(T.SpeechError):
            T.synthesise(secret_text)
    assert "tts failed: HTTP 401 status=401 request_id=req-123" in caplog.text
    assert KEY not in caplog.text and secret_text not in caplog.text


# ---------- the voice list (connection check) ----------
def test_voice_names_reads_the_short_names(speech_env, monkeypatch):
    body = b'[{"ShortName": "en-IN-NeerjaNeural", "Locale": "en-IN"}, {"Locale": "x"}]'
    fake = use(monkeypatch, FakeAzure((200, body)))
    assert T.voice_names(T.settings()) == ["en-IN-NeerjaNeural"]
    (req,) = fake.requests
    assert req.method == "GET" and str(req.url).endswith("/cognitiveservices/voices/list")
    assert req.headers["Ocp-Apim-Subscription-Key"] == KEY


def test_voice_names_failure_carries_azures_status(speech_env, monkeypatch):
    use(monkeypatch, FakeAzure((401, b"")))
    with pytest.raises(T.SpeechError) as e:
        T.voice_names(T.settings())
    assert e.value.upstream == 401


# ---------- the phrase cache ----------
RETRY = "Sorry, I didn't catch that. Could you say it again?"


def test_cached_audio_asks_azure_once(speech_env, monkeypatch):
    fake = use(monkeypatch, FakeAzure())
    assert T.cached_audio(RETRY) == (MP3, "audio/mpeg")
    assert T.cached_audio(RETRY) == (MP3, "audio/mpeg")
    assert len(fake.requests) == 1


def test_a_new_voice_is_a_new_request(speech_env, monkeypatch):
    fake = use(monkeypatch, FakeAzure())
    T.cached_audio(RETRY)
    monkeypatch.setenv("AZURE_SPEECH_VOICE", "en-IN-PrabhatNeural")
    T.cached_audio(RETRY)
    assert len(fake.requests) == 2
    assert b"en-IN-PrabhatNeural" in fake.requests[1].content


def test_a_failure_is_not_cached(speech_env, monkeypatch):
    fake = use(monkeypatch, FakeAzure((400, b""), (200, MP3)))
    with pytest.raises(T.SpeechError):
        T.cached_audio(RETRY)
    assert T.cached_audio(RETRY) == (MP3, "audio/mpeg")
    assert len(fake.requests) == 2


def test_cached_audio_not_set_up_is_503(speech_env, monkeypatch):
    monkeypatch.delenv("AZURE_SPEECH_REGION")
    with pytest.raises(T.SpeechError) as e:
        T.cached_audio(RETRY)
    assert e.value.status == 503
