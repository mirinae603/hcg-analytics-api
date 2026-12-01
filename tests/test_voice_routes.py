# tests/test_voice_routes.py — the voice conversation's server side through the real app: GET
# /ai/status's "speech" and "live" keys, POST /ai/speak, the fixed phrases, POST
# /ai/voice-live/ticket, the chat stream's `speech` event for "source": "voice" (with the analysis
# model's spoken summary, checked), and the speech and live voice lines of python -m
# app.ai.check_connection. Azure AI Speech is a fake that records what it was asked to say, Voice
# Live a fake connection; the orchestrator is a scripted fake.
from __future__ import annotations

import json

import httpx
import pytest

from app.ai import check_connection, tts, voice_live_session, voice_live_ticket
from app.ai import speech as S
from app.ai import voice_reply as V
from app.ai.voice_live_speech import FLAGGED_LEAD
from app.models import User
from tests.conftest import ADMIN_EMAIL, bearer, signup_and_approve
from tests.test_voice_summary import WHOLE_SAID, WRITTEN

KEY = "speech-test-key-0123456789abcdef"
MP3 = b"ID3" + b"\x00" * 64
KR = "Formulary compliance at HCG KR, Bangalore in August 2026 was 98.42%."
CHART = {"type": "chart", "plotly": {"data": [], "layout": {}}}
TABLE = {"type": "table", "table": {"title": "t", "columns": [], "rows": [{"a": 1}]}, "note": ""}
MARKER = {"type": "visuals_done"}


def answer(text=KR, verified="ok", **kw):
    return {"type": "answer", "text": text, "verified": verified, "options": ["Next?"], "scope": "s", **kw}


class FakeSpeech:
    """Stands in for tts.synthesise: records each text, answers MP3 or raises `fail`."""

    def __init__(self):
        self.said: list[str] = []
        self.fail = None

    def __call__(self, text, *, retries=1):
        self.said.append(text)
        if self.fail:
            raise self.fail
        return MP3, "audio/mpeg"


@pytest.fixture()
def speech_on(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", KEY)
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralindia")
    monkeypatch.delenv("AZURE_SPEECH_VOICE", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_OUTPUT_FORMAT", raising=False)
    fake = FakeSpeech()
    monkeypatch.setattr(tts, "synthesise", fake)
    tts._cached.cache_clear()
    yield fake
    tts._cached.cache_clear()


@pytest.fixture()
def speech_off(monkeypatch):
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_REGION", raising=False)


@pytest.fixture()
def admin_id(client, db_session_factory) -> int:
    db = db_session_factory()
    try:
        return db.query(User).filter(User.email == ADMIN_EMAIL).first().id
    finally:
        db.close()


# ---------- /ai/status ----------
def test_status_always_has_a_speech_flag(client, speech_off, monkeypatch):
    body = client.get("/ai/status").json()
    assert body["speech"] is False and "voice" in body
    monkeypatch.setenv("AZURE_SPEECH_KEY", KEY)
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralindia")
    assert client.get("/ai/status").json()["speech"] is True


@pytest.fixture()
def live_on(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", KEY)
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralindia")
    for name in ("VOICE_LIVE", "AZURE_VOICELIVE_MODEL", "AZURE_VOICELIVE_VOICE", "AZURE_VOICELIVE_API_VERSION",
                 "AZURE_VOICELIVE_ENDPOINT", "AZURE_VOICELIVE_KEY", "VOICE_LIVE_IDLE_S", "VOICE_LIVE_MAX_S",
                 "VOICE_LIVE_MAX_CONVERSATIONS"):
        monkeypatch.delenv(name, raising=False)


def test_status_says_whether_the_live_conversation_is_set_up(client, live_on, monkeypatch):
    assert client.get("/ai/status").json()["live"] is True
    monkeypatch.setenv("VOICE_LIVE", "off")
    assert client.get("/ai/status").json()["live"] is False
    monkeypatch.delenv("VOICE_LIVE")
    monkeypatch.delenv("AZURE_SPEECH_KEY")
    assert client.get("/ai/status").json()["live"] is False


# ---------- POST /ai/voice-live/ticket ----------
def test_a_ticket_is_issued_to_the_signed_in_user(client, live_on, admin_id):
    r = client.post("/ai/voice-live/ticket")
    assert r.status_code == 200 and r.json()["expires_in"] == voice_live_ticket.TICKET_TTL_S == 30
    assert set(r.json()) == {"ticket", "expires_in"}
    assert voice_live_ticket.redeem(r.json()["ticket"]) == admin_id


def test_no_ticket_when_live_voice_is_not_set_up(client, live_on, monkeypatch):
    monkeypatch.setenv("VOICE_LIVE", "off")
    r = client.post("/ai/voice-live/ticket")
    assert r.status_code == 503 and r.json()["detail"] == "Live voice isn't set up on this server."


def test_a_ticket_needs_a_login(anon_client, live_on):
    assert anon_client.post("/ai/voice-live/ticket").status_code == 401


# ---------- POST /ai/speak ----------
def test_speak_needs_a_login(anon_client, speech_on):
    r = anon_client.post("/ai/speak", json={"token": V.sign("Hello there.", 1)})
    assert r.status_code == 401 and speech_on.said == []


def test_a_valid_token_plays_exactly_its_own_text(client, speech_on, admin_id):
    token = V.sign("The details are on screen.", admin_id)
    r = client.post("/ai/speak", json={"token": token})
    assert r.status_code == 200 and r.content == MP3
    assert r.headers["content-type"] == "audio/mpeg" and r.headers["cache-control"] == "no-store"
    assert speech_on.said == ["The details are on screen."]


@pytest.mark.parametrize("make,status", [
    (lambda uid: "v1.not-a-token", 400),
    (lambda uid: V.sign("Hello there.", uid + 1000), 403),
    (lambda uid: V.sign("Hello there.", uid, now=0), 410),
])
def test_bad_tokens_are_refused_in_plain_words(client, speech_on, admin_id, make, status):
    r = client.post("/ai/speak", json={"token": make(admin_id)})
    assert r.status_code == status and r.json()["detail"]
    assert speech_on.said == []


def test_another_sign_ins_token_is_403(client, anon_client, admin_headers, speech_on, admin_id):
    signup_and_approve(client, admin_headers, email="nurse@example.com")
    r = anon_client.post("/signin", json={"email": "nurse@example.com", "password": "password123"})
    member = bearer(r.json()["token"])
    token = V.sign("The details are on screen.", admin_id)
    r = anon_client.post("/ai/speak", json={"token": token}, headers=member)
    assert r.status_code == 403 and r.json()["detail"] == V.NOT_YOURS
    assert speech_on.said == []


def test_not_set_up_is_503_before_the_token_is_read(client, speech_off, monkeypatch):
    def never(*a, **k):
        raise AssertionError("the token must not be read")

    monkeypatch.setattr(V, "verify", never)
    r = client.post("/ai/speak", json={"token": "v1.whatever.x"})
    assert r.status_code == 503 and r.json()["detail"] == tts.NOT_SET_UP


def test_a_tts_failure_is_502_in_plain_words(client, speech_on, admin_id):
    speech_on.fail = tts.SpeechError(502, tts.FAILED, upstream=503)
    r = client.post("/ai/speak", json={"token": V.sign("Hello there.", admin_id)})
    assert r.status_code == 502 and r.json()["detail"] == tts.FAILED


@pytest.mark.parametrize("body", [{"text": "Say anything I like."},
                                  {"token": "TOKEN", "text": "Say anything I like."}, {}])
def test_text_can_never_be_sent(client, speech_on, admin_id, body):
    if body.get("token") == "TOKEN":
        body = {**body, "token": V.sign("Hello there.", admin_id)}
    r = client.post("/ai/speak", json=body)
    assert r.status_code == 422 and speech_on.said == []


def test_an_overlong_token_is_422(client, speech_on):
    r = client.post("/ai/speak", json={"token": "x" * (V.MAX_TOKEN_CHARS + 1)})
    assert r.status_code == 422 and speech_on.said == []


# ---------- GET /ai/speak/phrases/{name} ----------
RETRY = "Sorry, I didn't catch that. Could you say it again?"


@pytest.mark.parametrize("name, text", [("retry", RETRY), ("error", S.ERROR)])
def test_a_phrase_is_audio_kept_in_memory_and_sent_with_no_cache(client, speech_on, name, text):
    # no-cache: after a change of voice or words, the next page load hears the new audio at once
    r = client.get(f"/ai/speak/phrases/{name}")
    assert r.status_code == 200 and r.content == MP3
    assert r.headers["cache-control"] == "private, no-cache"
    assert speech_on.said == [text]
    assert client.get(f"/ai/speak/phrases/{name}").status_code == 200
    assert speech_on.said == [text]                          # the second one came from memory


@pytest.mark.parametrize("name", ["hello", "ack"])
def test_an_unknown_phrase_is_404_with_no_tts_call(client, speech_on, name):
    # "ack" ("Checking that now.") is gone: the browser chimes instead
    assert client.get(f"/ai/speak/phrases/{name}").status_code == 404
    assert speech_on.said == []


def test_phrases_need_a_login(anon_client, speech_on):
    assert anon_client.get("/ai/speak/phrases/retry").status_code == 401
    assert speech_on.said == []


def test_a_phrase_when_not_set_up_is_503(client, speech_off):
    assert client.get("/ai/speak/phrases/retry").status_code == 503


def test_a_phrase_tts_failure_is_502(client, speech_on):
    speech_on.fail = tts.SpeechError(502, tts.FAILED)
    assert client.get("/ai/speak/phrases/error").status_code == 502


# ---------- the chat stream ----------
def script(monkeypatch, *events, raise_at=None, calls=None):
    """The orchestrator, replaced by `events`. `calls` (a list) records the keywords each call
    was given."""
    def _answer(query, history=None, **kw):
        if calls is not None:
            calls.append(kw)
        for i, ev in enumerate(events):
            if raise_at == i:
                raise RuntimeError("engine blew up")
            yield ev
        if raise_at == len(events):
            raise RuntimeError("engine blew up")

    monkeypatch.setattr("app.ai.orchestrator.answer", _answer)


def stream(client, body):
    sid = client.post("/chat/sessions", json={}).json()["id"]
    with client.stream("POST", f"/chat/sessions/{sid}/messages/stream", json={"query": "q", **body}) as r:
        assert r.status_code == 200, r.read()
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert events[-1] == {"type": "end"}
    return sid, events[:-1]


def speeches(events):
    return [e for e in events if e["type"] == "speech"]


def test_a_voice_turn_gets_one_speech_event_after_the_table(client, speech_on, admin_id, monkeypatch):
    script(monkeypatch, answer(), CHART, TABLE, {"type": "followups", "options": ["a"]}, {"type": "done"})
    sid, events = stream(client, {"source": "voice"})
    types = [e["type"] for e in events]
    assert types.count("speech") == 1
    assert types.index("table") < types.index("speech") < types.index("followups") < types.index("persisted")
    (said,) = speeches(events)
    assert said["audio"] is True and said["text"] == S.build_speech(S.TurnResult(text=KR))
    assert V.verify(said["token"], admin_id) == said["text"]
    # Nothing about it is saved: the reply is what a typed question saves.
    detail = client.get(f"/chat/sessions/{sid}").json()
    content = detail["messages"][1]["content"]
    assert "speech" not in json.dumps(detail) and set(content) == {
        "text", "verified", "options", "chart", "charts", "table", "queries", "kind", "scope"}


def test_a_checked_answer_with_no_table_is_spoken_at_the_marker(client, speech_on, monkeypatch):
    # The follow-up chips can take up to orchestrator.FOLLOWUP_WAIT_S after the marker; the
    # answer is spoken before them, and the marker reaches the browser as it was sent.
    script(monkeypatch, answer(verified="canonical"), MARKER, {"type": "followups", "options": ["a"]},
           {"type": "done"})
    _, events = stream(client, {"source": "voice"})
    types = [e["type"] for e in events]
    assert types.index("answer") < types.index("visuals_done") < types.index("speech") < types.index("followups")
    assert types.index("speech") == types.index("visuals_done") + 1
    assert events[types.index("visuals_done")] == MARKER
    (said,) = speeches(events)
    assert said["text"] == S.build_speech(S.TurnResult(text=KR))


def test_with_speech_off_the_event_has_no_audio(client, speech_off, monkeypatch):
    script(monkeypatch, answer(), {"type": "done"})
    _, events = stream(client, {"source": "voice"})
    (said,) = speeches(events)
    assert said == {"type": "speech", "text": S.build_speech(S.TurnResult(text=KR)), "audio": False}


def test_a_typed_turn_gets_no_speech_event(client, speech_on, monkeypatch):
    script(monkeypatch, answer(), TABLE, {"type": "done"})
    for body in ({}, {"source": "chat"}):
        _, events = stream(client, body)
        assert speeches(events) == []


@pytest.mark.parametrize("body", [{"source": "bogus"}, {"source": "voice", "mode": "deep"}])
def test_bad_source_or_a_deep_voice_turn_is_422(client, body):
    sid = client.post("/chat/sessions", json={}).json()["id"]
    r = client.post(f"/chat/sessions/{sid}/messages/stream", json={"query": "q", **body})
    assert r.status_code == 422
    if body.get("mode") == "deep":
        assert "A spoken conversation uses quick answers." in r.text


def test_a_flagged_answer_is_spoken_after_the_warning_without_the_banner(client, speech_on, monkeypatch):
    # The screen keeps the ⚠️ banner; the voice says that the figures could not be double-checked,
    # then the answer's figures, every one of them a figure the answer states.
    from app.ai import orchestrator
    script(monkeypatch, answer(text=orchestrator.FLAGGED_CAVEAT + KR, verified="flagged"), TABLE, {"type": "done"})
    sid, events = stream(client, {"source": "voice"})
    (said,) = speeches(events)
    assert said["text"] == f"{FLAGGED_LEAD} {S.build_speech(S.TurnResult(text=KR))}"
    assert "ninety-eight point four two percent" in said["text"] and "verify" not in said["text"]
    saved = client.get(f"/chat/sessions/{sid}").json()["messages"][1]["content"]
    assert saved["text"].startswith(orchestrator.FLAGGED_CAVEAT)          # the screen keeps it


def test_an_engine_that_raises_speaks_the_apology(client, speech_on, monkeypatch):
    script(monkeypatch, {"type": "step", "text": "x"}, raise_at=1)
    _, events = stream(client, {"source": "voice"})
    assert [s["text"] for s in speeches(events)] == [S.ERROR]
    assert events[-1]["type"] == "persisted"


def test_a_cue_that_fails_still_saves_the_reply(client, speech_on, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(S, "build_speech", broken)
    script(monkeypatch, answer(), TABLE, {"type": "done"})
    sid, events = stream(client, {"source": "voice"})
    assert [s["text"] for s in speeches(events)] == [S.CANT_READ]
    assert events[-1]["type"] == "persisted"
    saved = client.get(f"/chat/sessions/{sid}").json()["messages"][1]["content"]
    assert saved["text"] == KR and saved["verified"] == "ok"


# Through the real route: the words said are build_speech of the reply that was saved.
EQUIVALENCE = {
    "answer, chart, table": ([answer(), CHART, TABLE, {"type": "followups", "options": ["x"]}, {"type": "done"}], None),
    "answer alone": ([answer(verified="canonical"), {"type": "done"}], None),
    "answer and chart": ([answer(verified="corrected"), CHART, {"type": "done"}], None),
    "unchecked": ([answer(verified=None), TABLE, {"type": "done"}], None),
    "clarify": ([{"type": "clarify", "text": "Which month?", "options": ["June", "July"]}, {"type": "done"}], None),
    "error first": ([{"type": "error", "text": "The AI service isn't configured."}], None),
    "empty answer": ([answer(text=""), {"type": "done"}], None),
    "raise before the answer": ([{"type": "step", "text": "x"}], 1),
    "raise after the chart": ([answer(), CHART], 2),
    "chart error after the table": ([answer(), CHART, TABLE, {"type": "error", "text": "x", "ref": "ab"},
                                     {"type": "done"}], None),
    "marker with no visual": ([answer(verified="canonical"), MARKER, {"type": "followups", "options": ["x"]},
                               {"type": "done"}], None),
    "marker after a chart": ([answer(), CHART, MARKER, {"type": "done"}], None),
    "raise after the marker": ([answer(), CHART, MARKER], 3),
}


@pytest.mark.parametrize("name", list(EQUIVALENCE))
def test_what_is_said_matches_the_saved_reply(client, speech_off, monkeypatch, name):
    events_in, raise_at = EQUIVALENCE[name]
    script(monkeypatch, *events_in, raise_at=raise_at)
    sid, events = stream(client, {"source": "voice"})
    (said,) = speeches(events)
    saved = client.get(f"/chat/sessions/{sid}").json()["messages"][1]["content"]
    assert said["text"] == S.build_speech(S.TurnResult.from_reply(saved))


# ---------- the spoken summary the analysis model writes ----------
# A long checked answer (a table), so the code reading would cut it (tests/test_voice_summary.py's
# MAIN), and the summary the analysis model writes with it, in figures.
LONG = ("Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.42%, with ₹300.21 Cr spent on "
        "formulary drugs. Out-of-formulary spend rose 1.2 pp to ₹43.69 L across 3 hospitals.\n\n"
        "| Hospital | Compliance |\n|---|---|\n| KR | 98.42% |\n| HC06 | 97.10% |")
LONG_TURN = [answer(text=LONG, voice_summary=WRITTEN), CHART, TABLE, MARKER, {"type": "followups", "options": ["a"]},
             {"type": "done"}]


def reading(text=LONG):
    return S.build_speech(S.TurnResult(text=text))


def test_a_voice_turn_asks_for_a_summary_and_speaks_it_at_the_marker(client, speech_off, monkeypatch):
    calls = []
    script(monkeypatch, *LONG_TURN, calls=calls)
    sid, events = stream(client, {"source": "voice"})
    assert calls == [{"voice": True}]
    types = [e["type"] for e in events]
    assert types.count("speech") == 1
    assert types.index("table") < types.index("visuals_done") and types.index("visuals_done") + 1 == \
        types.index("speech") < types.index("followups") < types.index("done") < types.index("persisted")
    (said,) = speeches(events)
    assert said == {"type": "speech", "text": WHOLE_SAID, "audio": False}
    # The summary never reaches the browser, and the saved reply is what a typed question saves.
    assert "voice_summary" not in json.dumps(events)
    voice = client.get(f"/chat/sessions/{sid}").json()["messages"][1]["content"]
    typed_sid, _ = stream(client, {"source": "chat"})
    typed = client.get(f"/chat/sessions/{typed_sid}").json()["messages"][1]["content"]
    assert voice == typed and "speech" not in json.dumps(voice) and "voice_summary" not in json.dumps(voice)


def test_the_summary_written_again_is_said_from_the_marker_and_never_shown_or_saved(client, speech_off, monkeypatch):
    first = "Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.4%."      # not said: not in the answer
    script(monkeypatch, answer(text=LONG, voice_summary=first), CHART, TABLE, {**MARKER, "voice_summary": WRITTEN},
           {"type": "done"})
    sid, events = stream(client, {"source": "voice"})
    assert [s["text"] for s in speeches(events)] == [WHOLE_SAID]
    assert "voice_summary" not in json.dumps(events)
    saved = client.get(f"/chat/sessions/{sid}").json()["messages"][1]["content"]
    assert "voice_summary" not in json.dumps(saved) and WRITTEN not in json.dumps(saved, ensure_ascii=False)


def test_typed_chat_never_asks_for_a_summary(client, speech_off, monkeypatch):
    calls = []
    script(monkeypatch, answer(text=LONG), CHART, TABLE, {"type": "done"}, calls=calls)
    for body in ({}, {"source": "chat"}):
        _, events = stream(client, body)
        assert speeches(events) == []
    with client.stream("POST", "/ai/chat", json={"query": "q", "history": []}) as r:
        assert r.status_code == 200
        assert any('"type": "answer"' in line for line in r.iter_lines())
    assert calls == [{}, {}, {}]


@pytest.mark.parametrize("written", [None, "Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.4%."])
def test_without_a_summary_that_passes_the_reading_is_said(client, speech_off, monkeypatch, written):
    script(monkeypatch, answer(text=LONG, voice_summary=written), CHART, TABLE, MARKER, {"type": "done"})
    _, events = stream(client, {"source": "voice"})
    assert [s["text"] for s in speeches(events)] == [reading()]


def test_a_short_voice_answer_without_a_summary_is_read_whole(client, speech_off, monkeypatch):
    script(monkeypatch, answer(), CHART, MARKER, {"type": "done"})
    _, events = stream(client, {"source": "voice"})
    assert [s["text"] for s in speeches(events)] == [reading(KR)]


# ---------- python -m app.ai.check_connection: the speech lines ----------
VOICES = json.dumps([{"ShortName": "en-IN-NeerjaNeural", "Locale": "en-IN"},
                     {"ShortName": "en-IN-PrabhatNeural", "Locale": "en-IN"},
                     {"ShortName": "en-IN-Neerja:DragonHDLatestNeural", "Locale": "en-IN"},
                     {"ShortName": "en-IN-Priya:MAI-Voice-2.1", "Locale": "en-IN"},
                     {"ShortName": "en-US-JennyNeural", "Locale": "en-US"}]).encode()
# The region's list without the MAI voice: it may be missing there and still synthesise.
VOICES_NO_MAI = json.dumps([v for v in json.loads(VOICES) if "MAI" not in v["ShortName"]]).encode()


@pytest.fixture()
def azure(monkeypatch):
    """The real tts module against a fake Azure: `routes` maps (method, path end) to a
    (status, body), and every request is recorded."""
    monkeypatch.setenv("AZURE_SPEECH_KEY", KEY)
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralindia")
    monkeypatch.delenv("AZURE_SPEECH_VOICE", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_OUTPUT_FORMAT", raising=False)
    monkeypatch.setattr(tts, "_warned", set())
    state = {"routes": {("GET", "/voices/list"): (200, VOICES), ("POST", "/cognitiveservices/v1"): (200, MP3)},
             "requests": []}

    def handler(request):
        state["requests"].append(request)
        for (method, end), (status, body) in state["routes"].items():
            if request.method == method and request.url.path.endswith(end):
                return httpx.Response(status, content=body)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(tts, "_client", lambda: client)
    return state


def test_check_speech_not_set_up_is_fine(speech_off, capsys):
    assert check_connection._check_speech() is True
    assert "speech      not set up" in capsys.readouterr().out


def test_check_speech_names_an_invalid_variable(azure, monkeypatch, capsys):
    monkeypatch.setenv("AZURE_SPEECH_REGION", "Central India")
    assert check_connection._check_speech() is False
    out = capsys.readouterr().out
    assert "AZURE_SPEECH_REGION" in out and "Central India" not in out and azure["requests"] == []


def test_check_speech_ok(azure, capsys):
    assert check_connection._check_speech() is True
    out = capsys.readouterr().out
    assert "region centralindia, voice en-IN-Priya:MAI-Voice-2.1" in out
    assert f"set, {len(KEY)} characters" in out
    assert f"speech      en-IN-Priya:MAI-Voice-2.1: OK ({len(MP3)} bytes, audio-24khz-48kbitrate-mono-mp3)" in out
    assert KEY not in out
    assert [r.method for r in azure["requests"]] == ["GET", "POST"]
    assert b'name="en-IN-Priya:MAI-Voice-2.1"' in azure["requests"][1].content


def test_check_speech_a_voice_missing_from_the_list_that_synthesises_is_ok(azure, capsys):
    azure["routes"][("GET", "/voices/list")] = (200, VOICES_NO_MAI)
    assert check_connection._check_speech() is True
    out = capsys.readouterr().out
    assert ("speech      en-IN-Priya:MAI-Voice-2.1: OK (not in the region's voice list; synthesis works; "
            f"{len(MP3)} bytes") in out
    assert "FAILED" not in out and KEY not in out
    assert [r.method for r in azure["requests"]] == ["GET", "POST"]


def test_check_speech_a_voice_missing_from_the_list_that_fails_is_failed(azure, monkeypatch, capsys):
    monkeypatch.setenv("AZURE_SPEECH_VOICE", "en-IN-AaravNeural")
    azure["routes"][("POST", "/cognitiveservices/v1")] = (400, b"")
    assert check_connection._check_speech() is False
    out = capsys.readouterr().out
    assert "speech      en-IN-AaravNeural: FAILED" in out and "the voice name or output format was refused" in out
    assert "not in region centralindia's voice list" in out
    # the hint lists the region's voices for the locale, the named models too
    assert ("en-IN-NeerjaNeural, en-IN-PrabhatNeural, en-IN-Neerja:DragonHDLatestNeural, "
            "en-IN-Priya:MAI-Voice-2.1") in out and "en-US" not in out
    assert KEY not in out


def test_check_speech_wrong_key_gives_the_hint(azure, capsys):
    azure["routes"][("GET", "/voices/list")] = (401, b"")
    assert check_connection._check_speech() is False
    out = capsys.readouterr().out
    assert "the key or the region is wrong" in out and KEY not in out


def test_check_speech_refused_format_gives_the_hint(azure, capsys):
    azure["routes"][("POST", "/cognitiveservices/v1")] = (400, b"")
    assert check_connection._check_speech() is False
    out = capsys.readouterr().out
    assert "FAILED" in out and "the voice name or output format was refused" in out


def test_check_speech_warns_about_a_key_with_spaces(azure, monkeypatch, capsys):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "Key 1: " + KEY)
    check_connection._check_speech()
    out = capsys.readouterr().out
    assert "contains spaces" in out and KEY not in out


def test_check_connection_runs_the_speech_check_after_the_voice_check(monkeypatch):
    # main() ends with both checks, each run once, and fails when either fails.
    import inspect
    src = inspect.getsource(check_connection.main)
    assert "voice_ok = _check_voice()" in src and "speech_ok = _check_speech()" in src
    assert "live_ok = _check_voice_live()" in src
    assert "return 0 if (voice_ok and speech_ok and live_ok and ok) else 1" in src


# ---------- python -m app.ai.check_connection: the live voice line ----------
class CheckUpstream:
    """A Voice Live connection for the check: session.created at once, then `reply` to the
    session.update."""

    def __init__(self, reply):
        self.events = [{"type": "session.created"}]
        self.reply, self.sent, self.closed = reply, [], False

    async def send(self, event):
        self.sent.append(event)
        self.events.append(self.reply)

    async def recv(self):
        return self.events.pop(0)

    async def close(self):
        self.closed = True


def test_check_voice_live_not_set_up_is_fine(monkeypatch, capsys):
    monkeypatch.setenv("VOICE_LIVE", "off")
    assert check_connection._check_voice_live() is True
    assert "live voice  not set up" in capsys.readouterr().out


def test_check_voice_live_names_an_invalid_variable_never_its_value(live_on, monkeypatch, capsys):
    monkeypatch.setenv("AZURE_VOICELIVE_MODEL", "bad model/with spaces")
    assert check_connection._check_voice_live() is False
    out = capsys.readouterr().out
    assert "AZURE_VOICELIVE_MODEL is not valid" in out and "bad model" not in out


@pytest.mark.parametrize("reply, ok, line", [
    ({"type": "session.updated"}, True, "live voice  microsoft-realtime-flash-1 with en-IN-Priya:MAI-Voice-2.1-Flash: OK"),
    ({"type": "error", "error": {"code": "invalid_model", "message": "Model X is not supported."}}, False,
     "live voice  FAILED — Voice Live refused the session: invalid_model"),
])
def test_check_voice_live_opens_a_session_and_has_it_accepted(live_on, monkeypatch, capsys, reply, ok, line):
    upstream = CheckUpstream(reply)

    async def connect(_cfg):
        return upstream

    monkeypatch.setattr(voice_live_session, "connect", connect)
    assert check_connection._check_voice_live() is ok
    out = capsys.readouterr().out
    assert line in out and KEY not in out and "not supported" not in out
    assert upstream.sent[0]["type"] == "session.update" and upstream.closed
