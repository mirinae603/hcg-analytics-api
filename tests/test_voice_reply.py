# tests/test_voice_reply.py — the spoken part of a voice turn (app/ai/voice_reply.py): the signed
# token POST /ai/speak plays, the fixed phrases, and SpeechCue, which picks the moment and the
# words of the turn's one `speech` event. Pure: no Azure, no database. The equivalence tests
# fold the same events through chat_service.TurnReply, so what is said always matches the reply
# that is saved. Every answer, checked or not, is spoken with its figures and nothing after them.
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import re
import threading
import time
from types import SimpleNamespace

import jwt
import pytest

from app.ai import orchestrator
from app.ai import speech as S
from app.ai import tts
from app.ai import voice_reply as V
from app.ai import voice_summary
from app.core.config import settings
from app.services.chat_service import TurnReply
from tests.test_voice_summary import as_json

NOW = 1_800_000_000.0
KR = "Formulary compliance at HCG KR, Bangalore in August 2026 was 98.42%."
KR_SAID = ("Formulary compliance at H C G K R, Bangalore in August twenty twenty-six was "
           "ninety-eight point four two percent.")
CHART = {"type": "chart", "plotly": {"data": [], "layout": {}}}
TABLE = {"type": "table", "table": {"title": "t", "columns": [], "rows": [{"a": 1}]}, "note": ""}
# What the quick orchestrator sends once its charts and table are out, before the follow-ups.
MARKER = {"type": "visuals_done"}
FOLLOWUPS = {"type": "followups", "options": ["a"]}


@pytest.fixture()
def speech_on(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "k" * 32)
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralindia")
    monkeypatch.delenv("AZURE_SPEECH_VOICE", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_OUTPUT_FORMAT", raising=False)


@pytest.fixture()
def speech_off(monkeypatch):
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)


def answer(text=KR, verified="ok", **kw):
    return {"type": "answer", "text": text, "verified": verified, "options": ["Next?"], "scope": "s", **kw}


# ---------- tokens ----------
def test_a_signed_token_gives_back_its_text():
    token = V.sign("The details are on screen.", 7, now=NOW)
    assert token.startswith("v1.") and token.count(".") == 2 and "=" not in token
    assert V.verify(token, 7, now=NOW + 10) == "The details are on screen."


def expect(status, fn, *args, **kw):
    with pytest.raises(V.SpeechTokenError) as e:
        fn(*args, **kw)
    assert e.value.status == status
    assert e.value.status != 401
    return e.value


def test_another_users_token_is_403():
    e = expect(403, V.verify, V.sign("Hello there.", 7, now=NOW), 8, now=NOW)
    assert e.message == V.NOT_YOURS


def _swap_payload(token: str, **changes) -> str:
    version, payload, sig = token.split(".")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    claims.update(changes)
    new = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"{version}.{new}.{sig}"


def test_a_changed_payload_or_signature_is_403():
    token = V.sign("Hello there.", 7, now=NOW)
    expect(403, V.verify, _swap_payload(token, t="Something the server never wrote."), 7, now=NOW)
    expect(403, V.verify, _swap_payload(token, u=8), 8, now=NOW)
    version, payload, sig = token.split(".")
    flipped = ("A" if sig[0] != "A" else "B") + sig[1:]
    expect(403, V.verify, f"{version}.{payload}.{flipped}", 7, now=NOW)


def test_a_token_signed_with_the_bare_jwt_secret_is_403():
    # The signing key is derived with its own label, so the JWT secret alone does not make one.
    payload = base64.urlsafe_b64encode(json.dumps({"u": 7, "e": int(NOW) + 300, "t": "Hi there."},
                                                  separators=(",", ":")).encode()).rstrip(b"=").decode()
    sig = hmac.new(settings.JWT_SECRET_KEY.encode(), f"v1.{payload}".encode(), hashlib.sha256).digest()
    forged = f"v1.{payload}.{base64.urlsafe_b64encode(sig).rstrip(b'=').decode()}"
    expect(403, V.verify, forged, 7, now=NOW)


def test_an_expired_token_is_410():
    token = V.sign("Hello there.", 7, now=NOW)
    e = expect(410, V.verify, token, 7, now=NOW + V.SPEECH_TOKEN_TTL_S)
    assert e.message == V.EXPIRED
    assert V.verify(token, 7, now=NOW + V.SPEECH_TOKEN_TTL_S - 1) == "Hello there."


@pytest.mark.parametrize("token", [
    "", "v1", "v1.abc", "v1.a.b.c", "v2.YWJj.YWJj", "v1.@@@.YWJj", "v1.YWJj.@@@", "v1.a.YWJj",
    "x" * (V.MAX_TOKEN_CHARS + 1),
])
def test_malformed_tokens_are_400(token):
    e = expect(400, V.verify, token, 7, now=NOW)
    assert e.message == V.UNREADABLE


def _signed(claims_json: bytes) -> str:
    payload = base64.urlsafe_b64encode(claims_json).rstrip(b"=").decode()
    return f"v1.{payload}.{base64.urlsafe_b64encode(V._signature('v1.' + payload)).rstrip(b'=').decode()}"


@pytest.mark.parametrize("claims", [
    b"not json", b"[1, 2]", json.dumps({"u": 7, "e": "soon", "t": "Hi."}).encode(),
    json.dumps({"u": 7, "e": int(NOW) + 60}).encode(),
    json.dumps({"u": 7, "e": int(NOW) + 60, "t": "   "}).encode(),
    json.dumps({"u": 7, "e": int(NOW) + 60, "t": "a" * (tts.MAX_TEXT_CHARS + 1)}).encode(),
])
def test_a_signed_but_unreadable_payload_is_400(claims):
    expect(400, V.verify, _signed(claims), 7, now=NOW)


def test_a_jwt_is_not_a_speech_token():
    sign_in = jwt.encode({"sub": "7"}, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)
    expect(400, V.verify, sign_in, 7, now=NOW)


def test_a_thousand_three_byte_characters_sign_and_verify():
    text = "अ" * tts.MAX_TEXT_CHARS          # Devanagari: three UTF-8 bytes each
    token = V.sign(text, 7, now=NOW)
    assert token is not None and len(token) <= V.MAX_TOKEN_CHARS
    assert V.verify(token, 7, now=NOW) == text


def test_a_token_over_the_cap_is_not_made(monkeypatch):
    monkeypatch.setattr(V, "MAX_TOKEN_CHARS", 64)
    assert V.sign("A spoken reply that is long enough to pass the cap.", 7, now=NOW) is None


# ---------- the fixed phrases ----------
def test_phrases_hold_no_figures_and_pass_the_figure_check():
    # Only the apologies: nothing is said while an answer is worked out (the browser chimes).
    # The texts match the browser's captions (PHRASE_TEXT in src/utils/voice/conversation.ts).
    assert V.PHRASES == {"retry": "Sorry, I didn't catch that. Could you say it again?",
                         "error": "Sorry, I couldn't answer that one. Could you try asking again?"}
    for phrase in V.PHRASES.values():
        assert not re.search(r"\d", phrase)
        assert S.speakable(phrase, phrase)
    assert V.PHRASES["error"] == S.ERROR


def test_the_banner_for_unverified_figures_is_taken_off_and_nothing_else():
    assert V.without_caveat(orchestrator.FLAGGED_CAVEAT + KR) == KR
    assert V.without_caveat("  \n" + orchestrator.FLAGGED_CAVEAT + "\n" + KR) == KR
    # the model's own warning may qualify the answer: it stays, and is spoken
    own = "⚠️ Data for October is partial.\n\n" + KR
    assert V.without_caveat(own) == own
    assert V.without_caveat(KR) == KR and V.without_caveat("") == ""


# ---------- SpeechCue: when it speaks ----------
def run(cue: V.SpeechCue, events):
    """(index of the event the speech came after or None for finish(), the speech event)."""
    out = []
    for i, ev in enumerate(events):
        said = cue.add(ev)
        if said:
            out.append((i, said))
    last = cue.finish()
    if last:
        out.append((None, last))
    return out


def test_a_checked_answer_is_said_after_the_table_not_the_chart(speech_off):
    events = [{"type": "step", "text": "x"}, answer(), CHART, TABLE, {"type": "followups", "options": []},
              {"type": "done"}]
    ((at, said),) = run(V.SpeechCue(7), events)
    assert at == 3 and said == {"type": "speech", "text": KR_SAID, "audio": False}


@pytest.mark.parametrize("closer", [{"type": "followups", "options": ["a"]}, {"type": "done"}])
def test_with_no_visual_it_is_said_at_the_next_closing_event(speech_off, closer):
    # An engine that sends no marker still speaks: at the first event after the visuals.
    ((at, said),) = run(V.SpeechCue(7), [answer(), {"type": "answer_delta", "text": "x"}, closer])
    assert at == 2 and said["text"] == KR_SAID


def test_a_checked_answer_with_no_visual_is_said_at_the_marker(speech_off):
    # The quick orchestrator's order for a checked answer with no rows: the answer, no visuals,
    # the marker, then the follow-up wait (up to FOLLOWUP_WAIT_S), followups and done. The
    # answer is spoken at the marker, not after the wait, and with nothing on screen to point at.
    events = [{"type": "step", "text": "x"}, answer(verified="canonical"), MARKER, FOLLOWUPS,
              {"type": "done"}]
    cue = V.SpeechCue(7)
    assert cue.add(events[0]) is None and cue.add(events[1]) is None   # not at the answer
    assert cue.held
    assert cue.add(events[2]) == {"type": "speech", "text": KR_SAID, "audio": False}
    assert cue.add(events[3]) is None and cue.add(events[4]) is None and cue.finish() is None


def test_a_chart_then_the_marker_is_said_at_the_marker(speech_off):
    ((at, said),) = run(V.SpeechCue(7), [answer(), CHART, MARKER, FOLLOWUPS, {"type": "done"}])
    assert at == 2 and said["text"] == KR_SAID


def test_an_empty_chart_then_the_marker_has_nothing_on_screen(speech_off):
    empty = {"type": "chart", "plotly": None}
    ((at, said),) = run(V.SpeechCue(7), [answer(), empty, MARKER, {"type": "done"}])
    assert at == 2 and said["text"] == KR_SAID


def test_with_a_table_it_is_said_at_the_table_and_the_marker_adds_nothing(speech_off):
    ((at, said),) = run(V.SpeechCue(7), [answer(), CHART, TABLE, MARKER, FOLLOWUPS, {"type": "done"}])
    assert at == 2 and said["text"] == KR_SAID


def test_the_marker_after_an_unchecked_answer_says_it_and_after_a_clarify_adds_nothing(speech_off):
    ((at, said),) = run(V.SpeechCue(7), [answer(verified="flagged"), MARKER, {"type": "done"}])
    assert at == 1 and said["text"] == KR_SAID
    ((at, _),) = run(V.SpeechCue(7), [{"type": "clarify", "text": "Which month?"}, MARKER])
    assert at == 0


def test_a_chart_without_a_table_is_said_at_the_next_closing_event(speech_off):
    ((at, said),) = run(V.SpeechCue(7), [answer(), CHART, {"type": "done"}])
    assert at == 2 and said["text"] == KR_SAID


@pytest.mark.parametrize("verified", ["flagged", None, "maybe"])
def test_an_unchecked_answer_is_held_and_said_with_its_figures(speech_off, verified):
    # No warning sentence: the voice says what the answer says, as for a checked one.
    ((at, said),) = run(V.SpeechCue(7), [answer(verified=verified), TABLE, {"type": "done"}])
    assert at == 1 and said["text"] == KR_SAID


def test_a_flagged_answer_is_said_without_its_banner(speech_off):
    flagged = answer(text=orchestrator.FLAGGED_CAVEAT + KR, verified="flagged")
    ((at, said),) = run(V.SpeechCue(7), [flagged, TABLE, {"type": "done"}])
    assert at == 1 and said["text"] == KR_SAID and "verify" not in said["text"]


def test_a_clarify_speaks_its_choices(speech_off):
    ev = {"type": "clarify", "text": "Which hospital do you mean?",
          "options": ["HCG KR, Bangalore", "HCG DR, Bangalore"]}
    ((at, said),) = run(V.SpeechCue(7), [ev, {"type": "done"}])
    assert at == 0
    assert said["text"] == "Which hospital do you mean? The choices are H C G K R, Bangalore or H C G D R, Bangalore."


def test_an_error_before_the_answer_says_the_apology(speech_off):
    ((at, said),) = run(V.SpeechCue(7), [{"type": "error", "text": "isn't configured"}, {"type": "done"}])
    assert at == 0 and said["text"] == S.ERROR


def test_an_empty_answer_and_the_closing_error_say_the_apology_once(speech_off):
    events = [answer(text="  "), TABLE, {"type": "done"}, {"type": "error", "text": "Sorry (ref ab12)"}]
    ((at, said),) = run(V.SpeechCue(7), events)
    assert at == 3 and said["text"] == S.ERROR


def test_a_partial_error_after_it_spoke_adds_nothing(speech_off):
    events = [answer(), TABLE, {"type": "error", "text": "A chart failed.", "partial": True}, {"type": "done"}]
    ((at, said),) = run(V.SpeechCue(7), events)
    assert at == 1


def test_a_partial_error_before_the_table_speaks_what_was_seen(speech_off):
    events = [answer(), CHART, {"type": "error", "text": "Part failed.", "partial": True}]
    ((at, said),) = run(V.SpeechCue(7), events)
    assert at == 2 and said["text"] == KR_SAID


def test_finish_says_the_apology_only_when_nothing_was_said(speech_off):
    assert run(V.SpeechCue(7), [{"type": "step", "text": "x"}]) == [
        (None, {"type": "speech", "text": S.ERROR, "audio": False})]
    cue = V.SpeechCue(7)
    run(cue, [answer(), TABLE])
    assert cue.finish() is None


def test_finish_says_a_held_answer(speech_off):
    ((at, said),) = run(V.SpeechCue(7), [answer()])
    assert at is None and said["text"] == KR_SAID


# ---------- SpeechCue: what it may say ----------
def test_the_streamed_draft_is_never_spoken(speech_off):
    events = [{"type": "answer_delta", "text": "Compliance was 12.34%."}, answer(), {"type": "done"}]
    ((_, said),) = run(V.SpeechCue(7), events)
    assert "twelve" not in said["text"] and said["text"] == KR_SAID


def test_a_spoken_reply_over_the_tts_cap_falls_back(speech_off, monkeypatch):
    monkeypatch.setattr(tts, "MAX_TEXT_CHARS", 50)
    ((_, said),) = run(V.SpeechCue(7), [answer(), {"type": "done"}])
    assert said["text"] == S.CANT_READ
    clarify = {"type": "clarify", "text": "Which of these many hospitals do you mean?", "options": ["A b", "C d"]}
    ((_, said),) = run(V.SpeechCue(7), [clarify])
    assert said["text"] == S.CLARIFY_FALLBACK


def test_with_speech_on_the_event_carries_a_token_for_its_own_text(speech_on):
    ((_, said),) = run(V.SpeechCue(7), [answer(), TABLE])
    assert said["audio"] is True and set(said) == {"type", "text", "audio", "token"}
    assert V.verify(said["token"], 7) == said["text"]


def test_a_token_too_large_sends_the_words_without_audio(speech_on, monkeypatch):
    monkeypatch.setattr(V, "MAX_TOKEN_CHARS", 64)
    ((_, said),) = run(V.SpeechCue(7), [answer(), TABLE])
    assert said == {"type": "speech", "text": KR_SAID, "audio": False}


def test_a_failing_build_speech_never_raises_and_falls_back(speech_on, monkeypatch, caplog):
    def broken(_):
        raise RuntimeError("boom")

    monkeypatch.setattr(S, "build_speech", broken)
    with caplog.at_level(logging.ERROR, logger="app.ai.voice_reply"):
        ((at, said),) = run(V.SpeechCue(7), [answer(), TABLE, {"type": "done"}])
    assert at == 1 and said["text"] == S.CANT_READ and V.verify(said["token"], 7) == S.CANT_READ
    assert "voice.cue_failed ref=" in caplog.text and KR not in caplog.text
    ((at, said),) = run(V.SpeechCue(7), [{"type": "clarify", "text": "Which?", "options": []}])
    assert said["text"] == S.ERROR


def test_a_failing_signer_still_gives_an_event(speech_on, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no secret")

    monkeypatch.setattr(V, "sign", broken)
    ((_, said),) = run(V.SpeechCue(7), [answer(), TABLE])
    assert said == {"type": "speech", "text": S.CANT_READ, "audio": False}


def test_odd_events_never_raise(speech_off):
    cue = V.SpeechCue(7)
    for ev in ({}, {"type": None}, {"type": "chart"}, {"type": "table", "table": None}, {"type": "answer"},
               MARKER):
        assert cue.add(ev) is None
    assert cue.finish()["text"] == S.ERROR


# ---------- equivalence with the saved reply ----------
SCRIPTS = {
    "answer, chart, table": [answer(), CHART, TABLE, {"type": "followups", "options": ["x"]}, {"type": "done"}],
    "answer alone": [answer(verified="canonical"), {"type": "done"}],
    "answer and chart": [answer(verified="corrected"), CHART, {"type": "done"}],
    "flagged with table": [answer(verified="flagged"), TABLE, {"type": "done"}],
    "unchecked": [answer(verified=None), {"type": "done"}],
    "clarify": [{"type": "clarify", "text": "Which month?", "options": ["June", "July", "August", "May"]},
                {"type": "done"}],
    "error first": [{"type": "error", "text": "The AI service isn't configured."}],
    "empty answer": [answer(text=""), CHART, {"type": "done"}],
    "chart error after the table": [answer(), CHART, TABLE, {"type": "error", "text": "x", "ref": "ab"},
                                    {"type": "done"}],
    "error between chart and table": [answer(), CHART, {"type": "error", "text": "x"}, TABLE],
    "draft then answer": [{"type": "answer_delta", "text": "Compliance was 50%."}, answer(), {"type": "done"}],
    "empty table": [answer(), {"type": "table", "table": None}, {"type": "done"}],
    "marker after a chart": [answer(), CHART, MARKER, FOLLOWUPS, {"type": "done"}],
    "marker with no visual": [answer(verified="canonical"), MARKER, FOLLOWUPS, {"type": "done"}],
    "marker after the table": [answer(), CHART, TABLE, MARKER, FOLLOWUPS, {"type": "done"}],
    "marker after a chart error": [answer(), CHART, TABLE, {"type": "error", "text": "x", "ref": "ab"},
                                   MARKER, {"type": "done"}],
}


def fold(events):
    """The events as the stream route sends them (after TurnReply), and the reply it saves."""
    turn = TurnReply("test")
    sent = [turn.add(ev) for ev in events]
    closing = turn.finish()
    if closing:
        sent.append(closing)
    return sent, turn.reply()


@pytest.mark.parametrize("name", list(SCRIPTS))
def test_what_is_said_is_what_the_saved_reply_says(speech_off, name):
    sent, reply = fold(SCRIPTS[name])
    spoken = [s for _, s in run(V.SpeechCue(7), sent)]
    assert len(spoken) == 1
    assert spoken[0]["text"] == S.build_speech(S.TurnResult.from_reply(reply))


def test_turn_reply_sends_the_marker_on_unchanged_and_never_saves_it():
    with_marker = [answer(), CHART, TABLE, MARKER, FOLLOWUPS, {"type": "done"}]
    sent, reply = fold(with_marker)
    sent_without, reply_without = fold([e for e in with_marker if e is not MARKER])
    assert sent[3] == MARKER and sent[:3] + sent[4:] == sent_without
    assert json.dumps(reply) == json.dumps(reply_without)


# ---------- SpeechCue: the spoken summary of a long checked answer ----------
QUESTION = "What was compliance at HCG KR in August?"
# What voice_summary.wait gives back: words, checked against the answer.
SUMMARY_SAID = "Compliance at H C G K R was ninety-eight point four two percent."
# The message of the stub's failure. Raised by name: a log line may show the raising line of code.
BLOWN = "the summary blew up"


class StubSummary:
    """Stands in for voice_summary.start / wait / cancel: records each call; `start` gives a
    token per call, `wait` gives `said`; either raises when told to."""

    def __init__(self, said=SUMMARY_SAID):
        self.said = said
        self.started: list[tuple[str, str]] = []
        self.checked: list[bool] = []
        self.waited: list[object] = []
        self.cancelled: list[object] = []
        self.start_fails = self.wait_fails = False

    def start(self, question, answer, checked=False):
        if self.start_fails:
            raise RuntimeError(BLOWN)
        self.started.append((question, answer))
        self.checked.append(checked)
        return f"pending-{len(self.started)}"

    def wait(self, pending, question, answer):
        if self.wait_fails:
            raise RuntimeError(BLOWN)
        self.waited.append(pending)
        return self.said

    def cancel(self, pending):
        self.cancelled.append(pending)


@pytest.fixture()
def stub(monkeypatch, speech_off):
    s = StubSummary()
    monkeypatch.setattr(voice_summary, "start", s.start)
    monkeypatch.setattr(voice_summary, "wait", s.wait)
    monkeypatch.setattr(voice_summary, "cancel", s.cancel)
    return s


def cue():
    return V.SpeechCue(7, question=QUESTION)


def test_without_a_question_no_summary_is_started(stub):
    ((at, said),) = run(V.SpeechCue(7), [answer(), CHART, TABLE, {"type": "done"}])
    assert stub.started == [] and stub.waited == []
    assert at == 2 and said["text"] == KR_SAID


def test_a_checked_answer_starts_its_summary_at_the_answer_event(stub):
    c = cue()
    assert c.add({"type": "answer_delta", "text": "Compliance was 12.34%."}) is None
    assert stub.started == []                       # never from the streamed draft
    assert c.add(answer()) is None
    assert stub.started == [(QUESTION, KR)]
    assert c.add(CHART) is None and stub.waited == []
    said = c.add(TABLE)
    assert stub.waited == ["pending-1"] and said["text"] == SUMMARY_SAID
    assert stub.checked == [True]


@pytest.mark.parametrize("verified", ["flagged", None, "maybe"])
def test_an_unchecked_answer_is_summarised_too_from_its_text_without_the_banner(stub, verified):
    ((at, said),) = run(cue(), [answer(text=orchestrator.FLAGGED_CAVEAT + KR, verified=verified), TABLE,
                                {"type": "done"}])
    assert stub.started == [(QUESTION, KR)] and stub.checked == [False]
    assert at == 1 and said["text"] == SUMMARY_SAID


@pytest.mark.parametrize("events", [
    [{"type": "clarify", "text": "Which month?", "options": ["June"]}],
    [{"type": "error", "text": "x"}], [answer(text="  "), TABLE],
])
def test_no_summary_for_a_clarify_an_error_or_an_empty_answer(stub, events):
    run(cue(), events + [{"type": "done"}])
    assert stub.started == [] and stub.waited == []


@pytest.mark.parametrize("events, at", [
    ([answer(), CHART, TABLE, MARKER, FOLLOWUPS, {"type": "done"}], 2),
    ([answer(), CHART, MARKER, FOLLOWUPS, {"type": "done"}], 2),
    ([answer(), MARKER, FOLLOWUPS, {"type": "done"}], 1),
    ([answer(), {"type": "answer_delta", "text": "x"}, FOLLOWUPS, {"type": "done"}], 2),
    ([answer()], None),
])
def test_the_summary_is_said_where_the_reading_was(stub, events, at):
    (today,) = run(V.SpeechCue(7), events)
    ((got_at, said),) = run(cue(), events)
    assert got_at == today[0] == at
    assert said == {"type": "speech", "text": SUMMARY_SAID, "audio": False}


def test_no_summary_in_time_says_the_reading(stub):
    stub.said = None
    events = [answer(), CHART, TABLE, {"type": "done"}]
    assert run(cue(), events) == run(V.SpeechCue(7), events)
    assert stub.waited == ["pending-1"]


def test_a_summary_that_fails_the_figure_check_says_the_reading(stub):
    stub.said = "Compliance was twelve point three four percent."
    ((_, said),) = run(cue(), [answer(), TABLE])
    assert said["text"] == KR_SAID


@pytest.mark.parametrize("where", ["start", "wait"])
def test_a_failing_summary_says_the_reading(stub, caplog, where):
    setattr(stub, f"{where}_fails", True)
    with caplog.at_level(logging.WARNING, logger="app.ai.voice_summary"):
        spoken = run(cue(), [answer(), CHART, TABLE, {"type": "done"}])
    assert spoken == [(2, {"type": "speech", "text": KR_SAID, "audio": False})]
    assert "voice.summary outcome=fallback reason=failed err=RuntimeError ref=" in caplog.text
    assert BLOWN not in caplog.text and KR not in caplog.text


def test_a_second_answer_cancels_the_first_summary(stub):
    c = cue()
    c.add(answer(text="Spend was ₹1 Cr. Stock was ₹2 Cr. Compliance was 98.42%."))
    c.add(answer())
    assert stub.cancelled == ["pending-1"]
    said = c.add(TABLE)
    assert stub.started[-1] == (QUESTION, KR) and stub.waited == ["pending-2"]
    assert said["text"] == SUMMARY_SAID


def test_an_unchecked_second_answer_cancels_the_first_summary_and_is_summarised(stub):
    c = cue()
    c.add(answer())
    assert c.add(answer(verified="flagged")) is None
    assert stub.cancelled == ["pending-1"] and stub.checked == [True, False]
    said = c.add(TABLE)
    assert stub.waited == ["pending-2"] and said["text"] == SUMMARY_SAID


LONG = ("Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.42%, with ₹300.21 Cr spent on "
        "formulary drugs. Out-of-formulary spend rose 1.2 pp to ₹43.69 L across 3 hospitals.\n\n"
        "| Hospital | Compliance |\n|---|---|\n| KR | 98.42% |\n| HC06 | 97.10% |")
# What the fake model writes, in slot form (app/ai/voice_slots.py), each sent as the JSON object
# of JSON mode (as_json): the answer's top line only (a soft reply, sent back for a second call),
# the whole answer, and a reply that puts the KR figure with the other hospital (rejected).
TOP_LINE = "Formulary compliance at HCG KR, Bangalore in {P1} was {F1}."
WHOLE = ("Out-of-formulary spend rose {F3} to {F4} across {F5} hospitals, and formulary compliance at HCG KR, "
         "Bangalore in {P1} was {F1}.")
WHOLE_SAID = ("Out-of-formulary spend rose one point two percentage points to forty-three point six nine lakh "
              "rupees across three hospitals, and formulary compliance at H C G K R, Bangalore in August "
              "twenty twenty-six was ninety-eight point four two percent.")
WRONG_HOSPITAL = "HC06 had formulary compliance of {F1}."


def test_a_second_answer_stops_the_first_summarys_second_call(speech_off, monkeypatch):
    # The real summary module, with a fake model: the first answer's call is still running when
    # the second answer arrives. Its reply would be sent back for a second call; it never is.
    monkeypatch.setenv(voice_summary.SWITCH, "on")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key-not-real")
    gate, release, calls = threading.Event(), threading.Event(), []

    def ask(question, answer_text, timeout, history=None):
        calls.append((answer_text, history))
        if len(calls) == 1:
            gate.set()
            release.wait(5)
        return as_json(TOP_LINE), "stop", SimpleNamespace(prompt_tokens=1, completion_tokens=1)

    monkeypatch.setattr(voice_summary, "_ask", ask)
    c = cue()
    c.add(answer(text=LONG))
    first = c.summary
    assert gate.wait(5)
    c.add(answer(text=LONG.replace("98.42%,", "98.40%,")))
    release.set()
    first.future.result(5)
    assert first.progress.cancelled.is_set() and first.progress.attempts == 1
    assert [history for text, history in calls if text == LONG] == [None]


@pytest.mark.parametrize("name", list(SCRIPTS))
def test_the_saved_reply_is_the_same_with_a_summary(stub, name):
    sent, reply = fold(SCRIPTS[name])
    spoken = [s for _, s in run(cue(), sent)]
    assert len(spoken) == 1
    assert SUMMARY_SAID not in json.dumps(reply)


def test_when_both_summaries_fail_the_long_answers_first_statement_is_said_at_once(speech_off, monkeypatch):
    # 2026-11-29 (decisions 3 and 4): the real summary module, a fake model whose first reply and
    # corrected second reply both fail a check. The turn says the answer's first statement, one
    # sentence in natural words, as soon as the second reply is checked, not at the deadline.
    monkeypatch.setenv(voice_summary.SWITCH, "on")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key-not-real")
    calls = []

    def ask(question, answer_text, timeout, history=None):
        calls.append((timeout, history is not None))
        return as_json(WRONG_HOSPITAL), "stop", SimpleNamespace(prompt_tokens=1, completion_tokens=1)

    monkeypatch.setattr(voice_summary, "_ask", ask)
    started = time.monotonic()
    ((at, said),) = run(cue(), [answer(text=LONG), CHART, TABLE, {"type": "done"}])
    assert time.monotonic() - started < voice_summary.VOICE_SUMMARY_BUDGET_S / 5
    assert [second for _timeout, second in calls] == [False, True]
    assert calls[0][0] == voice_summary.FIRST_CALL_TIMEOUT_S
    assert at == 2 and said["text"] == (
        "Formulary compliance at H C G K R, Bangalore in August twenty twenty-six was ninety-eight point four two "
        "percent, with three hundred point two one crore rupees spent on formulary drugs.")
    assert len(S.sentences(said["text"])) == S.LONG_ANSWER_SENTENCES == 1


@pytest.mark.parametrize("verified", ["checked", "flagged", None])
def test_a_slot_summary_is_said_with_the_answers_own_figure_words_checked_or_not(speech_off, monkeypatch, verified):
    # 2026-11-29 (number slots): the real summary module, a fake model that writes in slot form.
    # Each slot is said as the answer writes it, and an unchecked answer is said alike, with no
    # warning in front.
    monkeypatch.setenv(voice_summary.SWITCH, "on")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(voice_summary, "_ask", lambda question, answer_text, timeout, history=None: (
        as_json(WHOLE), "stop", SimpleNamespace(prompt_tokens=1, completion_tokens=1)))
    text = (orchestrator.FLAGGED_CAVEAT + LONG) if verified == "flagged" else LONG
    ((at, said),) = run(cue(), [answer(text=text, verified=verified), CHART, TABLE, {"type": "done"}])
    assert at == 2 and said["text"] == WHOLE_SAID
    assert "verify" not in said["text"].lower() and "{" not in said["text"]
