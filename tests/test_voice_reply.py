# tests/test_voice_reply.py — the spoken part of a voice turn (app/ai/voice_reply.py): the signed
# token POST /ai/speak plays, the fixed phrases, SpokenTurn, which picks the moment and the words
# of a turn (the analysis model's summary when it passes its checks, else the answer's reading),
# SpeechCue, the HTTPS conversation's `speech` event, and for_browser. Pure: no Azure, no
# database. The equivalence tests fold the same events through chat_service.TurnReply, so what is
# said always matches the reply that is saved.
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import re

import jwt
import pytest

from app.ai import orchestrator, signed_token
from app.ai import speech as S
from app.ai import tts
from app.ai import voice_reply as V
from app.ai.voice_live_speech import FLAGGED_LEAD
from app.core.config import settings
from app.services.chat_service import TurnReply
from tests.test_voice_summary import MAIN, WHOLE_SAID, WRITTEN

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
    sig = signed_token.signature("v1." + payload, V._KEY_LABEL)
    return f"v1.{payload}.{base64.urlsafe_b64encode(sig).rstrip(b'=').decode()}"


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
    assert cue.turn.answered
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
    assert at == 1 and said["text"] == f"{FLAGGED_LEAD} {KR_SAID}"
    ((at, _),) = run(V.SpeechCue(7), [{"type": "clarify", "text": "Which month?"}, MARKER])
    assert at == 0


def test_a_chart_without_a_table_is_said_at_the_next_closing_event(speech_off):
    ((at, said),) = run(V.SpeechCue(7), [answer(), CHART, {"type": "done"}])
    assert at == 2 and said["text"] == KR_SAID


@pytest.mark.parametrize("verified", [None, "maybe"])
def test_an_answer_without_a_badge_is_held_and_said_with_its_figures(speech_off, verified):
    ((at, said),) = run(V.SpeechCue(7), [answer(verified=verified), TABLE, {"type": "done"}])
    assert at == 1 and said["text"] == KR_SAID


def test_a_flagged_answer_is_said_after_the_warning_without_its_banner(speech_off):
    # The audit could not confirm its figures: the voice says so, in place of the screen's banner.
    flagged = answer(text=orchestrator.FLAGGED_CAVEAT + KR, verified="flagged")
    ((at, said),) = run(V.SpeechCue(7), [flagged, TABLE, {"type": "done"}])
    assert at == 1 and said["text"] == f"{FLAGGED_LEAD} {KR_SAID}" and "verify" not in said["text"]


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
    def broken(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(S, "build_speech", broken)
    with caplog.at_level(logging.ERROR, logger="app.ai.voice_reply"):
        ((at, said),) = run(V.SpeechCue(7), [answer(), TABLE, {"type": "done"}])
    assert at == 1 and said["text"] == S.CANT_READ and V.verify(said["token"], 7) == S.CANT_READ
    assert "voice.cue_failed ref=" in caplog.text and KR not in caplog.text
    ((at, said),) = run(V.SpeechCue(7), [{"type": "clarify", "text": "Which?", "options": []}])
    assert said["text"] == S.ERROR


def test_a_failing_signer_still_gives_the_words_without_audio(speech_on, monkeypatch, caplog):
    def broken(*a, **k):
        raise RuntimeError("no secret")

    monkeypatch.setattr(V, "sign", broken)
    with caplog.at_level(logging.ERROR, logger="app.ai.voice_reply"):
        ((_, said),) = run(V.SpeechCue(7), [answer(), TABLE])
    assert said == {"type": "speech", "text": KR_SAID, "audio": False}
    assert "voice.cue_sign_failed ref=" in caplog.text and "no secret" not in caplog.text.split("Traceback")[0]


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
    expected = S.build_speech(S.TurnResult.from_reply(reply))
    if reply["verified"] == "flagged" and reply["kind"] == "answer":
        expected = f"{FLAGGED_LEAD} {expected}"
    assert spoken[0]["text"] == expected


def test_turn_reply_sends_the_marker_on_unchanged_and_never_saves_it():
    with_marker = [answer(), CHART, TABLE, MARKER, FOLLOWUPS, {"type": "done"}]
    sent, reply = fold(with_marker)
    sent_without, reply_without = fold([e for e in with_marker if e is not MARKER])
    assert sent[3] == MARKER and sent[:3] + sent[4:] == sent_without
    assert json.dumps(reply) == json.dumps(reply_without)


# ---------- SpokenTurn: the analysis model's summary, checked ----------
def long_answer(**kw):
    return answer(text=MAIN, **kw)


def spoken_after(events):
    turn = V.SpokenTurn()
    for ev in events:
        said = turn.add(ev)
        if said:
            return said
    return turn.finish()


def test_a_summary_that_passes_its_checks_is_said_and_its_source_is_summary():
    said = spoken_after([long_answer(voice_summary=WRITTEN), TABLE, MARKER])
    assert said == V.Spoken(WHOLE_SAID, V.ANSWERED, V.SUMMARY)


@pytest.mark.parametrize("written", [None, "", "Compliance at HCG KR in Aug-26 was 98.4%.", 17,
                                     "Formulary compliance at HCG KR, Bangalore in Aug-26 was {F1}."])
def test_without_a_summary_that_passes_the_answers_first_statement_is_said(written):
    said = spoken_after([long_answer(voice_summary=written), TABLE, MARKER])
    assert said.status == V.ANSWERED and said.source == V.FIRST_STATEMENT
    assert said.words == S.build_speech(S.TurnResult("answer", MAIN))
    assert "ninety-eight point four" not in said.words or said.words.startswith("Formulary compliance")


def test_a_flagged_answers_summary_is_said_after_the_warning():
    flagged = answer(text=orchestrator.FLAGGED_CAVEAT + MAIN, verified="flagged", voice_summary=WRITTEN)
    said = spoken_after([flagged, TABLE, MARKER])
    assert said == V.Spoken(f"{FLAGGED_LEAD} {WHOLE_SAID}", V.ANSWERED, V.SUMMARY)


def test_an_answer_that_cannot_be_read_says_the_apology_without_the_warning():
    said = spoken_after([answer(text="Support runs 24/7.", verified="flagged"), TABLE])
    assert said == V.Spoken(S.CANT_READ, V.ANSWERED, V.FIXED)


def test_a_clarify_needs_detail_and_an_error_failed():
    clarify = spoken_after([{"type": "clarify", "text": "Which month?", "options": ["June", "July"]}])
    assert clarify.status == V.NEEDS_DETAIL and clarify.source == V.CLARIFY
    assert spoken_after([{"type": "error", "text": "x"}]) == V.Spoken(S.ERROR, V.FAILED, V.FIXED)
    assert spoken_after([{"type": "step", "text": "x"}]) == V.Spoken(S.ERROR, V.FAILED, V.FIXED)


def test_words_over_the_tts_cap_are_swapped_for_the_short_apology(monkeypatch):
    monkeypatch.setattr(tts, "MAX_TEXT_CHARS", 50)
    assert spoken_after([long_answer(voice_summary=WRITTEN), TABLE, MARKER]) == V.Spoken(S.CANT_READ, V.ANSWERED, V.FIXED)
    clarify = {"type": "clarify", "text": "Which of these many hospitals do you mean?", "options": ["A b", "C d"]}
    assert spoken_after([clarify]) == V.Spoken(S.CLARIFY_FALLBACK, V.NEEDS_DETAIL, V.FIXED)


def test_only_the_last_answers_summary_is_said():
    turn = V.SpokenTurn()
    assert turn.add(long_answer(voice_summary=WRITTEN)) is None
    assert turn.add(answer()) is None                     # a later answer, without a summary
    assert turn.add(TABLE).words == KR_SAID and turn.answered


def test_the_spoken_words_are_said_once_and_a_failure_falls_back(monkeypatch, caplog):
    turn = V.SpokenTurn()
    turn.add(answer())
    assert turn.add(TABLE) is not None and turn.add(TABLE) is None and turn.finish() is None

    def broken(*_a, **_k):
        raise RuntimeError(MAIN)

    monkeypatch.setattr(V.voice_summary, "from_analysis", broken)
    with caplog.at_level(logging.ERROR, logger="app.ai.voice_reply"):
        said = spoken_after([long_answer(voice_summary=WRITTEN), TABLE, MARKER])
    assert said == V.Spoken(S.CANT_READ, V.ANSWERED, V.FIXED)
    assert "voice.cue_failed ref=" in caplog.text


def test_the_https_cue_says_the_checked_summary_with_its_token(speech_on):
    cue = V.SpeechCue(7)
    assert cue.add(long_answer(voice_summary=WRITTEN)) is None
    assert cue.add(TABLE) is None
    said = cue.add(MARKER)
    assert said["text"] == WHOLE_SAID and V.verify(said["token"], 7) == WHOLE_SAID


# A summary that is not said (a figure the answer does not write): the first statement is.
NOT_SAID = "Compliance at HCG KR in Aug-26 was 98.4%."
FIRST_STATEMENT = S.build_speech(S.TurnResult("answer", MAIN))


def test_an_answer_with_a_summary_is_said_at_the_marker_not_at_the_table_or_a_charts_error():
    """The quick orchestrator's voice answer: its marker may carry the summary written again
    (orchestrator._VoiceSummaryRetry), so the table and a chart's error before it say nothing."""
    turn = V.SpokenTurn()
    assert turn.add(long_answer(voice_summary=WRITTEN)) is None and turn.answered
    for ev in (CHART, TABLE, {"type": "error", "text": "A chart for this answer couldn't be drawn."}):
        assert turn.add(ev) is None
    assert turn.add(MARKER) == V.Spoken(WHOLE_SAID, V.ANSWERED, V.SUMMARY)


def test_an_answer_with_a_summary_and_no_marker_is_still_said():
    assert spoken_after([long_answer(voice_summary=WRITTEN), TABLE, {"type": "done"}]) == \
        V.Spoken(WHOLE_SAID, V.ANSWERED, V.SUMMARY)
    assert spoken_after([long_answer(voice_summary=WRITTEN), TABLE]) == V.Spoken(WHOLE_SAID, V.ANSWERED, V.SUMMARY)


@pytest.mark.parametrize("first, corrected, said, source", [
    (NOT_SAID, WRITTEN, WHOLE_SAID, V.SUMMARY),            # the corrected one replaces the first
    (None, WRITTEN, WHOLE_SAID, V.SUMMARY),                # none was written with the answer
    (WRITTEN, NOT_SAID, FIRST_STATEMENT, V.FIRST_STATEMENT),   # checked like the first, never trusted
])
def test_a_summary_on_the_marker_replaces_the_answers_and_is_checked(first, corrected, said, source):
    events = [long_answer(voice_summary=first), TABLE, {**MARKER, "voice_summary": corrected}]
    assert spoken_after(events) == V.Spoken(said, V.ANSWERED, source)


def test_a_summary_on_the_marker_of_a_flagged_answer_is_said_after_the_warning():
    flagged = answer(text=orchestrator.FLAGGED_CAVEAT + MAIN, verified="flagged", voice_summary=NOT_SAID)
    said = spoken_after([flagged, TABLE, {**MARKER, "voice_summary": WRITTEN}])
    assert said == V.Spoken(f"{FLAGGED_LEAD} {WHOLE_SAID}", V.ANSWERED, V.SUMMARY)


def test_a_failure_reading_the_markers_summary_falls_back(monkeypatch, caplog):
    turn = V.SpokenTurn()
    turn.add(long_answer(voice_summary=WRITTEN))

    def broken(*_a, **_k):
        raise RuntimeError(MAIN)

    monkeypatch.setattr(V.voice_summary, "from_analysis", broken)
    with caplog.at_level(logging.ERROR, logger="app.ai.voice_reply"):
        said = turn.add({**MARKER, "voice_summary": WRITTEN})
    assert said == V.Spoken(S.CANT_READ, V.ANSWERED, V.FIXED) and "voice.cue_failed ref=" in caplog.text


# ---------- for_browser ----------
def test_for_browser_keeps_the_summary_off_and_every_other_event_as_it_is():
    plain = answer()
    assert V.for_browser(plain) is plain
    for ev in (TABLE, CHART, MARKER, {"type": "step", "text": "x"}):
        assert V.for_browser(ev) is ev
    with_summary = long_answer(voice_summary=WRITTEN)
    shown = V.for_browser(with_summary)
    assert "voice_summary" not in shown and shown == long_answer()
    assert with_summary["voice_summary"] == WRITTEN                 # the turn still reads it
    assert V.for_browser({**plain, "voice_summary": None}) == plain
    assert V.for_browser({**MARKER, "voice_summary": WRITTEN}) == MARKER   # the corrected one too


def test_the_summary_is_never_saved():
    _sent, reply = fold([long_answer(voice_summary=WRITTEN), TABLE, {"type": "done"}])
    assert "voice_summary" not in json.dumps(reply)
