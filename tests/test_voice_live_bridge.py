# tests/test_voice_live_bridge.py — one live conversation (app/ai/voice_live_bridge.py) with a fake
# browser, a fake Voice Live and the real chat turn (chat_service.start_turn on a test database,
# the orchestrator a scripted fake), on a fake clock: the opening, the audio relay, small talk (held
# until no call can follow it, woken the moment its wait is over), a data question end to end
# (saved exactly as a typed one; nothing said until its summary, and nothing asked of the model),
# any words in a reply that calls ask_hcg_analytics (a short line, a figure, a long line: muted
# whole, the call still running; nothing said in its place), busy, clarify, errors, the check before
# a turn (a deleted chat, a failing or slow database, a revoked user), superseding a question
# before and after its answer (an earlier answer not yet said dropped by the next question),
# duplicate calls, the question guard (a call tied to its own user turn by Voice Live's item ids,
# waiting for that turn's transcript: 0.03 s, 1 s, 3 s late or never, two turns back to back, the
# live sequence of 2026-12-01; never an earlier turn's words; the model asked to have the user say
# it again, never once the user has moved on: a new turn, or a new question of the same reply; nor
# a lookup for a muted figure the user spoke over), words before a call muted, not cut, when their
# audio comes before the call, or its call before its audio and its audio before its words, a
# lookup the model missed (its line promised one or asked the user to wait, muted, or it announced
# the call, and its reply ended with no call, as live in round 4: the bridge looks the question up
# with the user's words of that turn; small talk, goodbyes, an offer, a clarifying question and a
# reply the user spoke over look nothing up; a promise nothing follows plays: one made while an
# analysis runs, or in the model's request to say a question again; a lookup is dropped when the
# user speaks again before its turn's words come; a turn never heard asks for the question; a late
# call of the model's joins the lookup), one request to say
# it again for one reply's two calls, stop and cancel, interruption and truncation (a reply
# created as the user speaks), the order of a reply's markers and audio, when the bridge may
# speak, the check of what Voice Live said and of what the model says itself (in the shapes the
# recordings show; a muted figure has the bridge look the question up, with no line of its own),
# repeat, the ends of a conversation, and its log.
from __future__ import annotations

import asyncio
import base64
import copy
import dataclasses
import json
import logging
import threading

import pytest

from app.ai import speech, voice_live_session
from app.ai import voice_live_bridge as B
from app.ai import voice_live_speech as L
from app.core.seed import _ensure_seed_admin
from app.models import ChatMessage, User, UserStatus
from app.services import chat_service
from tests.conftest import ADMIN_EMAIL
from tests.voice_live_fakes import (BYTES_PER_MS, CFG, RECORDED_SMALL_TALK, Clock, FakeBrowser, FakeVoiceLive, Harness,
                                    recorded_reply, settle, until)

QUESTION = "What was spend at HCG KR in March 2025?"
ANSWER_TEXT = "Spend at HCG KR was ₹4.56 L in March 2025."
SUMMARY = "Spend at HCG KR was ₹4.56 L in March 2025."
SAID = "Spend at H C G K R was four point five six lakh rupees in March twenty twenty-five."
TABLE = {"type": "table", "table": {"title": "t", "columns": [], "rows": [{"a": 1}]}, "note": ""}


def _answer_event():
    return {"type": "answer", "text": ANSWER_TEXT, "verified": "ok", "options": ["By month?"], "scope": "s",
            "voice_summary": SUMMARY}


SCRIPT = [{"type": "step", "text": "Understanding your question"}, _answer_event(), TABLE, {"type": "visuals_done"},
          {"type": "followups", "options": ["By month?"]}, {"type": "done"}]


class Engine:
    """The fast orchestrator, scripted. `gate` (a threading.Event) holds the turn before its
    answer, yielding a step every few milliseconds (so a cancel is seen at once); `tail` holds it
    after the event of type `hold_after` (an answered turn still saving)."""

    def __init__(self, script=SCRIPT):
        self.script = script
        self.calls = []
        self.gate = None
        self.tail = None
        self.hold_after = "visuals_done"
        self.closed = []

    def __call__(self, query, history=None, **kw):
        self.calls.append({"query": query, "history": list(history or []), **kw})
        try:
            for ev in copy.deepcopy(self.script):
                if ev["type"] == "answer" and self.gate is not None:
                    while not self.gate.wait(0.005):
                        yield {"type": "step", "text": "Thinking it through"}
                yield ev
                if ev["type"] == self.hold_after and self.tail is not None:
                    while not self.tail.wait(0.005):
                        pass
        finally:
            self.closed.append(query)


@pytest.fixture()
def db(db_session_factory):
    s = db_session_factory()
    try:
        _ensure_seed_admin(s)
    finally:
        s.close()
    return db_session_factory


@pytest.fixture()
def user(db):
    s = db()
    try:
        return s.query(User).filter(User.email == ADMIN_EMAIL).first()
    finally:
        s.close()


@pytest.fixture()
def sid(db, user):
    s = db()
    try:
        return chat_service.create_session(s, s.merge(user)).id
    finally:
        s.close()


@pytest.fixture()
def engine(monkeypatch):
    e = Engine()
    monkeypatch.setattr("app.ai.orchestrator.answer", e)
    return e


def saved(db, session_id):
    s = db()
    try:
        return [(m.role, json.loads(m.content) if m.role == "assistant" else m.content)
                for m in s.query(ChatMessage).filter(ChatMessage.session_id == session_id).order_by(ChatMessage.id)]
    finally:
        s.close()


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 20))


def harness(user, db, sid=None, **kw):
    browser = kw.pop("browser", None) or FakeBrowser(session_id=sid)
    upstream = kw.pop("upstream", None) or FakeVoiceLive()
    return Harness(user, db, browser, upstream, **kw)


def _asked_of_the_model(up):
    """The replies of the model's own the bridge asked for (to say a question again): every
    response.create that sets tool_choice."""
    return [e for e in up.of("response.create") if "tool_choice" in e["response"]]


async def ask(h, question=QUESTION, call_id=None, rid=None):
    """The user asks out loud and the model calls ask_hcg_analytics with their words."""
    h.upstream.user_speaks(question)
    return h.upstream.calls("ask_hcg_analytics", {"question": question}, rid=rid, call_id=call_id)


# ---------- 1. opening ----------
def test_the_opening_accepts_the_session_then_says_ready(user, db):
    async def main():
        h = await harness(user, db).start()
        assert h.upstream.sent[0]["type"] == "session.update"
        assert h.upstream.sent[0]["session"]["voice"]["name"] == CFG.voice
        assert h.upstream.sent[0]["session"]["voice"]["rate"] == CFG.rate == "1.15"
        assert h.browser.messages[0] == {"type": "ready", "conversation": h.conversation.id, "input_rate": 16000,
                                         "output_rate": 24000, "idle_s": 120, "max_s": 900}
        assert h.upstream.says() == []                                   # no spoken greeting
        await h.end()
        assert h.browser.of("ended") == [{"type": "ended", "reason": "user"}] and h.browser.closed_with == 1000
        assert h.upstream.closed
    run(main())


def test_a_refused_voice_is_unavailable_with_the_code_logged_only(user, db, caplog):
    async def main():
        h = harness(user, db, upstream=FakeVoiceLive(refuse="invalid_voice"))
        await h.start(ready=False)
        await asyncio.wait_for(h.task, 5)
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert h.browser.messages == [{"type": "unavailable", "reason": "upstream"}] and h.browser.closed_with == 4503
    assert "voice_live.session_refused" in caplog.text and "code=invalid_voice" in caplog.text
    assert "SECRET" not in caplog.text and "voice_live.conversation " not in caplog.text


def test_a_connection_that_fails_is_unavailable(user, db, caplog):
    async def main():
        async def broken(_cfg):
            raise OSError("no route to host SECRET")
        conv = B.Conversation(FakeBrowser(), user, CFG, db, connect=broken, clock=Clock())
        await conv.run()
        return conv
    with caplog.at_level(logging.WARNING):
        conv = run(main())
    assert conv._ws.messages == [{"type": "unavailable", "reason": "upstream"}] and conv._ws.closed_with == 4503
    assert "voice_live.upstream_failed" in caplog.text and "error=OSError" in caplog.text and "SECRET" not in caplog.text


# ---------- 2. audio ----------
def test_audio_is_relayed_and_bad_frames_are_dropped(user, db, caplog):
    async def main():
        h = await harness(user, db).start()
        frame = b"\x10\x00" * 1600                                       # 100 ms at 16 kHz
        h.browser.push(frame)
        h.browser.push(b"\x01")                                          # odd
        h.browser.push(b"\x00" * (B.MAX_AUDIO_FRAME_BYTES + 2))           # too big
        await until(lambda: h.upstream.of("input_audio_buffer.append"))
        # past real time and a half, with the slack: dropped
        for _ in range(30):
            h.browser.push(b"\x00" * B.MAX_AUDIO_FRAME_BYTES)
        await settle()
        appended = h.upstream.of("input_audio_buffer.append")
        await h.end()
        return appended
    with caplog.at_level(logging.WARNING):
        appended = run(main())
    cap = (B.AUDIO_RATE_SLACK_S * 32000 * B.MAX_AUDIO_RATE_FACTOR)
    assert len(appended) == 1 + int((cap - 3200) // B.MAX_AUDIO_FRAME_BYTES)
    assert caplog.text.count("voice_live.bad_client_message") == 2       # audio_frame and audio_rate, once each


def test_odd_messages_are_ignored_and_logged_once_per_kind(user, db, caplog):
    async def main():
        h = await harness(user, db).start()
        for message in ({"type": "start", "ticket": "x"}, {"type": "nope"}, {"type": "nope"}):
            h.browser.push(message)
        h.browser.q.put_nowait({"type": "websocket.receive", "text": "not json"})
        h.browser.q.put_nowait({"type": "websocket.receive", "text": "x" * (B.MAX_CLIENT_MESSAGE_BYTES + 1)})
        h.browser.push({"type": "played", "replies": "all"})
        h.browser.push({"type": ["turn_ack"]})                         # not a name: ignored, not a crash
        await settle()
        assert not h.task.done()
        await h.end()
    with caplog.at_level(logging.WARNING):
        run(main())
    assert caplog.text.count("kind=unknown") == 1 and "kind=not_json" in caplog.text
    assert "kind=too_big" in caplog.text and "kind=played" in caplog.text


# ---------- 3. small talk ----------
def test_small_talk_is_relayed_in_order_and_starts_no_turn(user, db, engine):
    async def main():
        h = await harness(user, db).start()
        h.upstream.user_speaks("Hello, can you hear me?")
        await until(lambda: h.browser.of("user_transcript"))
        h.upstream.reply("Yes, I can hear you. How can I help?")
        await until(lambda: h.browser.of("reply_end"))
        await h.end()
        return h
    h = run(main())
    # all of the reply at one instant of the clock: held for a call until it ends, then released whole,
    # its caption (its transcript being done) right after reply_start
    kinds = [t for t in h.browser.types() if t not in ("ready", "ended")]
    assert kinds == ["user_speaking", "user_stopped", "user_transcript", "reply_start", "assistant_transcript",
                     "reply_audio_done", "reply_end"]
    assert len(h.browser.audio) == 200 * BYTES_PER_MS and engine.calls == []
    assert h.browser.of("assistant_transcript")[0] == {"type": "assistant_transcript", "reply": 1,
                                                       "text": "Yes, I can hear you. How can I help?"}


def _frame_kinds(frames, since=0):
    """The browser's frames from index `since`: "audio", or a message's type and reply."""
    return ["audio" if isinstance(f, bytes) else f"{f['type']}:{f.get('reply', '')}" for f in frames[since:]]


@pytest.mark.parametrize("first_audio_s, delivery_s", [(0.55, 1.7), (0.9, 3.5), (0.15, 1.7)])
def test_a_recorded_reply_plays_as_its_audio_comes(user, db, first_audio_s, delivery_s):
    """As recorded: the last mark has nothing after it, and transcript.done comes after all the
    audio, 1.7-3.5 s after the first. The audio plays as it comes, and nothing is cut. A call may
    follow any line: audio that comes sooner than CALL_WAIT_S after the transcript waits for it,
    then plays in order."""
    async def main():
        h = await harness(user, db).start()
        h.upstream.user_speaks("Can you hear me?")
        await until(lambda: h.browser.of("user_transcript"))
        await recorded_reply(h, RECORDED_SMALL_TALK, first_audio_s, delivery_s)
        await until(lambda: h.browser.of("reply_end"))
        await h.end()
        return h
    h = run(main())
    kinds = _frame_kinds(h.browser.frames, h.browser.frames.index(h.browser.of("reply_start")[0]))
    assert kinds[:11] == ["reply_start:1"] + ["audio"] * 10
    assert kinds[11:] == ["reply_audio_done:1", "assistant_transcript:1", "reply_end:1", "ended:"]
    assert len(h.browser.audio) == 10 * 300 * BYTES_PER_MS
    assert not h.upstream.of("response.cancel") and h.upstream.says() == []


@pytest.mark.parametrize("line", ["Give me a second.", "Just a second, I'm on it.", "One second, please.",
                                  "On it, one moment.", "Working on it.", "No problem, I'll have that for you shortly."])
def test_a_line_asking_the_user_to_wait_with_no_call_is_never_heard_and_the_bridge_looks_it_up(
        user, db, sid, engine, caplog, line):
    """A wait asked for with no lookup verb ("a second" is no figure): with no call nothing else
    would follow it, so it is a promise, muted whole, and the bridge looks the question up with the
    user's words; the summary is the first thing heard."""
    asked = "How are sales doing at HCG KR?"

    async def main():
        h = await harness(user, db, sid).start()
        h.upstream.user_speaks(asked)
        h.upstream.reply(line)
        await until(lambda: SAID in h.upstream.says(), "the summary said")
        await until(lambda: h.browser.of("reply_end"))
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [SAID]
    assert len(h.browser.of("reply_start")) == 1 and not h.upstream.of("response.cancel")
    assert "reason=promise " in caplog.text and "reason=figure" not in caplog.text
    assert [c["query"] for c in engine.calls] == [asked] and "looked_up=1 " in caplog.text


def test_a_figure_in_a_line_of_the_models_is_never_captioned(user, db, sid, engine):
    """The reply's transcript is done before the user's transcript of their turn: the caption
    waits for the check, which finds the figure, so it never shows. The reply is muted, not
    cancelled (a call may follow it), and when it ends without one the bridge looks the question
    up itself, with the user's words of that turn, and no line of its own in its place."""
    async def main():
        h = await harness(user, db, sid).start()
        h.upstream.push({"type": "input_audio_buffer.speech_started"}, {"type": "input_audio_buffer.speech_stopped"},
                        {"type": "input_audio_buffer.committed"})
        rid = h.upstream.reply("Sure. Sales were five crore rupees.", done=False)
        await settle()
        h.upstream.push({"type": "conversation.item.input_audio_transcription.completed",
                         "transcript": "How are sales?"})
        await until(lambda: h.conversation._counts["unverified"] == 1, "the figure found")
        await settle()
        assert not h.browser.of("turn_start")                           # nothing until the reply ends
        h.upstream.done(rid)
        await until(lambda: SAID in h.upstream.says(), "the summary said")
        await until(lambda: h.browser.of("reply_end") and h.browser.of("assistant_transcript"))
        await h.end()
        return h, rid
    h, rid = run(main())
    assert not any("crore" in m.get("text", "") for m in h.browser.messages)
    assert [m["question"] for m in h.browser.of("turn_start")] == ["How are sales?"] == [c["query"] for c in engine.calls]
    assert h.upstream.says() == [SAID] and h.upstream.outputs() == []
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [SAID]       # nothing of the muted reply
    assert not any("tool_choice" in e["response"] for e in h.upstream.of("response.create"))
    assert not h.upstream.of("response.cancel")
    # nothing of it reached the browser: Voice Live keeps none of it
    assert {"type": "conversation.item.truncate", "item_id": f"item_{rid}", "content_index": 0,
            "audio_end_ms": 0} in h.upstream.of("conversation.item.truncate")


# ---------- 4. a data question ----------
def test_a_data_question_runs_as_a_chat_turn_and_its_checked_summary_is_said(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid, browser=FakeBrowser(session_id=sid, context={"page": "formulary"})).start()
        await ask(h, call_id="call_a")
        await until(lambda: h.browser.of("turn_end"), "turn_end")
        await until(lambda: SAID in h.upstream.says(), "the summary said")
        await until(lambda: len(h.browser.of("reply_end")) == 1)
        await h.end()
        return h
    h = run(main())
    assert h.browser.of("turn_start") == [{"type": "turn_start", "turn": 1, "question": QUESTION}]
    (call,) = engine.calls
    assert call["voice"] is True and call["context"] == {"page": "formulary"} and call["query"] == QUESTION
    events = [m["event"] for m in h.browser.of("turn_event")]
    assert [e["type"] for e in events][0] == "user_message" and events[-1]["type"] == "persisted"
    assert "voice_summary" not in json.dumps(h.browser.messages)
    assert h.browser.of("turn_end") == [{"type": "turn_end", "turn": 1, "outcome": "done"}]
    # the result only (no line of the bridge's while it ran): its tool output sent at once before its create
    assert h.upstream.says() == [SAID]
    kinds = [e["type"] for e in h.upstream.sent]
    output_at = kinds.index("conversation.item.create")
    assert kinds[output_at + 1] == "response.create"
    assert h.upstream.outputs() == [{"call_id": "call_a", "status": "answered", "spoken_to_user": SAID}]
    # saved exactly as a typed question saves it
    s = db()
    try:
        typed = chat_service.create_session(s, s.merge(user)).id
        list(chat_service.stream_message_events(s, typed, QUESTION))
    finally:
        s.close()
    assert saved(db, sid) == saved(db, typed)


def test_the_summary_in_the_recorded_shape_is_said_whole(user, db, sid, engine):
    """As recorded: the whole summary in one transcript delta, its first audio 0.77 s later and
    its audio over 2.65 s, transcript.done after it all."""
    async def main():
        h = await harness(user, db, sid, upstream=FakeVoiceLive(speak=False)).start()
        await ask(h, call_id="q")
        await until(lambda: SAID in h.upstream.says(), "the summary said")
        metadata = h.upstream.of("response.create")[-1]["response"]["metadata"]
        await recorded_reply(h, [SAID], 0.77, 2.65, metadata=metadata)
        await until(lambda: len(h.browser.of("reply_end")) == 1)
        await h.end()
        return h
    h = run(main())
    assert not h.upstream.of("response.cancel") and h.upstream.says() == [SAID]
    assert len(h.browser.audio) == 10 * 300 * BYTES_PER_MS
    assert h.browser.of("assistant_transcript") == [{"type": "assistant_transcript", "reply": 1, "text": SAID}]
    assert h.conversation._last_spoken == SAID


# A line of the model's before its call, as round 6 asked for one ("Sure, checking that now.").
OWN_LINE = "Sure, checking KR's spend now."


def test_a_data_question_is_silent_until_its_summary(user, db, sid, engine, caplog):
    """The model calls ask_hcg_analytics with no words (wording L, 30 of 30 live): nothing is said,
    however long the turn runs, until its summary (the chat shows the turn's progress), and the
    model is asked for nothing, no line and no reply of its own; the summary's words are the first
    the user hears."""
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        await ask(h, call_id="q")
        await until(lambda: engine.calls and h.browser.of("turn_start"), "the turn running")
        for _ in range(4):
            await h.advance(B.MAX_TOOL_S / 5)
            assert not h.browser.of("reply_start") and not h.upstream.of("response.create")
        engine.gate.set()
        await until(lambda: SAID in h.upstream.says())
        await until(lambda: h.browser.of("reply_end"))
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert h.upstream.says() == [SAID] and not h.upstream.of("response.cancel")
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [SAID]
    assert len(h.browser.of("reply_start")) == 1 and len(h.browser.audio) == 200 * BYTES_PER_MS
    assert h.upstream.outputs() == [{"call_id": "q", "status": "answered", "spoken_to_user": SAID}]
    assert _asked_of_the_model(h.upstream) == [] and len(h.upstream.of("response.create")) == 1
    assert h.conversation._counts["unverified"] == 0 and "voice_live.unverified_figure" not in caplog.text


def test_the_models_own_line_with_a_figure_is_never_heard_and_the_call_still_runs(user, db, sid, engine):
    """A line before the call that says a figure nobody said is muted before any of its audio
    plays, whole (there is no word timing to cut a clause out). The reply is not cancelled, so its
    call comes and runs; nothing replaces the line (no "let me check that properly", no lookup),
    and Voice Live keeps none of it."""
    async def main():
        h = await harness(user, db, sid).start()
        h.upstream.user_speaks(QUESTION)
        rid = h.upstream.line_then_call("Sure, pulling up the spend at HCG KR, about five lakh rupees.",
                                        "ask_hcg_analytics", {"question": QUESTION}, call_id="q")
        await until(lambda: SAID in h.upstream.says(), "the summary said")
        await until(lambda: h.browser.of("reply_end"))
        await h.end()
        return h, rid
    h, rid = run(main())
    assert h.upstream.says() == [SAID] and not h.upstream.of("response.cancel")
    assert not any("five lakh" in m.get("text", "") for m in h.browser.messages)
    assert len(h.browser.of("reply_start")) == 1 and len(h.browser.audio) == 200 * BYTES_PER_MS   # the summary only
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [SAID]
    assert h.conversation._counts["unverified"] == 1 and len(engine.calls) == 1
    assert {"type": "conversation.item.truncate", "item_id": f"item_{rid}", "content_index": 0,
            "audio_end_ms": 0} in h.upstream.of("conversation.item.truncate")


# Words in a reply that calls ask_hcg_analytics: the round-6 line (four words, no figure), one with
# the user's own figure, and thirteen words as live on 2026-12-01 (about seven seconds).
LONG_LINE = "Let me check the formulary compliance for HCG KR Bangalore for you now."
WORDS_WITH_A_CALL = [OWN_LINE, "Sure, checking March 2025 for KR.", LONG_LINE]


@pytest.mark.parametrize("line", WORDS_WITH_A_CALL)
def test_any_words_in_a_reply_that_calls_are_never_heard_and_the_call_still_runs(user, db, sid, engine, caplog, line):
    """However short and whatever it says: the reply is muted before any of its audio plays, whole
    (no playback_stop: nothing of it reached the browser), and not cancelled, so its call runs, once.
    Nothing replaces it (no lookup, nothing of the bridge's, nothing asked of the model) and Voice
    Live keeps none of it; the summary is the first thing heard."""
    async def main():
        h = await harness(user, db, sid).start()
        h.upstream.user_speaks(QUESTION)
        rid = h.upstream.line_then_call(line, "ask_hcg_analytics", {"question": QUESTION}, call_id="q")
        await until(lambda: SAID in h.upstream.says(), "the summary said")
        await until(lambda: h.browser.of("reply_end"))
        await h.end()
        return h, rid
    with caplog.at_level(logging.INFO):
        h, rid = run(main())
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [SAID]
    assert len(h.browser.of("reply_start")) == 1 and len(h.browser.audio) == 200 * BYTES_PER_MS   # the summary only
    assert not h.browser.of("playback_stop") and not h.upstream.of("response.cancel")
    assert len(engine.calls) == 1 and engine.calls[0]["query"] == QUESTION
    assert "reason=call " in caplog.text and line not in caplog.text and "voice_live.looked_up" not in caplog.text
    assert h.upstream.says() == [SAID] and _asked_of_the_model(h.upstream) == []
    assert {"type": "conversation.item.truncate", "item_id": f"item_{rid}", "content_index": 0,
            "audio_end_ms": 0} in h.upstream.of("conversation.item.truncate")


@pytest.mark.parametrize("line", WORDS_WITH_A_CALL)
def test_a_line_whose_audio_comes_before_its_call_is_muted_not_cut(user, db, sid, engine, caplog, line):
    """Never recorded, but possible: the line's first audio before its call is announced. Every
    line holds its audio for a call that may still come, so none of it plays: no reply_start, no
    playback_stop, and the call runs."""
    async def main():
        h = await harness(user, db, sid).start()
        up = h.upstream
        up.user_speaks(QUESTION)
        await settle()
        rid = up.next_id()
        up.active = rid
        audio = base64.b64encode(b"\x01\x00" * (BYTES_PER_MS // 2) * 200).decode()
        up.push({"type": "response.created", "response": {"id": rid, "status": "in_progress"}},
                {"type": "response.output_item.added", "response_id": rid,
                 "item": {"id": f"item_{rid}", "type": "message", "role": "assistant"}},
                *[{"type": "response.audio_transcript.delta", "response_id": rid, "delta": word + " "}
                  for word in line.split(" ")],
                {"type": "response.audio.delta", "response_id": rid, "delta": audio})
        await settle()
        await h.advance(L.CALL_WAIT_S / 2)
        assert not h.browser.of("reply_start")                          # held for a call that may follow
        up.push(*up.call_events(rid, "ask_hcg_analytics", {"question": QUESTION}, "q"),
                {"type": "response.audio.delta", "response_id": rid, "delta": audio},
                {"type": "response.audio.done", "response_id": rid},
                {"type": "response.audio_transcript.done", "response_id": rid, "transcript": line})
        up.done(rid)
        await until(lambda: SAID in up.says(), "the summary said")
        await until(lambda: h.browser.of("reply_end"))
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert not h.browser.of("playback_stop") and len(h.browser.of("reply_start")) == 1   # the summary only
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [SAID]
    assert len(h.browser.audio) == 200 * BYTES_PER_MS
    assert "reason=call " in caplog.text and [c["query"] for c in engine.calls] == [QUESTION]


def test_a_reply_whose_call_comes_before_its_audio_and_its_words_after_it_is_muted_not_cut(user, db, sid, engine,
                                                                                            caplog):
    """Never recorded (no calling reply of round 7 said a word): the call first, then a line's
    audio before its transcript. The reply calls, so its audio is held from the call on, and muted
    whole once its words come: nothing of it reaches the browser, and the call runs."""
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        up = h.upstream
        up.user_speaks(QUESTION)
        await settle()
        rid = up.next_id()
        up.active = rid
        audio = base64.b64encode(b"\x01\x00" * (BYTES_PER_MS // 2) * 200).decode()
        up.push({"type": "response.created", "response": {"id": rid, "status": "in_progress"}},
                *up.call_events(rid, "ask_hcg_analytics", {"question": QUESTION}, "q"),
                {"type": "response.output_item.added", "response_id": rid,
                 "item": {"id": f"item_{rid}", "type": "message", "role": "assistant"}},
                {"type": "response.audio.delta", "response_id": rid, "delta": audio})
        await settle()
        await h.advance(L.CALL_WAIT_S * 2)
        assert not h.browser.of("reply_start")                          # held: it calls
        up.push({"type": "response.audio_transcript.delta", "response_id": rid, "delta": "Sure, checking that now."},
                {"type": "response.audio.delta", "response_id": rid, "delta": audio},
                {"type": "response.audio.done", "response_id": rid})
        up.done(rid)
        await settle()
        engine.gate.set()
        await until(lambda: SAID in up.says(), "the summary said")
        await until(lambda: h.browser.of("reply_end"))
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert not h.browser.of("playback_stop") and len(h.browser.of("reply_start")) == 1   # the summary only
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [SAID]
    assert len(h.browser.audio) == 200 * BYTES_PER_MS
    assert "reason=call " in caplog.text and [c["query"] for c in engine.calls] == [QUESTION]


def test_small_talk_audio_held_for_a_call_plays_the_moment_its_wait_is_over(user, db, engine):
    """No clock tick (one a minute here) and no more audio: the wake-up the held reply set for
    the end of its wait for a call (CALL_WAIT_S from its last transcript piece) releases it, in
    real time, as soon as no call can follow."""
    async def main():
        h = await harness(user, db, tick_s=60).start()
        up = h.upstream
        up.user_speaks("Hello, can you hear me?")
        await until(lambda: h.browser.of("user_transcript"))
        rid = up.next_id()
        up.active = rid
        audio = base64.b64encode(b"\x01\x00" * (BYTES_PER_MS // 2) * 200).decode()
        up.push({"type": "response.created", "response": {"id": rid, "status": "in_progress"}},
                {"type": "response.output_item.added", "response_id": rid,
                 "item": {"id": f"item_{rid}", "type": "message", "role": "assistant"}},
                *[{"type": "response.audio_transcript.delta", "response_id": rid, "delta": token}
                  for token in RECORDED_SMALL_TALK],
                {"type": "response.audio.delta", "response_id": rid, "delta": audio})
        await settle()
        assert not h.browser.of("reply_start")                          # held: a call may still follow
        h.clock.now += L.CALL_WAIT_S
        started = asyncio.get_running_loop().time()
        await until(lambda: h.browser.of("reply_start"), "released by the wake-up")
        waited = asyncio.get_running_loop().time() - started
        up.done(rid)
        await until(lambda: h.browser.of("reply_end"))
        await h.end()
        return h, waited
    h, waited = run(main())
    assert waited < L.CALL_WAIT_S + B.WAKE_SLACK_S + 1.0 < 60
    assert len(h.browser.audio) == 200 * BYTES_PER_MS and h.conversation._wake is None
    assert B.WAKE_SLACK_S == 0.01


def test_a_long_line_with_no_call_plays_whole_with_its_markers_in_order(user, db, engine):
    """Small talk, its audio and its end all at once (no time for the call wait to pass): it
    plays whole when its reply ends, reply_audio_done after its audio (the caption, its transcript
    being done, right after reply_start, as for any reply released after its transcript.done)."""
    async def main():
        h = await harness(user, db).start()
        h.upstream.user_speaks("Hello, can you hear me?")
        await until(lambda: h.browser.of("user_transcript"))
        h.upstream.reply(" ".join(RECORDED_SMALL_TALK))
        await until(lambda: h.browser.of("reply_end"))
        await h.end()
        return h
    h = run(main())
    kinds = _frame_kinds(h.browser.frames, h.browser.frames.index(h.browser.of("reply_start")[0]))
    assert kinds == ["reply_start:1", "assistant_transcript:1", "audio", "audio", "reply_audio_done:1", "reply_end:1",
                     "ended:"]
    assert len(h.browser.audio) == 200 * BYTES_PER_MS and engine.calls == []


def test_small_talk_may_still_say_the_users_own_figure_back(user, db):
    """A reply that calls nothing may say the user's own figure (one that calls is muted whatever
    it says)."""
    async def main():
        h = await harness(user, db).start()
        h.upstream.user_speaks("Can you look at March 2025 for me later?")
        h.upstream.reply("Of course, March 2025 whenever you are ready, just ask me about it in a moment.")
        await until(lambda: h.browser.of("reply_end"))
        await h.end()
        return h
    h = run(main())
    assert h.browser.of("assistant_transcript")[0]["text"].startswith("Of course, March 2025")


def test_nothing_is_said_while_the_user_turn_has_no_reply_and_the_result_waits(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        h.upstream.user_speaks(QUESTION)
        rid = h.upstream.calls("ask_hcg_analytics", {"question": QUESTION}, done=False)
        await until(lambda: h.browser.of("turn_start"))
        await settle()
        assert h.upstream.says() == []                                   # the tool-call reply is still going
        h.upstream.done(rid)
        await settle()
        assert h.upstream.says() == []                                   # no line of the bridge's while it runs
        engine.gate.set()
        await until(lambda: SAID in h.upstream.says())
        await h.end()
    run(main())


# ---------- 5. busy ----------
@pytest.mark.parametrize("ack", ["refused", "silent"])
def test_a_turn_the_browser_does_not_take_is_busy(user, db, sid, engine, ack):
    async def main():
        browser = FakeBrowser(session_id=sid, ack=False)
        h = await harness(user, db, sid, browser=browser).start()
        await ask(h, call_id="call_b")
        await until(lambda: h.browser.of("turn_start"))
        if ack == "refused":
            h.browser.push({"type": "turn_ack", "turn": 1, "accepted": False})
        else:
            await h.advance(B.TURN_ACK_TIMEOUT_S + 0.1)
        await until(lambda: L.BUSY_LINE in h.upstream.says())
        await h.end()
        return h
    h = run(main())
    assert h.upstream.outputs() == [{"call_id": "call_b", "status": "busy", "spoken_to_user": L.BUSY_LINE}]
    assert engine.calls == [] and h.browser.of("turn_end") == [{"type": "turn_end", "turn": 1, "outcome": "failed"}]


def test_the_summary_written_again_on_the_marker_is_the_one_said_and_never_shown(user, db, sid, monkeypatch):
    """The answer goes out with the first summary (one that is not said: a figure the answer does
    not write); the marker carries the one written again (orchestrator._VoiceSummaryRetry). Read
    whole, the answer would say its second sentence too."""
    answer_ev = {**_answer_event(), "text": ANSWER_TEXT + " It was ₹3.12 L in February 2025.",
                 "voice_summary": "Spend at HCG KR was ₹4.6 L in March 2025."}
    monkeypatch.setattr("app.ai.orchestrator.answer", Engine([
        answer_ev, TABLE, {"type": "visuals_done", "voice_summary": SUMMARY}, {"type": "done"}]))

    async def main():
        h = await harness(user, db, sid).start()
        await ask(h, call_id="call_a")
        await until(lambda: h.upstream.outputs(), "the result")
        await h.end()
        return h
    h = run(main())
    assert h.upstream.outputs() == [{"call_id": "call_a", "status": "answered", "spoken_to_user": SAID}]
    assert "voice_summary" not in json.dumps(h.browser.messages)


# ---------- 6. clarify, error, empty question, a deleted chat ----------
def test_a_clarify_is_said_and_needs_detail(user, db, sid, monkeypatch):
    monkeypatch.setattr("app.ai.orchestrator.answer", Engine([
        {"type": "clarify", "text": "Which month do you mean?", "options": ["June", "July"]}, {"type": "done"}]))

    async def main():
        h = await harness(user, db, sid).start()
        await ask(h, call_id="c")
        await until(lambda: h.upstream.outputs())
        await h.end()
        return h
    (out,) = run(main()).upstream.outputs()
    assert out["status"] == "needs_detail" and out["spoken_to_user"].startswith("Which month do you mean?")


def test_an_engine_error_is_the_apology_and_failed(user, db, sid, monkeypatch):
    monkeypatch.setattr("app.ai.orchestrator.answer", Engine([{"type": "error", "text": "isn't configured"}]))

    async def main():
        h = await harness(user, db, sid).start()
        await ask(h, call_id="c")
        await until(lambda: h.browser.of("turn_end") and h.upstream.outputs())
        await h.end()
        return h
    h = run(main())
    assert h.upstream.outputs() == [{"call_id": "c", "status": "failed", "spoken_to_user": B.speech.ERROR}]
    assert h.browser.of("turn_end")[0]["outcome"] == "failed"


ASK_AGAIN_LINE = "Sorry, could you say that again?"


@pytest.mark.parametrize("args", [{}, {"question": "   "}, {"question": 7}, {"question": "x" * 501}])
def test_a_call_without_a_question_has_the_model_ask_for_it_again_once_a_turn(user, db, sid, engine, args):
    """The model is told the question did not come through and asks again in its own words (a
    reply that may call no tool); a second such call in the same user turn gets the fixed line."""
    async def main():
        h = await harness(user, db, sid).start()
        h.upstream.user_speaks("Um, what about that thing?")
        h.upstream.calls("ask_hcg_analytics", args, call_id="c")
        await until(lambda: h.upstream.of("response.create"), "the model asked to ask again")
        h.upstream.reply(ASK_AGAIN_LINE)
        await until(lambda: h.browser.of("reply_end"))
        h.upstream.calls("ask_hcg_analytics", args, call_id="d")
        await until(lambda: L.MISSING_QUESTION in h.upstream.says())
        await h.end()
        return h
    h = run(main())
    assert h.upstream.outputs() == [{"call_id": "c", "status": voice_live_session.NOT_HEARD},
                                    {"call_id": "d", "status": "needs_detail", "spoken_to_user": L.MISSING_QUESTION}]
    assert h.upstream.of("response.create")[0] == voice_live_session.ask_again() == {
        "type": "response.create", "response": {"tool_choice": "none"}}
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [ASK_AGAIN_LINE, L.MISSING_QUESTION]
    assert engine.calls == [] and not h.browser.of("turn_start")


def test_a_request_to_say_it_again_that_promises_a_check_is_heard(user, db, sid, engine, caplog):
    """The model's request to say a question again is no reply to the user's turn: the bridge
    looks nothing up for it, so a lookup promised in it is not muted (the user would be left with
    nothing, never asked to repeat the question). It plays, and nothing is looked up."""
    line = "Sorry, that didn't come through. Let me check again."

    async def main():
        h = await harness(user, db, sid).start()
        h.upstream.user_speaks("Um, what about that thing?")
        h.upstream.calls("ask_hcg_analytics", {}, call_id="c")
        await until(lambda: h.upstream.of("response.create"), "the model asked to ask again")
        h.upstream.reply(line)
        await until(lambda: h.browser.of("reply_end"))
        await h.advance(L.USER_TRANSCRIPT_WAIT_S + 0.5)
        await settle()
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert L.promises_lookup(line)
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [line]
    assert "voice_live.unverified_figure" not in caplog.text and "voice_live.looked_up" not in caplog.text
    assert engine.calls == [] and not h.browser.of("turn_start")


def test_one_reply_with_two_calls_that_did_not_come_through_asks_again_once(user, db, sid, engine):
    """Both calls of one reply have no question: the model is told so for each and asks the user
    once; MISSING_QUESTION, for a second request of the same turn, is never said."""
    async def main():
        h = await harness(user, db, sid).start()
        up = h.upstream
        item = up.user_speaks("Um, what about that thing?")
        rid = up.next_id()
        up.active = rid
        up.push({"type": "response.created", "response": {"id": rid, "status": "in_progress"}},
                *up.call_events(rid, "ask_hcg_analytics", {}, "c1", after=item),
                *up.call_events(rid, "ask_hcg_analytics", {"question": "  "}, "c2", after=item))
        up.done(rid)
        await until(lambda: up.of("response.create"), "the model asked to ask again")
        up.reply(ASK_AGAIN_LINE)
        await until(lambda: h.browser.of("reply_end"))
        await settle()
        await h.end()
        return h
    h = run(main())
    assert h.upstream.outputs() == [{"call_id": "c1", "status": voice_live_session.NOT_HEARD},
                                    {"call_id": "c2", "status": voice_live_session.NOT_HEARD}]
    assert h.upstream.of("response.create") == [voice_live_session.ask_again()]
    assert h.upstream.says() == [] and engine.calls == []
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [ASK_AGAIN_LINE]


def test_a_deleted_chat_is_said_and_no_turn_runs(user, db, engine):
    async def main():
        h = await harness(user, db, 424242).start()
        await ask(h, call_id="c")
        await until(lambda: h.upstream.outputs())
        await h.end()
        return h
    h = run(main())
    assert h.upstream.outputs() == [{"call_id": "c", "status": "failed", "spoken_to_user": L.SESSION_GONE}]
    assert engine.calls == [] and h.browser.of("turn_end")[0]["outcome"] == "failed"


def test_a_failing_check_before_the_turn_is_said_as_an_error(user, db, sid, engine, monkeypatch, caplog):
    def locked(factory, user_id, session_id):
        raise RuntimeError("database is locked")
    monkeypatch.setattr(B, "_turn_check", locked)

    async def main():
        h = await harness(user, db, sid).start()
        await ask(h, call_id="q")
        await until(lambda: speech.ERROR in h.upstream.says())
        await h.end()
        return h
    with caplog.at_level(logging.WARNING):
        h = run(main())
    assert engine.calls == [] and h.conversation._current is None
    assert h.upstream.outputs() == [{"call_id": "q", "status": "failed", "spoken_to_user": speech.ERROR}]
    assert h.browser.of("turn_end") == [{"type": "turn_end", "turn": 1, "outcome": "failed"}]
    assert "voice_live.turn_check_failed" in caplog.text and "ref=" in caplog.text


def test_a_check_before_the_turn_that_never_ends_is_bounded(user, db, sid, engine, monkeypatch):
    release = threading.Event()

    def stuck(factory, user_id, session_id):
        release.wait(5)
        return B._CHAT_OK
    monkeypatch.setattr(B, "_turn_check", stuck)

    async def main():
        h = await harness(user, db, sid).start()
        await ask(h, call_id="q")
        await until(lambda: h.browser.of("turn_start"))
        await settle()
        await h.advance(B.TURN_CHECK_TIMEOUT_S + 0.1)
        await until(lambda: speech.ERROR in h.upstream.says())
        release.set()
        await settle(0.1)
        await h.end()
        return h
    h = run(main())
    assert engine.calls == []                                           # the late check starts nothing
    assert h.browser.of("turn_end") == [{"type": "turn_end", "turn": 1, "outcome": "failed"}]


def test_a_user_revoked_mid_conversation_gets_no_analysis_and_the_conversation_ends(user, db, sid, engine, caplog):
    async def main():
        h = await harness(user, db, sid).start()
        s = db()
        try:
            s.query(User).filter(User.id == user.id).update({"status": UserStatus.REJECTED})
            s.commit()
        finally:
            s.close()
        await ask(h, call_id="q")
        await asyncio.wait_for(h.task, 5)
        return h
    with caplog.at_level(logging.WARNING):
        h = run(main())
    assert engine.calls == [] and [r for r, _ in saved(db, sid)] == [] and h.upstream.outputs() == []
    assert h.browser.of("ended") == [{"type": "ended", "reason": "revoked"}] and h.browser.closed_with == 4403
    assert "voice_live.not_approved" in caplog.text


# ---------- 7. a new question before the answer ----------
def test_a_new_question_before_the_answer_cancels_the_old_one(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        await ask(h, call_id="old")
        await until(lambda: engine.calls, "the first turn")
        await ask(h, "And at HCG HSR?", call_id="new")
        await until(lambda: len(engine.calls) == 2, "the second turn")
        await until(lambda: QUESTION in engine.closed, "the first turn closed")
        engine.gate.set()
        await until(lambda: len(h.browser.of("turn_end")) == 2)
        await h.end()
        return h
    h = run(main())
    frames = [(m["type"], m.get("turn"), m.get("outcome")) for m in h.browser.messages
              if m["type"] in ("turn_start", "turn_end")]
    assert frames == [("turn_start", 1, None), ("turn_end", 1, "stopped"), ("turn_start", 2, None),
                      ("turn_end", 2, "done")]
    outputs = h.upstream.outputs()
    assert outputs[0] == {"call_id": "old", "status": "cancelled"}
    # a cancelled call gets no reply of its own: no create follows its output
    sent = h.upstream.sent
    at = next(i for i, e in enumerate(sent) if e["type"] == "conversation.item.create")
    assert all(e["type"] != "response.create" for e in sent[at:at + 1])
    assert [o["call_id"] for o in outputs] == ["old", "new"]


def test_a_new_question_drops_an_earlier_answer_not_yet_said(user, db, sid, engine):
    """The first answer comes while the user asks the next question, so it waits; the model calls
    for the new question, with no words. The waiting answer is dropped (said after the new
    question, its figures would sound like the new answer): its call is told it was cancelled, the
    reply under way is not cancelled, and the first turn is still saved."""
    second = "And what about HCG Vizag?"
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        await ask(h, call_id="q1")
        await until(lambda: engine.calls, "the first turn")
        h.upstream.push({"type": "input_audio_buffer.speech_started"})
        await settle()
        engine.gate.set()
        await until(lambda: h.browser.of("turn_end"), "the first turn answered")
        await settle()
        assert h.upstream.says() == []                                   # the user is speaking
        h.upstream.push({"type": "input_audio_buffer.speech_stopped"}, {"type": "input_audio_buffer.committed"},
                        {"type": "conversation.item.input_audio_transcription.completed", "transcript": second})
        h.upstream.calls("ask_hcg_analytics", {"question": second}, call_id="q2")
        await until(lambda: len(h.browser.of("turn_end")) == 2, "the second turn")
        await until(lambda: SAID in h.upstream.says(), "the second answer said")
        await until(lambda: h.browser.of("reply_end"))
        await settle(0.2)                                                # nothing more comes
        await h.end()
        return h
    h = run(main())
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [SAID]
    assert h.upstream.says() == [SAID]                                   # the second answer's, once
    assert h.upstream.outputs() == [{"call_id": "q1", "status": "cancelled"},
                                    {"call_id": "q2", "status": "answered", "spoken_to_user": SAID}]
    assert not h.upstream.of("response.cancel")
    assert [r for r, _ in saved(db, sid)] == ["user", "assistant", "user", "assistant"]


# ---------- 8. a new question after the answer ----------
def test_a_new_question_after_the_answer_waits_for_it_to_be_saved(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid).start()
        engine.tail = threading.Event()
        await ask(h, call_id="first")
        await until(lambda: any(m["event"]["type"] == "visuals_done" for m in h.browser.of("turn_event")))
        await ask(h, "And by month?", call_id="second")
        await settle(0.1)
        assert len(engine.calls) == 1 and len(h.browser.of("turn_start")) == 1     # waits, nothing cancelled
        engine.tail.set()
        await until(lambda: len(engine.calls) == 2, "the second turn")
        await until(lambda: len(h.browser.of("turn_end")) == 2)
        await h.end()
        return h
    h = run(main())
    assert QUESTION in engine.closed and h.browser.of("turn_end")[0]["outcome"] == "done"
    # the second turn's history holds the first answer, saved
    assert engine.calls[1]["history"][-1]["content"].startswith(ANSWER_TEXT)
    assert [r for r, _ in saved(db, sid)] == ["user", "assistant", "user", "assistant"]


def test_the_wait_for_an_answered_turn_is_bounded(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid).start()
        engine.tail = threading.Event()
        await ask(h, call_id="first")
        await until(lambda: any(m["event"]["type"] == "visuals_done" for m in h.browser.of("turn_event")))
        await ask(h, "And by month?", call_id="second")
        await settle()
        await h.advance(B.ANSWERED_TAIL_WAIT_S + 0.1)
        await until(lambda: len(h.browser.of("turn_start")) == 2)
        engine.tail.set()
        await until(lambda: len(h.browser.of("turn_end")) == 2)
        await h.end()
    run(main())
    assert B.ANSWERED_TAIL_WAIT_S == 15.0


# ---------- 9. duplicate calls ----------
def test_a_duplicate_call_joins_the_running_turn(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        rid = await ask(h, call_id="one")
        h.upstream.calls("ask_hcg_analytics", {"question": QUESTION.lower() + "  "}, call_id="two")
        h.upstream.calls("ask_hcg_analytics", {"question": "something else"}, rid=rid, call_id="three")
        await until(lambda: engine.calls)
        await settle()
        engine.gate.set()
        await until(lambda: len(h.upstream.outputs()) == 3)
        await h.end()
        return h
    h = run(main())
    assert len(engine.calls) == 1 and len(h.browser.of("turn_start")) == 1
    assert {o["call_id"] for o in h.upstream.outputs()} == {"one", "two", "three"}
    assert all(o["spoken_to_user"] == SAID for o in h.upstream.outputs()) and h.upstream.says().count(SAID) == 1


# ---------- 10. the question guard ----------
def test_a_question_with_a_figure_the_user_did_not_say_is_replaced_by_their_words(user, db, sid, engine, caplog):
    async def main():
        h = await harness(user, db, sid).start()
        h.upstream.user_speaks("What was spend at KR last month?")
        h.upstream.calls("ask_hcg_analytics", {"question": "What was spend at KR in October 2026?"}, call_id="c")
        await until(lambda: engine.calls)
        await until(lambda: h.browser.of("turn_end"))
        await h.end()
    with caplog.at_level(logging.INFO):
        run(main())
    assert engine.calls[0]["query"] == "What was spend at KR last month?"
    assert "voice_live.question_rewritten" in caplog.text and "figures=1" in caplog.text
    assert "October" not in caplog.text


VENDORS_Q = "top 5 vendors by spend"


async def _after_small_talk(h):
    """The user's first turn, small talk answered, as in the live run (its words must never be
    taken for a later question)."""
    h.upstream.user_speaks("Hello there, how are you?")
    h.upstream.reply("Hello! I'm doing well, how can I help?")
    await until(lambda: h.browser.of("reply_end"))


@pytest.mark.parametrize("late_s", [0.03, 1.0])
def test_a_call_before_its_turns_transcript_waits_for_it(user, db, sid, engine, caplog, late_s):
    """The transcript of the call's own turn comes after the call, within the wait: the question
    is judged on it, and the model's question runs."""
    async def main():
        h = await harness(user, db, sid).start()
        await _after_small_talk(h)
        item = h.upstream.user_turn()
        h.upstream.calls("ask_hcg_analytics", {"question": VENDORS_Q}, call_id="q")
        await settle()
        await h.advance(late_s)
        assert not h.browser.of("turn_start")                           # still waiting for the transcript
        h.upstream.transcript(item, VENDORS_Q)
        await until(lambda: h.browser.of("turn_end"))
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert [m["question"] for m in h.browser.of("turn_start")] == [VENDORS_Q] == [c["query"] for c in engine.calls]
    assert "voice_live.question_rewritten" not in caplog.text and "voice_live.question_unheard" not in caplog.text
    assert late_s < L.USER_TRANSCRIPT_WAIT_S == 2.0


@pytest.mark.parametrize("late_s", [3.0, None])
def test_a_turn_whose_transcript_never_comes_in_time_is_asked_again_never_taken_from_before(
        user, db, sid, engine, caplog, late_s):
    """Past the wait, the model's question holds a figure nobody said, and the turn has no words to
    take instead: the model asks the user to say it again. Their earlier words are never the
    question, and a transcript that comes later changes nothing."""
    async def main():
        h = await harness(user, db, sid).start()
        await _after_small_talk(h)
        item = h.upstream.user_turn()
        h.upstream.calls("ask_hcg_analytics", {"question": VENDORS_Q}, call_id="q")
        await settle()
        await h.advance(L.USER_TRANSCRIPT_WAIT_S - 0.1)
        assert not h.upstream.outputs()                                 # still waiting
        await h.advance(0.1)
        await until(lambda: h.upstream.outputs(), "the call answered")
        h.upstream.reply(ASK_AGAIN_LINE)
        await until(lambda: len(h.browser.of("reply_end")) == 2)
        if late_s is not None:
            await h.advance(late_s - L.USER_TRANSCRIPT_WAIT_S)
            h.upstream.transcript(item, VENDORS_Q)
            await settle()
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert h.upstream.outputs() == [{"call_id": "q", "status": voice_live_session.NOT_HEARD}]
    assert h.upstream.of("response.create")[-1] == voice_live_session.ask_again()
    assert engine.calls == [] and not h.browser.of("turn_start")
    assert h.browser.of("assistant_transcript")[-1]["text"] == ASK_AGAIN_LINE
    assert "voice_live.question_unheard" in caplog.text and "voice_live.question_rewritten" not in caplog.text
    assert "Hello there" not in caplog.text and "question_unheard=1 " in caplog.text


def test_a_question_whose_turn_was_never_heard_runs_when_it_passes_the_checks(user, db, sid, engine):
    """No figure to check: the model's question runs without waiting for the transcript."""
    async def main():
        h = await harness(user, db, sid).start()
        await _after_small_talk(h)
        h.upstream.user_turn()
        h.upstream.calls("ask_hcg_analytics", {"question": "Which vendors had the highest spend?"}, call_id="q")
        await until(lambda: h.browser.of("turn_end"))
        await h.end()
        return h
    h = run(main())
    assert [c["query"] for c in engine.calls] == ["Which vendors had the highest spend?"]


def test_two_turns_back_to_back_are_each_judged_on_their_own_words(user, db, sid, engine, caplog):
    """Two user turns, then both calls, then both transcripts: each call waits for its own turn
    (followed back through previous_item_id), and the second is never judged on the first's words:
    its year, said only in the first turn, makes it the user's words of the second turn."""
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        up = h.upstream
        first, second = up.user_turn(), up.user_turn()
        up.calls("ask_hcg_analytics", {"question": "What was spend at KR in March 2025?"}, call_id="a", after=first)
        up.calls("ask_hcg_analytics", {"question": "What was spend at KR in April 2025?"}, call_id="b", after=second)
        await settle()
        assert not h.browser.of("turn_start")
        up.transcript(first, "What was spend at KR in March 2025?")
        await until(lambda: h.browser.of("turn_start"), "the first turn")
        await settle()
        assert len(h.browser.of("turn_start")) == 1                     # the second waits for its own words
        up.transcript(second, "And for April?")
        await until(lambda: len(h.browser.of("turn_start")) == 2, "the second turn")
        engine.gate.set()
        await until(lambda: len(h.browser.of("turn_end")) == 2)
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert [m["question"] for m in h.browser.of("turn_start")] == ["What was spend at KR in March 2025?",
                                                                   "And for April?"]
    assert "voice_live.question_rewritten" in caplog.text and "voice_live.question_unheard" not in caplog.text


def test_a_say_it_again_for_a_turn_the_user_spoke_over_is_never_said(user, db, sid, engine):
    """Turn A's call holds a figure and waits for A's transcript; the user speaks again (turn B);
    A's transcription fails; B's question runs. The model is never asked to have the user repeat
    A (it would ask while B is worked on): A's call is told it was cancelled, with no reply, and
    nothing at all is asked of the model while B runs."""
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        await _after_small_talk(h)
        up = h.upstream
        a = up.user_turn()
        rid = up.next_id()
        up.active = rid
        up.push({"type": "response.created", "response": {"id": rid, "status": "in_progress"}},
                *up.call_events(rid, "ask_hcg_analytics", {"question": "spend at KR in 2026"}, "a", after=a))
        await settle()
        b = up.user_turn()
        up.done(rid, status="cancelled")
        up.push({"type": "conversation.item.input_audio_transcription.failed", "item_id": a, "error": {"code": "x"}})
        up.transcript(b, QUESTION)
        await settle()
        up.calls("ask_hcg_analytics", {"question": QUESTION}, call_id="b", after=b)
        await until(lambda: h.browser.of("turn_start"), "B starts")
        for _ in range(8):
            await h.advance(0.5)
        creates_while_b_runs = list(up.of("response.create"))
        engine.gate.set()
        await until(lambda: SAID in up.says(), "B's summary said")
        await h.end()
        return h, creates_while_b_runs
    h, creates_while_b_runs = run(main())
    assert creates_while_b_runs == []
    assert [m["question"] for m in h.browser.of("turn_start")] == [QUESTION]
    assert h.upstream.outputs() == [{"call_id": "a", "status": "cancelled"},
                                    {"call_id": "b", "status": "answered", "spoken_to_user": SAID}]
    assert _asked_of_the_model(h.upstream) == []


def test_a_say_it_again_not_yet_said_goes_when_the_user_speaks_again(user, db, sid, engine):
    """The call's own transcript never came: the request to have the user say it again waits for
    the call's reply to end. The user speaks first: it is never made, its call told it was
    cancelled, and the user's new turn is answered as any."""
    async def main():
        h = await harness(user, db, sid).start()
        await _after_small_talk(h)
        up = h.upstream
        up.user_turn()
        rid = up.calls("ask_hcg_analytics", {"question": VENDORS_Q}, call_id="q", done=False)
        await settle()
        await h.advance(L.USER_TRANSCRIPT_WAIT_S)
        await until(lambda: h.conversation._queue, "the request queued behind the reply")
        assert not up.outputs()
        up.user_speaks("Never mind, thanks.")
        await until(lambda: up.outputs(), "the call told")
        up.done(rid)
        up.reply("You're welcome!")
        await until(lambda: len(h.browser.of("reply_end")) == 2)
        await h.end()
        return h
    h = run(main())
    assert h.upstream.outputs() == [{"call_id": "q", "status": "cancelled"}]
    assert not h.upstream.of("response.create") and engine.calls == []


@pytest.mark.parametrize("order", ["empty_first", "question_first"])
def test_a_call_without_a_question_beside_a_good_one_is_not_asked_again(user, db, sid, engine, order):
    """One reply calls twice: one call has no question, the other a good one. The good one runs, and
    the model is not asked to have the user repeat a question it is working on."""
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        up = h.upstream
        item = up.user_speaks(QUESTION)
        rid = up.next_id()
        up.active = rid
        calls = [up.call_events(rid, "ask_hcg_analytics", {}, "empty", after=item),
                 up.call_events(rid, "ask_hcg_analytics", {"question": QUESTION}, "good", after=item)]
        if order == "question_first":
            calls.reverse()
        up.push({"type": "response.created", "response": {"id": rid, "status": "in_progress"}}, *calls[0], *calls[1])
        up.done(rid)
        await until(lambda: h.browser.of("turn_start"), "the good call runs")
        await until(lambda: up.outputs(), "the empty call told")
        engine.gate.set()
        await until(lambda: SAID in up.says(), "the summary said")
        await h.end()
        return h
    h = run(main())
    assert h.upstream.outputs() == [{"call_id": "empty", "status": "cancelled"},
                                    {"call_id": "good", "status": "answered", "spoken_to_user": SAID}]
    assert _asked_of_the_model(h.upstream) == []
    assert [c["query"] for c in engine.calls] == [QUESTION]


# Live, 2026-12-01 run 1 (live_server_final_run1.log): the call came 0.514 s after the user's turn
# was committed and its transcript 0.542 s after; the bridge waited 0.5 s, then took the previous
# turn ("Hello there, how are you?") as the question.
LIVE_QUESTION = "What was formulary compliance at HCG KR Bangalore in August 2026?"
LIVE_HEARD = "What was formulary compliance of HCGKR Bangalore in August 2026?"
LIVE_LINE = "Let me check the formulary compliance for HCG KR Bangalore in August 2026."


def test_the_live_sequence_of_2026_12_01_analyses_the_question_asked(user, db, sid, engine, caplog):
    async def main():
        h = await harness(user, db, sid).start()
        up = h.upstream
        await _after_small_talk(h)
        item = up.user_turn()                                           # committed: t = 0
        rid = up.next_id()
        up.active = rid
        up.push({"type": "response.created", "response": {"id": rid, "status": "in_progress"}},
                {"type": "response.output_item.added", "response_id": rid,
                 "item": {"id": "msg_line", "type": "message", "role": "assistant"}},
                {"type": "conversation.item.created", "previous_item_id": item,
                 "item": {"id": "msg_line", "type": "message", "role": "assistant", "status": "incomplete"}},
                *[{"type": "response.audio_transcript.delta", "response_id": rid, "delta": word + " "}
                  for word in LIVE_LINE.split(" ")])
        await settle()
        await h.advance(0.325)
        call = up.call_events(rid, "ask_hcg_analytics", {"question": LIVE_QUESTION}, "call_live", after=item)
        up.push(*call[:2])                                              # the call's item: t = 0.325
        await settle()
        await h.advance(0.514 - 0.325)
        up.push(call[2])                                                # its arguments: t = 0.514
        await settle()
        await h.advance(0.028)
        up.transcript(item, LIVE_HEARD)                                 # the transcript: t = 0.542
        audio = base64.b64encode(b"\x01\x00" * (BYTES_PER_MS // 2) * 200).decode()
        up.push({"type": "response.audio.delta", "response_id": rid, "delta": audio},
                {"type": "response.audio.done", "response_id": rid},
                {"type": "response.audio_transcript.done", "response_id": rid, "transcript": LIVE_LINE})
        up.done(rid)
        await until(lambda: h.browser.of("turn_end"), "the turn")
        await until(lambda: SAID in h.upstream.says(), "the summary said")
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert [m["question"] for m in h.browser.of("turn_start")] == [LIVE_QUESTION] == [c["query"] for c in engine.calls]
    assert [content for role, content in saved(db, sid) if role == "user"] == [LIVE_QUESTION]
    assert "voice_live.question_rewritten" not in caplog.text and "voice_live.question_unheard" not in caplog.text
    # the line said a year and ran thirteen words: muted whole, and the call ran
    assert LIVE_LINE not in json.dumps(h.browser.messages)
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == ["Hello! I'm doing well, how can I help?", SAID]


# ---------- 11. stop and cancel ----------
@pytest.mark.parametrize("how", ["tool", "browser_cancel", "browser_stop"])
def test_stopping_an_unanswered_question_cancels_it(user, db, sid, engine, how):
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        await ask(h, call_id="q")
        await until(lambda: engine.calls)
        if how == "tool":
            h.upstream.user_speaks("Never mind")
            h.upstream.calls("stop_analysis", {}, call_id="s")
        elif how == "browser_cancel":
            h.browser.push({"type": "cancel", "turn": 1})
        else:
            h.browser.push({"type": "stop"})
        await until(lambda: QUESTION in engine.closed)
        await until(lambda: h.browser.of("turn_end"))
        await settle()
        engine.gate.set()
        await h.end()
        return h
    h = run(main())
    assert h.browser.of("turn_end") == [{"type": "turn_end", "turn": 1, "outcome": "stopped"}]
    assert {"call_id": "q", "status": "cancelled"} in h.upstream.outputs()
    assert SAID not in h.upstream.says()
    if how == "tool":
        assert {"call_id": "s", "status": "stopped", "spoken_to_user": L.STOPPED_LINE} in h.upstream.outputs()
    assert [r for r, _ in saved(db, sid)] == ["user"]                    # the question stays, no reply


def test_stopping_an_answered_question_only_silences_it_and_it_is_saved(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid).start()
        engine.tail, engine.hold_after = threading.Event(), "answer"
        await ask(h, call_id="q")
        await until(lambda: any(m["event"]["type"] == "answer" for m in h.browser.of("turn_event")))
        h.browser.push({"type": "stop"})
        await settle()
        engine.tail.set()
        await until(lambda: h.browser.of("turn_end"))
        await h.end()
        return h
    h = run(main())
    assert h.browser.of("turn_end") == [{"type": "turn_end", "turn": 1, "outcome": "done"}]
    assert SAID not in h.upstream.says()
    assert [r for r, _ in saved(db, sid)] == ["user", "assistant"]


# ---------- 12. interruption ----------
def test_a_barge_in_jumps_the_queue_clears_the_audio_and_truncates_what_was_heard(user, db):
    async def main():
        h = await harness(user, db, browser=FakeBrowser(idle=False)).start()
        h.upstream.reply("Here is a long story about nothing in particular.", audio_ms=1000)
        await until(lambda: h.browser.of("reply_end"))
        h.upstream.reply("And another one, also long.", audio_ms=1000)
        await until(lambda: len(h.browser.of("reply_end")) == 2)
        h.upstream.push({"type": "input_audio_buffer.speech_started"})
        await until(lambda: h.browser.of("user_speaking"))
        h.browser.push({"type": "played", "replies": [{"reply": 1, "ms": 640}, {"reply": 2, "ms": 0}]})
        await until(lambda: len(h.upstream.of("conversation.item.truncate")) == 2)
        await h.end()
        return h
    h = run(main())
    assert h.upstream.of("conversation.item.truncate") == [
        {"type": "conversation.item.truncate", "item_id": "item_resp_1", "content_index": 0, "audio_end_ms": 640},
        {"type": "conversation.item.truncate", "item_id": "item_resp_2", "content_index": 0, "audio_end_ms": 0}]
    assert h.conversation._counts["interruptions"] == 1


def test_user_speaking_is_sent_before_any_audio_waiting(user, db):
    async def main():
        h = await harness(user, db).start()
        conv = h.conversation
        for _ in range(3):
            conv._to_stream(1, B._AUDIO, b"\x00\x00" * 10)
        conv._on_speech_started({})
        assert conv._control[0] == json.dumps({"type": "user_speaking"}) and not conv._stream
        assert conv._audio_bytes == 0
        await h.end()
    run(main())


class SlowBrowser(FakeBrowser):
    """A browser on a link slower than real time: its audio frames wait until `go` is set."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.go: asyncio.Event = None

    async def send_bytes(self, data):
        await self.go.wait()
        await super().send_bytes(data)


def test_a_replys_markers_never_overtake_its_audio(user, db):
    async def main():
        browser = SlowBrowser()
        browser.go = asyncio.Event()
        h = await harness(user, db, browser=browser).start()
        h.upstream.user_speaks("Tell me a story")
        h.upstream.reply("Once upon a time.", audio_ms=400)
        h.upstream.reply("The end.", audio_ms=400)
        await settle(0.1)
        assert not h.browser.of("reply_audio_done")                     # behind reply 1's audio, still waiting
        browser.go.set()
        await until(lambda: len(h.browser.of("reply_end")) == 2)
        await h.end()
        return h
    h = run(main())
    kinds = _frame_kinds(h.browser.frames, h.browser.frames.index(h.browser.of("reply_start")[0]))
    # each reply at one instant of the clock: held for a call until it ends, its caption then first
    reply = ["assistant_transcript:{n}", "audio", "audio", "reply_audio_done:{n}", "reply_end:{n}"]
    assert kinds == (["reply_start:1"] + [k.format(n=1) for k in reply] + ["reply_start:2"]
                     + [k.format(n=2) for k in reply] + ["ended:"])


def test_a_barge_in_withdraws_a_reply_the_browser_never_had(user, db):
    async def main():
        browser = SlowBrowser(idle=False)
        browser.go = asyncio.Event()
        h = await harness(user, db, browser=browser).start()
        h.upstream.user_speaks("Tell me a story")
        h.upstream.reply("Once upon a time.", audio_ms=400)
        h.upstream.reply("The end.", audio_ms=400)
        await settle(0.1)
        h.upstream.push({"type": "input_audio_buffer.speech_started"})
        await settle()
        browser.go.set()
        await until(lambda: h.browser.of("user_speaking"))
        h.browser.push({"type": "played", "replies": [{"reply": 1, "ms": 0}]})
        await until(lambda: len(h.upstream.of("conversation.item.truncate")) == 2)
        await h.end()
        return h
    h = run(main())
    kinds = _frame_kinds(h.browser.frames, h.browser.frames.index(h.browser.of("reply_start")[0]))
    # reply 1 (released whole at its end, its caption first) had its first audio frame on its way;
    # then user_speaking jumps the rest; reply 2 never starts
    assert kinds == ["reply_start:1", "assistant_transcript:1", "audio", "user_speaking:", "reply_audio_done:1",
                     "reply_end:1", "ended:"]
    assert [(t["item_id"], t["audio_end_ms"]) for t in h.upstream.of("conversation.item.truncate")] == [
        ("item_resp_2", 0), ("item_resp_1", 0)]


def test_a_reply_of_ours_created_as_the_user_speaks_never_plays_and_is_said_again(user, db, sid, engine):
    """Our response.create crossed the user's speech_started: Voice Live's interruption missed it.
    None of it plays (not its tail either, after they stop), Voice Live keeps none of it, and it is
    said again after the user's turn, its tool output not sent twice."""
    async def main():
        h = await harness(user, db, sid, upstream=FakeVoiceLive(speak=False)).start()
        await ask(h, call_id="q")
        await until(lambda: SAID in h.upstream.says(), "the summary said")
        metadata = h.upstream.of("response.create")[-1]["response"]["metadata"]
        before = len(h.browser.audio)
        up = h.upstream
        audio = __import__("base64").b64encode(b"\x01\x00" * (BYTES_PER_MS // 2) * 1000).decode()
        up.push({"type": "input_audio_buffer.speech_started"})
        rid = up.next_id()
        up.push({"type": "response.created", "response": {"id": rid, "metadata": metadata}},
                {"type": "response.output_item.added", "response_id": rid, "item": {"id": "item_x", "type": "message"}},
                {"type": "response.audio_transcript.delta", "response_id": rid, "delta": SAID},
                {"type": "response.audio.delta", "response_id": rid, "delta": audio},
                {"type": "input_audio_buffer.speech_stopped"}, {"type": "input_audio_buffer.committed"},
                {"type": "conversation.item.input_audio_transcription.completed", "transcript": "Hmm."},
                {"type": "response.audio.delta", "response_id": rid, "delta": audio},
                {"type": "response.audio.done", "response_id": rid},
                {"type": "response.audio_transcript.done", "response_id": rid, "transcript": SAID})
        up.done(rid)
        await settle()
        heard = len(h.browser.audio) - before
        await h.advance(B.AWAIT_REPLY_SETTLE_S + 0.1)                    # the user's turn had no reply
        await until(lambda: h.upstream.says().count(SAID) == 2, "said again")
        await h.end()
        return h, heard
    h, heard = run(main())
    assert heard == 0
    assert len(h.upstream.of("response.cancel")) == 1
    assert h.upstream.of("conversation.item.truncate") == [
        {"type": "conversation.item.truncate", "item_id": "item_x", "content_index": 0, "audio_end_ms": 0}]
    assert h.upstream.outputs() == [{"call_id": "q", "status": "answered", "spoken_to_user": SAID}]


# ---------- 13. when the bridge may speak ----------
# Said while a question runs, and the model's answer to it, which plays.
WHILE_IT_RUNS = ("How long will it take?", "Not long, it will be with you shortly.")


async def _small_talk_while_it_runs(h, engine, audio_ms=None):
    """The question is passed on with no words; while it runs the user says something else and the
    model answers in a line of its own, which plays (reply 1); then the answer is let through."""
    engine.gate = threading.Event()
    await ask(h, call_id="q")
    await until(lambda: h.browser.of("turn_start"))
    said, line = WHILE_IT_RUNS
    h.upstream.user_speaks(said)
    h.upstream.reply(line, audio_ms=audio_ms)
    await until(lambda: h.browser.of("reply_start"))
    engine.gate.set()


def test_the_result_waits_for_the_users_turn_and_for_playback(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid, browser=FakeBrowser(session_id=sid, idle=False)).start()
        await _small_talk_while_it_runs(h, engine)
        await until(lambda: h.browser.of("turn_end"))
        await settle()
        assert SAID not in h.upstream.says()                              # the model's line is still playing
        # the user starts another turn: nothing is said until it has its reply
        h.upstream.push({"type": "input_audio_buffer.speech_started"}, {"type": "input_audio_buffer.speech_stopped"})
        await settle()
        h.browser.push({"type": "playback_idle", "reply": 1})
        await settle()
        assert SAID not in h.upstream.says()                              # speech_stopped is not the moment
        h.upstream.push({"type": "input_audio_buffer.committed"})
        await settle()
        rid = h.upstream.reply("Sure.", done=False)
        await settle()
        assert SAID not in h.upstream.says()                              # its reply is under way
        h.upstream.done(rid)
        await until(lambda: len(h.browser.of("reply_end")) == 2)
        h.browser.push({"type": "playback_idle", "reply": 2})
        await until(lambda: SAID in h.upstream.says())
        await h.end()
    run(main())


def test_a_browser_that_never_reports_idle_is_waited_for_at_most_the_grace(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid, browser=FakeBrowser(session_id=sid, idle=False)).start()
        await _small_talk_while_it_runs(h, engine)
        await until(lambda: h.browser.of("turn_end"))
        await settle()
        assert SAID not in h.upstream.says()                              # the model's line may still play
        await h.advance(B.PLAYBACK_LEAD_S + 0.2 + B.PLAYBACK_IDLE_GRACE_S + 0.1)
        await until(lambda: SAID in h.upstream.says())
        await h.end()
    run(main())


def test_a_create_refused_for_an_active_response_is_said_again(user, db):
    async def main():
        h = await harness(user, db, upstream=FakeVoiceLive(speak=False)).start()
        h.upstream.calls("repeat_last_answer", {}, call_id="r")
        await until(lambda: h.upstream.says() == [L.NOTHING_TO_REPEAT])
        h.upstream.push({"type": "error", "error": {"code": "conversation_already_has_active_response"}})
        await until(lambda: h.upstream.says() == [L.NOTHING_TO_REPEAT] * 2)
        await h.end()
        return h
    h = run(main())
    assert len(h.upstream.outputs()) == 1                                # the output is sent once


def test_a_result_is_said_however_long_it_waited(user, db, sid, engine):
    """A result never expires: one that waits a long time behind the browser's playback is still
    said once it may be."""
    async def main():
        h = await harness(user, db, sid, browser=FakeBrowser(session_id=sid, idle=False)).start()
        await _small_talk_while_it_runs(h, engine, audio_ms=40000)
        await until(lambda: h.browser.of("turn_end"))
        await h.advance(30)
        assert SAID not in h.upstream.says()                              # the model's long line still plays
        h.browser.push({"type": "playback_idle", "reply": 1})
        await until(lambda: SAID in h.upstream.says())
        await h.end()
    run(main())


# ---------- 14. what Voice Live said ----------
@pytest.mark.parametrize("mutate, logged, corrected", [
    (None, None, False),
    (lambda t: t.replace("Spend at", "Spending at"), "voice_live.spoken_wording_differs", False),
    # a figure left out: the check of the transcript afterwards finds it
    (lambda t: t.replace(" in March twenty twenty-five", ""), "voice_live.spoken_mismatch", True),
    # a figure changed: held back before a word of it plays, then said again
    (lambda t: t.replace("five six lakh", "five lakh"), "voice_live.unverified_figure", True),
])
def test_what_voice_live_said_is_compared_with_the_text(user, db, sid, engine, caplog, mutate, logged, corrected):
    async def main():
        h = await harness(user, db, sid, upstream=FakeVoiceLive(mutate=mutate)).start()
        await ask(h, call_id="q")
        await until(lambda: SAID in h.upstream.says())
        await settle(0.1)
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    correction = f"{L.CORRECTION_LEAD} {SAID}"
    assert (correction in h.upstream.says()) is corrected and h.upstream.says().count(correction) <= 1
    if logged:
        assert logged in caplog.text
    if corrected:
        assert "lakh" not in caplog.text and "March" not in caplog.text


# ---------- 15. a figure the model says of its own ----------
def test_a_figure_the_model_says_of_its_own_is_never_played(user, db, sid, engine, caplog):
    """Muted, and the bridge looks the question up itself, once a user turn: a second figure of the
    model's in the same turn looks nothing more up and says nothing of the bridge's."""
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        h.upstream.user_speaks("How are we doing?")
        h.upstream.reply("Revenue was four point five crore rupees last month.")
        await until(lambda: engine.calls, "the bridge's lookup")
        assert h.upstream.says() == []                                   # the lookup alone, no line before it
        # a second one in the same user turn: no second lookup
        h.upstream.reply("It was twelve percent up.")
        await until(lambda: h.conversation._counts["unverified"] == 2, "the second figure found")
        await settle()
        assert h.upstream.says() == [] and len(h.browser.of("turn_start")) == 1
        engine.gate.set()
        await until(lambda: SAID in h.upstream.says(), "the summary said")
        await until(lambda: h.browser.of("reply_end") and h.browser.of("assistant_transcript"))
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    played = [m for m in h.browser.messages if m["type"] in ("reply_start", "assistant_transcript")]
    assert not any("five crore" in json.dumps(m) or "twelve" in json.dumps(m) for m in played)
    assert not h.upstream.of("response.cancel")                         # muted and left to finish: a call may follow
    assert [c["query"] for c in engine.calls] == ["How are we doing?"]
    assert "voice_live.unverified_figure" in caplog.text and "five crore" not in caplog.text
    assert "voice_live.looked_up conv=" in caplog.text and "reason=figure" in caplog.text
    # the only audio that played is the result
    assert h.upstream.says() == [SAID] and len(h.browser.of("reply_start")) == 1


def test_a_muted_figure_the_user_spoke_over_is_not_looked_up(user, db, caplog):
    """Small talk said a figure and was muted; the user spoke before it ended: their new turn is
    answered as any, and no lookup is forced for the old one."""
    async def main():
        h = await harness(user, db).start()
        h.upstream.user_speaks("How are we doing?")
        rid = h.upstream.reply("Revenue was four point five crore rupees last month.", done=False)
        await until(lambda: h.conversation._counts["unverified"] == 1, "the figure found")
        h.upstream.user_speaks("Actually, never mind.")
        h.upstream.done(rid)
        h.upstream.reply("No problem!")
        await until(lambda: h.browser.of("reply_end") and h.browser.of("assistant_transcript"))
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert not h.upstream.of("response.create") and h.upstream.says() == []
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == ["No problem!"]


def test_after_a_muted_figure_nothing_is_said_before_the_result(user, db, sid, engine):
    """Small talk that says a figure is muted and the bridge looks the question up, with the user's
    words: nothing is said before the result (no "let me check that properly" of the bridge's), and
    the model is asked for no reply (after its own line it makes none: round-5 live probe)."""
    async def main():
        h = await harness(user, db, sid).start()
        h.upstream.user_speaks("How is KR doing?")
        h.upstream.reply("KR did forty three lakh in sales last month.")
        await until(lambda: SAID in h.upstream.says(), "the summary said")
        await until(lambda: h.browser.of("reply_end") and h.browser.of("assistant_transcript"))
        await h.end()
        return h
    h = run(main())
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [SAID]
    assert h.upstream.says() == [SAID] and [c["query"] for c in engine.calls] == ["How is KR doing?"]
    assert not any("tool_choice" in e["response"] for e in h.upstream.of("response.create"))
    assert not any("forty three" in json.dumps(m) for m in h.browser.messages)


# ---------- 15b. a lookup the model promised and did not make ----------
# Live, round 4 run 2 (live_result_round4_run2.json): the user's turn committed at 15.592 s, the
# model's line and response.done (completed, one message item, no call) at 16.584 s, the turn's
# transcript at 17.025 s; nothing more came, and the user heard the line and then silence.
NO_CALL_LINE = "Sure, checking HCG KR Bangalore's compliance now."


def test_a_line_that_promises_a_lookup_and_calls_nothing_has_the_bridge_look_it_up(user, db, sid, engine, caplog):
    """The round-4 blocker, as recorded: the bridge looks the question up itself with the user's
    own words of that turn (its transcript came after the reply ended: the lookup waits for it),
    never the small talk before it. The line is never heard (muted whole: it promised a lookup and
    called nothing); nothing of the bridge's is said before the result, and the model is asked for
    nothing."""
    async def main():
        h = await harness(user, db, sid).start()
        await _after_small_talk(h)
        up = h.upstream
        item = up.user_turn()                                           # committed: t = 0
        await settle()
        await h.advance(0.992)
        up.reply(NO_CALL_LINE)                                          # the line, then response.done
        await until(lambda: h.conversation._counts["unverified"] == 1, "the line muted")
        await h.advance(0.441)
        assert not h.browser.of("turn_start")                           # waiting for that turn's words
        up.transcript(item, LIVE_HEARD)                                 # t = 1.433
        await until(lambda: SAID in up.says(), "the summary said")
        await until(lambda: len(h.browser.of("reply_end")) == 2)
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert [m["question"] for m in h.browser.of("turn_start")] == [LIVE_HEARD] == [c["query"] for c in engine.calls]
    assert [content for role, content in saved(db, sid) if role == "user"] == [LIVE_HEARD]
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == ["Hello! I'm doing well, how can I help?", SAID]
    assert len(h.browser.of("reply_start")) == 2 and not h.browser.of("playback_stop")
    assert "voice_live.unverified_figure" in caplog.text and "reason=promise " in caplog.text
    assert h.upstream.says() == [SAID] and h.upstream.outputs() == []
    assert not any("tool_choice" in e["response"] for e in h.upstream.of("response.create"))
    assert "voice_live.looked_up conv=" in caplog.text and "reason=promised" in caplog.text
    assert "looked_up=1 " in caplog.text and NO_CALL_LINE not in caplog.text


@pytest.mark.parametrize("said, line", [
    ("Hello there, how are you?", "Hello! I am doing well, thank you. How can I assist you today?"),
    ("Okay, thanks, that's enough.", "You're welcome! Feel free to reach out anytime if you need more assistance."),
    ("What was formulary compliance at KR?", "Sure, let me check: which month do you mean?"),
    ("Thanks, that's all for now.", "You're welcome! I'll see you next time."),
    ("Okay bye.", "Goodbye! I'll see you later."),
    ("Can you tell me about KR?", "Let me get this straight: you want KR's figures."),
    ("Which month is the default?", "Which month do you mean? Let me know and I'll check."),
    ("Hi, are you there?", "Yes, I'm here. I'm getting you loud and clear."),
    ("Thank you so much.", "You're welcome! Just ask and I'll look it up."),
    ("Thanks a lot.", "No problem, I'll check it whenever you are ready."),
    ("Can you help me?", "Let me see what I can do for you."),
])
def test_small_talk_or_a_clarifying_question_with_no_call_looks_nothing_up(user, db, sid, engine, caplog, said, line):
    async def main():
        h = await harness(user, db, sid).start()
        h.upstream.user_speaks(said)
        h.upstream.reply(line)
        await until(lambda: h.browser.of("reply_end"))
        await h.advance(L.USER_TRANSCRIPT_WAIT_S + 0.5)
        await settle()
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert engine.calls == [] and not h.browser.of("turn_start") and h.upstream.says() == []
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [line]
    assert "voice_live.looked_up" not in caplog.text and "looked_up=0 " in caplog.text


@pytest.mark.parametrize("status", ["cancelled", "completed"])
def test_a_promise_the_user_spoke_over_looks_nothing_up(user, db, sid, engine, caplog, status):
    """The user speaks over the model's line (held, unheard): nothing is looked up for the turn they
    moved on from (whether Voice Live ends the reply cancelled or completed), and their new turn is
    answered as any."""
    async def main():
        h = await harness(user, db, sid).start()
        up = h.upstream
        up.user_speaks(LIVE_HEARD)
        rid = up.reply(NO_CALL_LINE, done=False)
        await settle()
        assert not h.browser.of("reply_start")                          # held while a call may follow
        up.user_speaks("Actually, never mind.")
        up.done(rid, status=status)
        up.reply("No problem!")
        await until(lambda: [m["text"] for m in h.browser.of("assistant_transcript")][-1:] == ["No problem!"])
        await h.advance(L.USER_TRANSCRIPT_WAIT_S + 0.5)
        await settle()
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert engine.calls == [] and not h.browser.of("turn_start") and h.upstream.says() == []
    assert "voice_live.looked_up" not in caplog.text


def test_a_promise_made_while_an_analysis_runs_is_heard_and_looks_nothing_up(user, db, sid, engine, caplog):
    """The user says something else while their question is analysed and the model answers that
    it is getting it, with no call: it means the analysis under way, which runs on and is said;
    the side remark is never analysed and nothing is cancelled. The line that came with the call is
    never heard; the answer to the side remark is (no lookup follows it to stand in for it)."""
    progress = "Just a moment, I'm getting that for you."

    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        up = h.upstream
        up.user_speaks(QUESTION)
        up.line_then_call("Sure, let me pull that up.", "ask_hcg_analytics", {"question": QUESTION}, call_id="q")
        await until(lambda: engine.calls, "the analysis")
        up.user_speaks("How long will it take?")
        up.reply(progress)
        await until(lambda: h.browser.of("assistant_transcript"), "the progress line heard")
        await h.advance(L.USER_TRANSCRIPT_WAIT_S + 0.5)
        await settle()
        engine.gate.set()
        await until(lambda: SAID in h.upstream.says(), "the summary said")
        await until(lambda: h.browser.of("turn_end"), "the turn ended")
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert L.promises_lookup(progress)
    assert [m["text"] for m in h.browser.of("assistant_transcript")] == [progress, SAID]
    assert h.conversation._counts["unverified"] == 1                    # the line with the call only
    assert [c["query"] for c in engine.calls] == [QUESTION] and len(h.browser.of("turn_start")) == 1
    assert [m["outcome"] for m in h.browser.of("turn_end")] == ["done"]
    assert h.upstream.outputs() == [{"call_id": "q", "status": "answered", "spoken_to_user": SAID}]
    assert "voice_live.looked_up" not in caplog.text and "looked_up=0 " in caplog.text


def test_a_lookup_waiting_for_its_words_is_dropped_once_the_user_moves_on(user, db, sid, engine, caplog):
    """The bridge's lookup waits for its turn's transcript, and the user speaks again before it
    comes ("Hello? Are you there?" into the silence): the earlier turn is never analysed, nor its
    answer said, once its words arrive."""
    async def main():
        h = await harness(user, db, sid).start()
        await _after_small_talk(h)
        up = h.upstream
        item = up.user_turn()
        up.reply(NO_CALL_LINE)
        await until(lambda: h.conversation._counts["unverified"] == 1, "the line muted")
        again = up.user_turn()                                          # the round moves on
        up.transcript(item, LIVE_HEARD)
        up.transcript(again, "Hello? Are you there?")
        up.reply("Yes, I'm here!")
        await until(lambda: len(h.browser.of("reply_end")) == 2, "the reply to the new turn")
        await h.advance(L.USER_TRANSCRIPT_WAIT_S + 0.5)
        await settle()
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert engine.calls == [] and not h.browser.of("turn_start")
    assert h.upstream.says() == [] and h.upstream.outputs() == []
    assert "voice_live.lookup_dropped conv=" in caplog.text and "looked_up=1 " in caplog.text


@pytest.mark.parametrize("how", ["never", "failed"])
def test_a_promise_whose_turn_was_never_heard_asks_for_the_question(user, db, sid, engine, caplog, how):
    """The turn's words never come (or their transcription failed): the bridge has nothing to look
    up, never the earlier small talk, and no call to tell; the model makes no reply after its own
    line (round-5 live probe), so the user hears MISSING_QUESTION, once."""
    async def main():
        h = await harness(user, db, sid).start()
        await _after_small_talk(h)
        item = h.upstream.user_turn()
        h.upstream.reply(NO_CALL_LINE)
        await until(lambda: h.conversation._counts["unverified"] == 1, "the line muted")
        if how == "failed":
            h.upstream.push({"type": "conversation.item.input_audio_transcription.failed", "item_id": item})
        else:
            await h.advance(L.USER_TRANSCRIPT_WAIT_S - 0.1)
            await settle()
            assert h.upstream.says() == []                               # still waiting for the words
            await h.advance(0.2)
        await until(lambda: L.MISSING_QUESTION in h.upstream.says(), "asked for the question")
        await until(lambda: len(h.browser.of("reply_end")) == 2)
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert engine.calls == [] and not h.browser.of("turn_start")
    assert h.upstream.says() == [L.MISSING_QUESTION] and h.upstream.outputs() == []
    assert not any("tool_choice" in e["response"] for e in h.upstream.of("response.create"))
    assert "voice_live.question_unheard" in caplog.text and "question_unheard=1 " in caplog.text


@pytest.mark.parametrize("when", ["while_waiting_for_the_words", "after_the_lookup_began"])
def test_a_late_call_of_the_models_joins_the_bridges_lookup(user, db, sid, engine, when):
    """The model's own call for the same user turn comes after the bridge took the lookup on: one
    analysis, whose result answers the model's call too."""
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        up = h.upstream
        item = up.user_turn()
        up.reply(NO_CALL_LINE)
        await until(lambda: h.conversation._counts["unverified"] == 1, "the line muted")
        if when == "after_the_lookup_began":
            up.transcript(item, LIVE_HEARD)
            await until(lambda: engine.calls, "the bridge's lookup")
            up.calls("ask_hcg_analytics", {"question": LIVE_QUESTION}, call_id="late", after=item)
        else:
            up.calls("ask_hcg_analytics", {"question": LIVE_QUESTION}, call_id="late", after=item)
            await settle()
            up.transcript(item, LIVE_HEARD)
            await until(lambda: engine.calls, "the lookup")
        await settle()
        engine.gate.set()
        await until(lambda: SAID in up.says(), "the summary said")
        await h.end()
        return h
    h = run(main())
    assert [c["query"] for c in engine.calls] == [LIVE_HEARD] and len(h.browser.of("turn_start")) == 1
    assert h.upstream.outputs() == [{"call_id": "late", "status": "answered", "spoken_to_user": SAID}]


def test_a_call_announced_and_never_made_is_looked_up(user, db, sid, engine, caplog):
    """The reply announced its call (its function_call item) and ended without the call's
    arguments: whatever its line said, the bridge looks the question up."""
    async def main():
        h = await harness(user, db, sid).start()
        up = h.upstream
        item = up.user_speaks(QUESTION)
        rid = up.reply("Sure, I can help with that.", done=False)
        up.push(up.call_events(rid, "ask_hcg_analytics", {"question": QUESTION}, "never", after=item)[0])
        up.done(rid)
        await until(lambda: SAID in up.says(), "the summary said")
        await h.end()
        return h
    with caplog.at_level(logging.INFO):
        h = run(main())
    assert not L.promises_lookup("Sure, I can help with that.")
    assert [c["query"] for c in engine.calls] == [QUESTION] and h.upstream.outputs() == []
    assert "reason=promised" in caplog.text


# ---------- 16. repeat ----------
def test_repeat_says_the_last_answer_word_for_word(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid).start()
        await ask(h, call_id="q")
        await until(lambda: SAID in h.upstream.says())
        await until(lambda: len(h.browser.of("reply_end")) == 1)
        h.upstream.user_speaks("Say that again?")
        h.upstream.calls("repeat_last_answer", {}, call_id="r")
        await until(lambda: h.upstream.says().count(SAID) == 2)
        await h.end()
        return h
    h = run(main())
    assert {"call_id": "r", "status": "answered", "spoken_to_user": SAID} in h.upstream.outputs()


# ---------- 17. the ends of a conversation ----------
def test_idle_ends_it_but_not_while_a_turn_runs(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        await ask(h, call_id="q")
        await until(lambda: engine.calls)
        await h.advance(CFG.idle_s + 1)
        assert not h.task.done()
        engine.gate.set()
        await until(lambda: h.browser.of("turn_end"))
        await until(lambda: SAID in h.upstream.says())
        await until(lambda: len(h.browser.of("reply_end")) == len(h.upstream.says()))
        await h.advance(CFG.idle_s + 1)
        await asyncio.wait_for(h.task, 5)
        return h
    h = run(main())
    assert h.browser.of("ended") == [{"type": "ended", "reason": "idle"}] and h.browser.closed_with == 1000


def test_max_length_ends_it(user, db):
    async def main():
        h = await harness(user, db, cfg=dataclasses.replace(CFG, idle_s=600, max_s=60)).start()
        h.upstream.user_speaks("Hello")
        await h.advance(61)
        await asyncio.wait_for(h.task, 5)
        return h
    assert run(main()).browser.of("ended") == [{"type": "ended", "reason": "max_length"}]


@pytest.mark.parametrize("how, reason, code", [("browser", None, None), ("upstream", "upstream", 1011)])
def test_a_drop_detaches_the_turn_and_its_reply_is_saved(user, db, sid, engine, how, reason, code):
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        await ask(h, call_id="q")
        await until(lambda: engine.calls)
        h.browser.drop() if how == "browser" else h.upstream.drop()
        await asyncio.wait_for(h.task, 5)
        engine.gate.set()
        await until(lambda: len(saved(db, sid)) == 2, "the reply saved")
        return h
    h = run(main())
    assert h.browser.of("ended") == ([{"type": "ended", "reason": reason}] if reason else [])
    assert h.browser.closed_with == code and h.upstream.closed
    assert saved(db, sid)[1][1]["text"] == ANSWER_TEXT


def test_a_slow_link_ends_it(user, db, monkeypatch):
    monkeypatch.setattr(B, "MAX_OUTBOX_AUDIO_BYTES", 100)

    async def main():
        h = await harness(user, db).start()
        h.conversation._to_stream(1, B._AUDIO, b"\x00" * 200)
        h.browser.push({"type": "playback_idle", "reply": 0})
        await asyncio.wait_for(h.task, 5)
        return h
    assert run(main()).browser.of("ended") == [{"type": "ended", "reason": "slow_link"}]


def test_end_cancels_an_unanswered_turn(user, db, sid, engine):
    async def main():
        h = await harness(user, db, sid).start()
        engine.gate = threading.Event()
        await ask(h, call_id="q")
        await until(lambda: engine.calls)
        await h.end()
        await until(lambda: QUESTION in engine.closed)
        engine.gate.set()
        return h
    run(main())
    assert [r for r, _ in saved(db, sid)] == ["user"]


def test_a_newer_conversation_replaces_this_one(user, db):
    async def main():
        h = await harness(user, db).start()
        h.conversation.request_end(B.REPLACED)
        await asyncio.wait_for(h.task, 5)
        return h
    h = run(main())
    assert h.browser.of("ended") == [{"type": "ended", "reason": "replaced"}] and h.browser.closed_with == 4409


# ---------- 18. the log ----------
def test_the_close_log_has_totals_and_nothing_said(user, db, sid, engine, caplog):
    async def main():
        h = await harness(user, db, sid).start()
        h.browser.push(b"\x10\x00" * 1600)
        await ask(h, call_id="q")
        await until(lambda: SAID in h.upstream.says())
        await until(lambda: len(h.browser.of("reply_end")) == 1)
        await h.end()
        return h
    with caplog.at_level(logging.DEBUG):
        h = run(main())
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("voice_live.conversation ")]
    assert f"conv={h.conversation.id} user={user.id} session_ids={sid} model=microsoft-realtime-flash-1" in line
    assert "end=user" in line and "turns=1 cancelled=0 busy=0" in line
    assert "text_in=" in line and "audio_out=" in line and "user_audio_min=0.00" in line
    for secret in ("Spend", "lakh", "4.56", "HCG KR", "test-key-not-real", QUESTION):
        assert secret not in caplog.text.replace("ai.turn", ""), secret
    assert "voice_live.turn conv=" in caplog.text and "source=summary" in caplog.text
