# tests/test_turn_runner.py — a chat turn run on its own thread (chat_service.TurnRunner).
#
# The voice assistant's caller is a connection that can drop mid-turn, and the typed chat's
# stream route loses the reply when that happens: the turn runs on the request and its
# session, and both go when the client does. The runner runs the same turn on a thread with
# its own session: a reader that leaves only stops the delivery, the reply is still saved,
# and only cancel() stops the turn, saved the way a stopped stream is saved today. Offline:
# the engine is a scripted generator, and deep mode's models are fakes.
from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import re
import threading
import time
import types

import pytest
from sqlalchemy.orm import Session, sessionmaker

from app.ai.deep import capability, engine as deep_engine, llm, tools
from app.core import database
from app.core.seed import _ensure_seed_admin
from app.models import ChatMessage, User
from app.services import chat_service
from tests.conftest import ADMIN_EMAIL

_SECRET = "duckdb: SELECT * FROM fact_secret_table WHERE key='abc'"
_REF = re.compile(r"\(ref [0-9a-f]{8}\)$")
_FIG = {"data": [{"type": "bar", "x": ["KR"], "y": [1]}], "layout": {"title": "A"}}
_TABLE = {"title": "by hospital", "columns": [{"key": "hospital", "label": "hospital", "kind": "text"}],
          "rows": [{"hospital": "HCG KR"}]}
_ANSWER = {"type": "answer", "text": "KR spent the most.", "verified": "canonical",
           "options": ["Break this down by doctor"], "scope": "formulary by hospital"}
# A whole turn as the fast engine sends it: progress, a query, the streamed answer, then the
# answer with its chart, table and follow-ups.
_SCRIPT = [
    {"type": "step", "text": "Understanding your question"},
    {"type": "sql", "purpose": "spend by hospital", "sql": "SELECT 1", "rows": 1, "error": None},
    {"type": "step", "text": "Thinking it through"},
    {"type": "answer_delta", "text": "KR spent "},
    {"type": "answer_delta", "text": "the most."},
    _ANSWER,
    {"type": "chart", "plotly": _FIG},
    {"type": "table", "table": _TABLE, "note": "top 1"},
    {"type": "followups", "options": ["Compare with last month"]},
    {"type": "done"},
]
_WAIT = 10  # seconds; a test that waits this long has failed


class _TrackedSession(Session):
    """Records which thread opened it and whether it was closed."""
    opened: list = []

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.thread = threading.get_ident()
        self.closed = False
        _TrackedSession.opened.append(self)

    def close(self):
        self.closed = True
        super().close()


@pytest.fixture()
def factory(db_session_factory):
    _TrackedSession.opened = []
    f = sessionmaker(autocommit=False, autoflush=False, bind=db_session_factory.kw["bind"],
                     class_=_TrackedSession)
    db = f()
    try:
        _ensure_seed_admin(db)
    finally:
        db.close()
    _TrackedSession.opened = []
    return f


def _new_session(factory) -> int:
    db = factory()
    try:
        admin = db.query(User).filter(User.email == ADMIN_EMAIL).first()
        return chat_service.create_session(db, admin).id
    finally:
        db.close()


def _admin(db) -> User:
    return db.query(User).filter(User.email == ADMIN_EMAIL).first()


def _stored(factory, sid):
    db = factory()
    try:
        return [(m.role, json.loads(m.content) if m.role == "assistant" else m.content)
                for m in db.query(ChatMessage).filter(ChatMessage.session_id == sid)
                .order_by(ChatMessage.id).all()]
    finally:
        db.close()


def _engine(monkeypatch, body):
    """The fast engine, replaced by `body(query)`, a generator of events."""
    def _answer(query, history=None):
        yield from body(query)
    monkeypatch.setattr("app.ai.orchestrator.answer", _answer)


def _scripted(monkeypatch, script=_SCRIPT):
    _engine(monkeypatch, lambda query: iter(copy.deepcopy(script)))


async def _read(runner, until=None):
    """Every event the runner hands over, or up to and including the first `until(ev)`."""
    got = []
    async with contextlib.aclosing(runner.events()) as events:
        async for ev in events:
            got.append(ev)
            if until and until(ev):
                break
    return got


def _start(factory, sid, query="q", **kw):
    db = factory()
    try:
        return chat_service.start_turn(sid, _admin(db), query, session_factory=factory, **kw)
    finally:
        db.close()


def _without_ids(events):
    """The events with the database's own ids and times taken out, which differ per session."""
    out = copy.deepcopy(events)
    for ev in out:
        for key in ("message", "assistant_message"):
            if key in ev:
                ev[key].pop("id"), ev[key].pop("created_at")
    return out


# ── the same events as the stream route ───────────────────────────────────────
def test_the_runner_sends_the_stream_routes_events_in_the_same_order_and_shape(factory, monkeypatch):
    _scripted(monkeypatch)
    sid_stream, sid_runner = _new_session(factory), _new_session(factory)
    db = factory()
    try:
        streamed = list(chat_service.stream_message_events(db, sid_stream, "q"))
    finally:
        db.close()

    runner = _start(factory, sid_runner)
    got = asyncio.run(_read(runner))
    assert runner.wait(_WAIT)
    assert _without_ids(got) == _without_ids(streamed)
    assert [e["type"] for e in got][0] == "user_message" and got[-1]["type"] == "persisted"
    # the same reply is saved
    assert _stored(factory, sid_runner) == _stored(factory, sid_stream)
    assert runner.message_id == got[-1]["assistant_message"]["id"]


def test_the_runner_opens_and_closes_its_own_session_on_its_own_thread(factory, monkeypatch):
    _scripted(monkeypatch)
    sid = _new_session(factory)
    _TrackedSession.opened = []
    runner = _start(factory, sid)
    asyncio.run(_read(runner))
    assert runner.wait(_WAIT)
    turn = [s for s in _TrackedSession.opened if s.thread == runner._thread.ident]
    assert len(turn) == 1 and turn[0].closed


def test_the_session_factory_dependency_is_the_apps_own():
    assert database.get_session_factory() is database.SessionLocal


# ── a reader that leaves ──────────────────────────────────────────────────────
def test_the_reply_is_saved_after_the_reader_leaves_and_the_requests_session_closes(factory, monkeypatch):
    model_call = threading.Event()

    def body(query):
        yield {"type": "step", "text": "Understanding your question"}
        model_call.wait(_WAIT)   # the reader goes while the model is still answering
        yield from copy.deepcopy(_SCRIPT[1:])
    _engine(monkeypatch, body)
    sid = _new_session(factory)

    request_db = factory()                      # what get_db hands the route
    runner = chat_service.start_turn(sid, _admin(request_db), "q", source="voice",
                                     session_factory=factory)
    got = asyncio.run(_read(runner, until=lambda ev: ev["type"] == "step"))
    request_db.close()                          # the request is over
    model_call.set()

    assert runner.wait(_WAIT) and not runner.cancelled
    assert [e["type"] for e in got] == ["user_message", "step"]
    stored = _stored(factory, sid)
    assert [role for role, _ in stored] == ["user", "assistant"]
    reply = stored[-1][1]
    assert reply["kind"] == "answer" and reply["text"] == _ANSWER["text"]
    assert reply["verified"] == "canonical" and reply["charts"] == [_FIG]
    assert reply["table"]["rows"] == _TABLE["rows"] and reply["options"] == ["Compare with last month"]
    assert runner.message_id is not None


def test_a_turn_nobody_reads_never_blocks_and_saves_the_whole_reply(factory, monkeypatch, caplog):
    monkeypatch.setattr(chat_service, "TURN_QUEUE_MAX", 2)
    monkeypatch.setattr(chat_service, "TURN_READER_WAIT_S", 0.05)
    words = [f"w{i} " for i in range(40)]
    _scripted(monkeypatch, [{"type": "answer_delta", "text": w} for w in words]
              + [{**_ANSWER, "text": "".join(words)}, {"type": "done"}])
    sid = _new_session(factory)
    with caplog.at_level("WARNING", logger="app.services.chat_service"):
        runner = _start(factory, sid)
        assert runner.wait(_WAIT)
    assert _stored(factory, sid)[-1][1]["text"] == "".join(words)
    assert any("chat.turn_reader_stalled" in r.getMessage() for r in caplog.records)
    # a reader that turns up late gets what was queued, then the end, not a hang
    late = asyncio.run(_read(runner))
    assert len(late) <= 2


def test_a_turn_has_one_reader(factory, monkeypatch):
    _scripted(monkeypatch)
    runner = _start(factory, _new_session(factory))

    async def two_readers():
        first = runner.events()
        await first.__anext__()
        with pytest.raises(RuntimeError):
            await runner.events().__anext__()
        await first.aclose()
    asyncio.run(two_readers())
    assert runner.wait(_WAIT)


# ── cancel ────────────────────────────────────────────────────────────────────
def _two_rounds(state, model_call):
    """A turn whose second tool round starts only once `model_call` is set."""
    def body(query):
        try:
            yield {"type": "step", "text": "Understanding your question"}
            yield {"type": "sql", "purpose": "round 1", "sql": "SELECT 1", "rows": 1, "error": None}
            model_call.wait(_WAIT)
            yield {"type": "step", "text": "Thinking it through"}   # round 2 starts here
            state["round_2_ran"] = True
            yield {"type": "sql", "purpose": "round 2", "sql": "SELECT 2", "rows": 1, "error": None}
            yield copy.deepcopy(_ANSWER)
            yield {"type": "done"}
        finally:
            state["closed"] = True
    return body


def test_cancel_stops_the_turn_between_rounds_and_saves_it_like_a_stop(factory, monkeypatch):
    state, model_call = {}, threading.Event()
    _engine(monkeypatch, _two_rounds(state, model_call))
    sid = _new_session(factory)
    runner = _start(factory, sid)

    async def read_then_cancel():
        got = []
        async with contextlib.aclosing(runner.events()) as events:
            async for ev in events:
                got.append(ev)
                if ev["type"] == "sql":
                    runner.cancel()          # pressed while round 2's model call is out
                    model_call.set()
        return got
    got = asyncio.run(read_then_cancel())

    assert runner.wait(_WAIT) and runner.cancelled and runner.message_id is None
    assert [e["type"] for e in got] == ["user_message", "step", "sql"]
    assert state == {"closed": True}             # round 2 never ran; the engine was closed
    cancelled = _stored(factory, sid)

    # Today's Stop: the stream route's client goes, and its generator is closed where it is.
    state2, model_call2 = {}, threading.Event()
    _engine(monkeypatch, _two_rounds(state2, model_call2))
    sid2 = _new_session(factory)
    db = factory()
    try:
        stream = chat_service.stream_message_events(db, sid2, "q")
        for ev in stream:
            if ev["type"] == "sql":
                break
        model_call2.set()
        stream.close()
    finally:
        db.close()
    assert cancelled == _stored(factory, sid2) == [("user", "q")]
    assert state2 == state


def test_cancel_reaches_deep_modes_workers(factory, monkeypatch):
    seen = {}

    def deep_answer(query, history=None):
        yield {"type": "step", "text": "Framing the question"}
        seen["flag"] = deep_engine.TURN_STOP.get()
        yield {"type": "step", "text": "Investigating 1 lines of enquiry"}
        yield copy.deepcopy(_ANSWER)
        yield {"type": "done"}
    monkeypatch.setattr(deep_engine, "answer", deep_answer)
    runner = _start(factory, _new_session(factory), mode="deep")
    asyncio.run(_read(runner))
    assert runner.wait(_WAIT)
    assert seen["flag"] is runner._stop and not seen["flag"].is_set()
    runner.cancel()
    assert seen["flag"].is_set()


def _deep_to_the_workers(monkeypatch, chat):
    """Deep mode with every model and warehouse call faked, as far as its first wave of
    workers (the same fakes as tests/test_ai_deep_fixes.py's _drive)."""
    from app.ai import resolve as _resolve
    monkeypatch.setattr(llm, "has_key", lambda: True)
    monkeypatch.setattr(llm, "client", lambda: object())
    monkeypatch.setattr(llm, "ask_json", lambda cl, system, user, schema_hint, temperature=0.0, role="plan":
                        {"sub_questions": [{"id": "q1", "question": "spend", "why": "direct"}]}
                        if role == "plan" else {})
    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(deep_engine.warehouse, "item_footprint", lambda name: {})
    for name in ("vocabulary", "grain_notes", "joinability"):
        monkeypatch.setattr(capability, name, lambda *a, **k: [])
    monkeypatch.setattr(capability, "brief", lambda *a, **k: "SCHEMA")
    monkeypatch.setattr(capability, "ontology_context", lambda *a, **k: "")
    monkeypatch.setattr(capability, "profile", lambda *a, **k: {"tables": [], "tables_with_time": []})
    monkeypatch.setattr(capability, "schema", lambda: {})
    monkeypatch.setattr(capability, "kpi_for", lambda q: "")
    monkeypatch.setattr(_resolve, "brief", lambda q: "")
    monkeypatch.setattr(_resolve, "resolve", lambda q, limit=8: {
        "entities": [], "families": [], "lookalikes": [], "cities": [], "city_hospitals": {},
        "measures": [], "grains": [], "qualifiers": []})
    monkeypatch.setattr(tools, "find_value", lambda v: {"found_in": []})
    monkeypatch.setattr(tools, "kpi_keys", lambda: ["near-expiry"])
    monkeypatch.setattr(tools, "kpi_entry", lambda k: {})


def _first_wave(query="what was our spend?"):
    """Runs deep mode until its first wave of workers has reported, and returns that step."""
    gen = deep_engine.answer(query, None, None)
    try:
        for ev in gen:
            if ev.get("type") == "step" and ev["text"].startswith("Ruled out"):
                return ev
    finally:
        gen.close()


@pytest.mark.parametrize("stopped", [False, True])
def test_a_deep_worker_checks_the_stop_flag_before_each_tool_round(monkeypatch, stopped):
    calls = []

    def chat(cl, **kw):
        calls.append(kw)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content="", tool_calls=None))])
    _deep_to_the_workers(monkeypatch, chat)
    flag = threading.Event()
    if stopped:
        flag.set()
    token = deep_engine.TURN_STOP.set(flag)
    try:
        ruled_out = _first_wave()
    finally:
        deep_engine.TURN_STOP.reset(token)
    assert ruled_out is not None
    # running, the worker spends its tool rounds; stopped, it never starts one
    assert len(calls) == (0 if stopped else deep_engine.MAX_TOOL_STEPS)


# ── two at once ───────────────────────────────────────────────────────────────
def test_two_turns_at_once_keep_their_own_events_replies_and_stop_flags(factory, monkeypatch):
    both_running = threading.Barrier(2, timeout=_WAIT)
    flags = {}

    def body(query):
        yield {"type": "step", "text": f"{query}: understanding"}
        flags[query] = deep_engine.TURN_STOP.get()
        both_running.wait()                     # the two turns are now inside the engine together
        for i in range(20):
            yield {"type": "answer_delta", "text": f"{query}:{i} "}
        yield {**copy.deepcopy(_ANSWER), "text": f"answer for {query}"}
        yield {"type": "done"}
    _engine(monkeypatch, body)
    sid_a, sid_b = _new_session(factory), _new_session(factory)
    a, b = _start(factory, sid_a, "alpha"), _start(factory, sid_b, "beta")

    async def both():
        return await asyncio.gather(_read(a), _read(b))
    got_a, got_b = asyncio.run(both())
    assert a.wait(_WAIT) and b.wait(_WAIT)
    for query, got, other in (("alpha", got_a, "beta"), ("beta", got_b, "alpha")):
        text = json.dumps(got)
        assert query in text and other not in text
        assert [e["text"] for e in got if e["type"] == "answer_delta"] == [f"{query}:{i} " for i in range(20)]
    assert _stored(factory, sid_a)[-1][1]["text"] == "answer for alpha"
    assert _stored(factory, sid_b)[-1][1]["text"] == "answer for beta"
    assert flags["alpha"] is a._stop and flags["beta"] is b._stop
    a.cancel()
    assert flags["alpha"].is_set() and not flags["beta"].is_set()


# ── failures ──────────────────────────────────────────────────────────────────
def _raising(monkeypatch, *events):
    def body(query):
        yield {"type": "step", "text": "Thinking it through"}
        yield from copy.deepcopy(list(events))
        raise RuntimeError(_SECRET)
    _engine(monkeypatch, body)


def test_an_engine_exception_before_the_answer_follows_the_error_protocol(factory, monkeypatch, caplog):
    _raising(monkeypatch)
    sid = _new_session(factory)
    with caplog.at_level("ERROR", logger="app.services.chat_service"):
        runner = _start(factory, sid, source="voice")
        got = asyncio.run(_read(runner))
    assert runner.wait(_WAIT)
    errors = [e for e in got if e["type"] == "error"]
    assert len(errors) == 1 and "partial" not in errors[0] and _REF.search(errors[0]["text"])
    assert errors[0]["text"].startswith("Sorry — something went wrong answering that.")
    assert _SECRET not in json.dumps(got) and got[-1]["type"] == "persisted"
    saved = _stored(factory, sid)[-1][1]
    assert saved["kind"] == "error" and saved["verified"] is None and saved["text"] == errors[0]["text"]
    ref = _REF.search(errors[0]["text"]).group(0)[5:-1]
    logged = [r for r in caplog.records if ref in r.getMessage()]
    assert logged and logged[0].exc_info and "route=voice" in logged[0].getMessage()


def test_an_engine_exception_after_the_answer_keeps_the_answer(factory, monkeypatch):
    _raising(monkeypatch, _ANSWER, {"type": "chart", "plotly": _FIG})
    sid = _new_session(factory)
    runner = _start(factory, sid)
    got = asyncio.run(_read(runner))
    assert runner.wait(_WAIT)
    errors = [e for e in got if e["type"] == "error"]
    assert len(errors) == 1 and errors[0]["partial"] is True and _REF.search(errors[0]["text"])
    saved = _stored(factory, sid)[-1][1]
    assert saved["kind"] == "answer" and saved["text"] == _ANSWER["text"]
    assert saved["verified"] == "canonical" and saved["charts"] == [_FIG]
    assert saved["notice"] == errors[0]["text"]


@pytest.mark.parametrize("answered", [False, True])
def test_a_failure_outside_the_engine_ends_the_turn_with_the_protocols_error(factory, monkeypatch, caplog, answered):
    _scripted(monkeypatch, [_ANSWER, {"type": "done"}] if answered else [{"type": "step", "text": "x"}])

    def broken_save(db, sid, reply):
        raise RuntimeError(_SECRET)
    monkeypatch.setattr(chat_service, "_save_reply", broken_save)
    with caplog.at_level("ERROR", logger="app.services.chat_service"):
        runner = _start(factory, _new_session(factory))
        got = asyncio.run(_read(runner))
    assert runner.wait(_WAIT) and runner.message_id is None
    last = got[-1]
    assert last["type"] == "error" and _REF.search(last["text"]) and _SECRET not in json.dumps(got)
    if answered:
        assert last["partial"] is True and last["text"].startswith("Part of this answer")
    else:
        assert "partial" not in last and last["text"].startswith("Sorry — something went wrong")
    ref = _REF.search(last["text"]).group(0)[5:-1]
    logged = [r for r in caplog.records if ref in r.getMessage()]
    assert logged and logged[0].exc_info and _SECRET in str(logged[0].exc_info[1])
    # the runner's own session is closed even so
    assert all(s.closed for s in _TrackedSession.opened if s.thread == runner._thread.ident)


def test_a_session_deleted_before_the_turn_starts_is_an_error_not_a_hang(factory, monkeypatch):
    _scripted(monkeypatch)
    runner = _start(factory, 999_999)
    got = asyncio.run(_read(runner))
    assert runner.wait(_WAIT)
    assert got == [{"type": "error", "text": "Chat session not found"}]


# ── a cleanup that fails ──────────────────────────────────────────────────────
@pytest.mark.parametrize("broken", ["engine_close", "db_close"])
def test_a_cleanup_that_raises_still_finishes_the_turn(factory, monkeypatch, caplog, broken):
    # One finally ran every cleanup step in a row: when closing the engine raised, the session
    # was never closed, the turn never finished, and its reader and wait() blocked for ever.
    started = threading.Event()

    def events(db, session_id, query, **kw):
        try:
            while True:
                started.set()
                yield {"type": "step", "text": "x"}
                time.sleep(0.01)
        finally:
            if broken == "engine_close":
                raise RuntimeError(_SECRET)
    monkeypatch.setattr(chat_service, "stream_message_events", events)
    closes = _TrackedSession.close

    def close_then_raise(self):
        closes(self)
        raise RuntimeError(_SECRET)

    with caplog.at_level("ERROR", logger="app.services.chat_service"):
        runner = _start(factory, _new_session(factory))
        assert started.wait(_WAIT)
        if broken == "db_close":    # only now: the test's own sessions close as usual
            monkeypatch.setattr(_TrackedSession, "close", close_then_raise)
        runner.cancel()
        assert runner.wait(_WAIT) and runner.done
        asyncio.run(_read(runner))                    # the reader ends, it does not hang
    assert any(r.exc_info and _SECRET in str(r.exc_info[1]) for r in caplog.records)
    turn = [s for s in _TrackedSession.opened if s.thread == runner._thread.ident]
    assert len(turn) == 1 and turn[0].closed


# ── a question asked out loud ─────────────────────────────────────────────────
def _recording(monkeypatch):
    calls = []

    def _answer(query, history=None, **kw):
        calls.append(kw)
        yield from copy.deepcopy(_SCRIPT)

    monkeypatch.setattr("app.ai.orchestrator.answer", _answer)
    return calls


@pytest.mark.parametrize("voice, passed", [(True, {"voice": True}), (False, {})])
def test_voice_is_passed_to_the_fast_engine_only_on_a_voice_turn(factory, monkeypatch, voice, passed):
    calls = _recording(monkeypatch)
    runner = _start(factory, _new_session(factory), voice=voice)
    asyncio.run(_read(runner))
    assert runner.wait(_WAIT) and runner.voice is voice
    assert calls == [passed]


def test_deep_mode_never_gets_the_voice_keyword():
    seen = []
    deep = types.SimpleNamespace(answer=lambda query, history, **kw: seen.append(kw) or iter(()))
    list(chat_service._answer_events(deep, "q", [], {"page": "formulary"}, voice=True))
    assert seen == [{"context": {"page": "formulary"}}]
