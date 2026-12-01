# tests/test_orchestrator_voice.py — the spoken summary the analysis model writes on a voice turn
# (orchestrator.answer(..., voice=True)): a typed turn is sent exactly the messages and tools it
# always was (PRESENT_TOOL, no extra system line), makes no extra call and its answer event has no
# new key; a voice turn adds VOICE_SUMMARY_SYSTEM and PRESENT_TOOL_VOICE, and its answer carries the
# accepted present()'s `voice_summary` as written, never a bounced one's and never one written
# before the writing round. A summary that is empty or over a limit is written once more, alone
# (_VoiceSummaryRetry), while the answer, charts and table go out without waiting for it:
# visuals_done carries the corrected one when it is better; one that still fails, a retry past
# VOICE_SUMMARY_RETRY_S, one that fails or a turn stopped meanwhile leaves the first, for the
# rescue or the code reading.
# Offline: the model is the scripted fake of tests/test_orchestrator_fixes.py.
from __future__ import annotations

import json
import logging
import threading
import time
from types import SimpleNamespace as NS

import pytest

from app.ai import orchestrator as orch
from app.ai import voice_summary
from tests.test_orchestrator_fixes import _KEYTRUDA_SQL, FakeClient, _final, offline  # noqa: F401

SQL = ("run_sql", {"sql": _KEYTRUDA_SQL, "purpose": "monthly sales"})
PROSE = "Keytruda sold ₹9.68 Cr in Dec-2025 and ₹7.92 Cr in May-2026."
SPOKEN = "Keytruda sold ₹9.68 Cr in Dec-2025 and ₹7.92 Cr in May-2026."


def _rounds(spoken=SPOKEN):
    return [("", [SQL]), (PROSE, [("present", {"voice_summary": spoken})])]


def _tools(call):
    return [t["function"]["name"] for t in call[1]["tools"]], next(
        t for t in call[1]["tools"] if t["function"]["name"] == "present")


def test_a_typed_turn_gets_exactly_the_typed_tools_messages_and_event(offline):
    c = offline(FakeClient(rounds=_rounds()))
    final = _final(list(orch.answer("sales trend of keytruda", None)))
    for call in c.of("round"):
        names, present = _tools(call)
        assert present == orch.PRESENT_TOOL and "voice_summary" not in str(present)
        assert all(m["content"] != orch.VOICE_SUMMARY_SYSTEM for m in call[1]["messages"])
    assert set(final) == {"type", "text", "verified", "options", "scope"}
    assert sorted(kind for kind, *_rest in c.calls) == ["audit", "followups", "round", "round"]   # no retry


def test_a_voice_turn_asks_for_the_summary_and_passes_the_accepted_one_on_as_written(offline):
    c = offline(FakeClient(rounds=_rounds()))
    final = _final(list(orch.answer("sales trend of keytruda", None, voice=True)))
    for call in c.of("round"):
        _names, present = _tools(call)
        assert present == orch.PRESENT_TOOL_VOICE != orch.PRESENT_TOOL
        messages = call[1]["messages"]
        at = [m["content"] for m in messages].index(orch.VOICE_SUMMARY_SYSTEM)
        assert messages[at]["role"] == "system" and messages[at + 1]["role"] == "user"
    assert final["voice_summary"] == SPOKEN and final["text"] == PROSE
    assert not c.of("summary")                                  # within the limits: never written again


def test_the_typed_tool_is_untouched_and_the_voice_field_says_the_limits():
    assert "voice_summary" not in orch.PRESENT_TOOL["function"]["parameters"]["properties"]
    field = orch.PRESENT_TOOL_VOICE["function"]["parameters"]["properties"]["voice_summary"]
    assert field["type"] == "string" and field["description"] == orch.VOICE_SUMMARY_FIELD
    for limit in (orch.VOICE_TARGET_WORDS, orch.VOICE_MAX_WORDS, orch.VOICE_MAX_FIGURES):
        assert str(limit) in orch.VOICE_SUMMARY_FIELD
    assert (orch.VOICE_TARGET_WORDS, orch.VOICE_MAX_WORDS, orch.VOICE_MAX_FIGURES, orch.VOICE_MAX_SENTENCES) == \
        (25, 35, 3, 2)
    assert "about 25 words and never more than 35" in orch.VOICE_SUMMARY_FIELD
    assert "At most 3 figures" in orch.VOICE_SUMMARY_FIELD


def test_the_voice_rules_say_to_choose_and_count_the_figures_and_to_always_fill_the_summary():
    """Round 5, live: 5 of 10 summaries broke a limit (four figures in 3, too long in 1) or were never
    written (1)."""
    rules = orch.VOICE_SUMMARY_RULES
    assert orch.VOICE_SUMMARY_FIELD == "VOICE ONLY. Always fill it. What is said aloud for this answer. " + rules
    assert "(a figure is an amount, a percentage or a count; a month or year is not one)" in rules
    assert "first choose the figures that matter most to the question, never more than 3, and leave every " \
           "other figure out, however many your answer gives; when the answer is simple, say one or two." in rules
    assert "Count the figures and the words before you finish." in rules
    # the retry is given the same rules, and asked for the summary alone
    assert orch.VOICE_SUMMARY_RETRY_SYSTEM.endswith("The rules: " + rules)
    assert '{"voice_summary": "..."}' in orch.VOICE_SUMMARY_RETRY_SYSTEM
    assert (orch.VOICE_SUMMARY_RETRY_S, orch.VOICE_SUMMARY_RETRY_MAX_TOKENS) == (4.0, 200)


def test_a_bounced_answers_summary_is_never_passed_on(offline):
    offline(FakeClient(
        rounds=[("", [SQL]),
                ("Keytruda's sales are only available as a 6-month total.",
                 [("present", {"voice_summary": "Only a six-month total exists."})]),
                (PROSE, [("present", {})])],
        audits=[{"ok": False, "issue": "DODGES", "fix": "use the monthly rows"}, {"ok": True}]))
    final = _final(list(orch.answer("sales trend of keytruda", None, voice=True)))
    assert final["text"] == PROSE and final["voice_summary"] is None


def test_a_summary_written_before_the_writing_round_is_dropped(offline):
    offline(FakeClient(rounds=[("", [SQL]), ("", [("present", {"voice_summary": SPOKEN})])], writes=[PROSE]))
    final = _final(list(orch.answer("sales trend of keytruda", None, voice=True)))
    assert final["text"] == PROSE and final["voice_summary"] is None


@pytest.mark.parametrize("written", [None, 42, ["a"]])
def test_a_summary_that_is_not_a_string_is_none(offline, written):
    offline(FakeClient(rounds=_rounds(written)))
    assert _final(list(orch.answer("sales trend of keytruda", None, voice=True)))["voice_summary"] is None


# ---------- the corrected retry of the summary alone ----------
# Four months of Keytruda's sales, so an answer can give four figures.
FOUR_ROWS = [{"period": "2025-12", "revenue": 96_800_000.0}, {"period": "2026-01", "revenue": 81_000_000.0},
             {"period": "2026-02", "revenue": 75_000_000.0}, {"period": "2026-05", "revenue": 79_200_000.0}]
PROSE4 = "Keytruda sold ₹9.68 Cr in Dec-2025, ₹8.10 Cr in Jan-2026, ₹7.50 Cr in Feb-2026 and ₹7.92 Cr in May-2026."
FOUR = PROSE4                                                     # every figure: one too many
THREE = "Keytruda sold ₹9.68 Cr in Dec-2025, ₹8.10 Cr in Jan-2026 and ₹7.92 Cr in May-2026."
RESCUABLE = ("Keytruda sold ₹9.68 Cr in Dec-2025 and ₹7.92 Cr in May-2026. In between it sold ₹8.10 Cr and "
             "₹7.50 Cr.")


@pytest.fixture()
def four_months(offline, monkeypatch):
    from app.ai import warehouse

    def run_sql(sql, *a, **k):
        return {"sql": sql, "columns": ["period", "revenue"], "rows": FOUR_ROWS, "row_count": 4, "truncated": False}
    monkeypatch.setattr(warehouse, "run_sql", run_sql)
    return offline


def _voice():
    return list(orch.answer("sales trend of keytruda", None, voice=True))


def _marker(events):
    return next(e for e in events if e["type"] == "visuals_done")


def _timed(events):
    """Each event's type with the seconds since the turn started when it came, the first of each."""
    started, at = time.monotonic(), {}
    for ev in events:
        at.setdefault(ev["type"], time.monotonic() - started)
    return at


@pytest.fixture()
def stop_flag():
    """The turn's stop flag, as chat_service.TurnRunner sets it on the thread that runs the turn."""
    from app.ai.deep import engine as deep_engine
    flag = threading.Event()
    token = deep_engine.TURN_STOP.set(flag)
    yield flag
    deep_engine.TURN_STOP.reset(token)


def _with(draft):
    """The rounds of a four-figure answer whose present() writes `draft` as its summary."""
    return [("", [SQL]), (PROSE4, [("present", {} if draft is None else {"voice_summary": draft})])]


def test_a_summary_with_four_figures_is_written_again_and_the_corrected_three_carried(four_months, caplog):
    c = four_months(FakeClient(rounds=_with(FOUR), summaries=[THREE]))
    with caplog.at_level(logging.INFO):
        events = _voice()
    final, marker = _final(events), _marker(events)
    assert final["text"] == PROSE4 and final["voice_summary"] == FOUR   # the answer goes out with the first
    assert marker["voice_summary"] == THREE                            # the marker carries the corrected one
    (kind, kw, start, _end), = c.of("summary")
    assert kw["model"] == orch.AZURE_DEPLOYMENT and kw["timeout"] == orch.VOICE_SUMMARY_RETRY_S
    assert kw["max_tokens"] == orch.VOICE_SUMMARY_RETRY_MAX_TOKENS and kw["response_format"] == {"type": "json_object"}
    assert kw["messages"][0] == {"role": "system", "content": orch.VOICE_SUMMARY_RETRY_SYSTEM}
    assert json.loads(kw["messages"][1]["content"]) == {
        "answer": PROSE4, "summary": FOUR, "problem": voice_summary.RETRY_PROBLEMS["too_many_figures"]}
    assert "tools" not in kw and len(kw["messages"]) == 2      # the summary alone: nothing of the analysis again
    assert start >= c.of("audit")[0][3]                         # for the final, audited answer
    assert "ai.voice_summary_retry reason=too_many_figures outcome=used secs=" in caplog.text
    assert "Keytruda" not in caplog.text and "9.68" not in caplog.text
    assert voice_summary.from_analysis(marker["voice_summary"], final["text"]) is not None


def test_an_empty_summary_is_written_again(four_months):
    c = four_months(FakeClient(rounds=_with(None), summaries=[THREE]))
    events = _voice()
    assert _final(events)["voice_summary"] is None and _marker(events)["voice_summary"] == THREE
    assert json.loads(c.of("summary")[0][1]["messages"][1]["content"])["summary"] == ""


@pytest.mark.parametrize("draft, retried, said", [
    (FOUR, FOUR, False),               # still four: the first stays, and nothing of it is said
    (FOUR, None, False),               # no summary in the reply
    (RESCUABLE, FOUR, True),           # the first stays, and its first sentence is said
    (RESCUABLE, RESCUABLE, True),      # no better
])
def test_a_retry_that_is_no_better_leaves_the_first_summary_for_the_rescue_or_the_code_reading(
        four_months, caplog, draft, retried, said):
    c = four_months(FakeClient(rounds=_with(draft), summaries=[retried] if retried else []))
    with caplog.at_level(logging.INFO):
        events = _voice()
    final = _final(events)
    assert final["voice_summary"] == draft and len(c.of("summary")) == 1
    assert _marker(events) == {"type": "visuals_done"} and "outcome=kept" in caplog.text
    assert (voice_summary.from_analysis(final["voice_summary"], final["text"]) is not None) is said


def test_a_retry_past_its_time_limit_is_not_waited_for(four_months, monkeypatch, caplog):
    monkeypatch.setattr(orch, "VOICE_SUMMARY_RETRY_S", 0.05)
    delay = 0.5
    c = four_months(FakeClient(rounds=_with(FOUR), summaries=[THREE], summary_delay=delay))
    with caplog.at_level(logging.INFO):
        started = time.monotonic()
        events = _voice()
        waited = time.monotonic() - started
    assert _final(events)["voice_summary"] == FOUR and _marker(events) == {"type": "visuals_done"}
    assert "outcome=timed_out" in caplog.text and waited < delay
    deadline = time.monotonic() + 5 * delay                    # the call itself ends, its result dropped
    while not c.of("summary") and time.monotonic() < deadline:
        time.sleep(0.01)
    assert c.of("summary")[0][1]["timeout"] == 0.05


def test_a_retry_that_fails_leaves_the_first_summary(four_months, monkeypatch, caplog):
    def broken(*a, **k):
        raise RuntimeError("Azure said no: Keytruda")
    monkeypatch.setattr(orch, "_rewrite_voice_summary", broken)
    four_months(FakeClient(rounds=_with(FOUR)))
    with caplog.at_level(logging.INFO):
        events = _voice()
    assert _final(events)["voice_summary"] == FOUR and _marker(events) == {"type": "visuals_done"}
    assert "outcome=failed" in caplog.text and "Azure said no" not in caplog.text


def test_the_answer_its_charts_and_table_never_wait_for_the_retry(four_months):
    """The retry runs while the answer, its charts and its table go out: a voice turn's answer and
    table come as soon as a typed turn's, and only the marker, where the voice starts, waits."""
    delay = 1.0
    four_months(FakeClient(rounds=_with(FOUR)))
    typed = _timed(orch.answer("sales trend of keytruda", None))
    c = four_months(FakeClient(rounds=_with(FOUR), summaries=[THREE], summary_delay=delay))
    voiced = _timed(orch.answer("sales trend of keytruda", None, voice=True))
    assert len(c.of("summary")) == 1
    assert voiced["answer"] - typed["answer"] < delay / 4 and voiced["table"] - typed["table"] < delay / 4
    assert voiced["visuals_done"] - voiced["answer"] >= delay * 0.9


def test_a_turn_stopped_during_the_retry_is_let_go_at_once(four_months, stop_flag, caplog):
    """A new question or Stop sets the turn's stop flag: the wait ends within a check, not at
    VOICE_SUMMARY_RETRY_S, so the bridge never keeps the turn as a zombie that long."""
    delay, stop_after = 2.0, 0.2
    four_months(FakeClient(rounds=_with(FOUR), summaries=[THREE], summary_delay=delay))
    threading.Timer(stop_after, stop_flag.set).start()
    with caplog.at_level(logging.INFO):
        started = time.monotonic()
        events = _voice()
        waited = time.monotonic() - started
    assert waited < stop_after + 5 * orch.VOICE_SUMMARY_STOP_CHECK_S < delay < orch.VOICE_SUMMARY_RETRY_S
    assert _final(events)["voice_summary"] == FOUR and _marker(events) == {"type": "visuals_done"}
    assert "ai.voice_summary_retry reason=too_many_figures outcome=cancelled secs=" in caplog.text


def test_a_turn_already_stopped_never_makes_the_retry(four_months, stop_flag, caplog):
    stop_flag.set()
    c = four_months(FakeClient(rounds=_with(FOUR), summaries=[THREE]))
    with caplog.at_level(logging.INFO):
        events = _voice()
    assert not c.of("summary") and _marker(events) == {"type": "visuals_done"}
    assert "outcome=cancelled" in caplog.text


def test_the_retry_is_one_attempt_never_retried_on_a_transient_error(monkeypatch):
    calls = []

    class RateLimited(Exception):
        status_code = 429

    def create(**kw):
        calls.append(kw)
        raise RateLimited()
    client = NS(chat=NS(completions=NS(create=create)))
    with pytest.raises(RateLimited):
        orch._rewrite_voice_summary(client, PROSE4, FOUR, "too many", None)
    assert len(calls) == 1


def test_a_voice_turn_streams_what_a_typed_one_does_but_the_summary(four_months):
    """The retry changes nothing but the spoken summary: the voice turn's events, without it, are the
    typed turn's, byte for byte."""
    four_months(FakeClient(rounds=_with(FOUR)))
    typed = list(orch.answer("sales trend of keytruda", None))
    four_months(FakeClient(rounds=_with(FOUR), summaries=[THREE]))
    voiced = _voice()
    assert _marker(voiced)["voice_summary"] == THREE
    without = [{k: v for k, v in ev.items() if k != "voice_summary"} for ev in voiced]
    assert json.dumps(without, ensure_ascii=False) == json.dumps(typed, ensure_ascii=False)
