# tests/test_voice_summary.py — the spoken summary of a long answer in a voice turn
# (app/ai/voice_summary.py), written with number slots: when a call is made, the request (JSON
# mode: the figures chosen, then the summary), the pool and its time budget, the prompt and its
# examples, every check a reply must pass (hard and soft) and the reason each failure gives, the
# first-sentence rescue, the second call and which verdict is said, the live answer shapes of
# 2026-11-28 and 2026-11-29 (each spoken, each swap of its slots rejected), and that the log never
# holds the question, the answer, the reply, a correction, a slot id, a figure or a name. The
# model is always a fake: no network (the hard call deadline is tested against a local socket
# server that stalls). Names and figures are made up; real hospital names (HCG KR Bangalore is
# HC05, HCG DR HC06) appear with made-up figures only.
from __future__ import annotations

import importlib.util
import inspect
import json
import logging
import re
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest

from app.ai import deadline_http, hospitals, orchestrator
from app.ai import speech as S
from app.ai import voice_attribution as A
from app.ai import voice_slots as V
from app.ai import voice_summary as VS

# The read of the largest answer here (slots and reading, from cold) must stay under this: a
# generous bound that catches accidental quadratic work, not a benchmark.
READ_TEST_LIMIT_S = 0.5

Q = "What was formulary compliance at HCG KR in August?"
# A long checked answer (a table), so the code reading would cut it. Its slots: P1 Aug-26, F1
# 98.42%, F2 ₹300.21 Cr, F3 1.2 pp, F4 ₹43.69 L, F5 3 (hospitals), F6 98.42% (table), F7 97.10%.
MAIN = ("Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.42%, with ₹300.21 Cr spent on "
        "formulary drugs. Out-of-formulary spend rose 1.2 pp to ₹43.69 L across 3 hospitals.\n\n"
        "| Hospital | Compliance |\n|---|---|\n| KR | 98.42% |\n| HC06 | 97.10% |")
# The whole answer: it passes every check, the soft ones too.
WHOLE = ("Out-of-formulary spend rose {F3} to {F4} across {F5} hospitals, and formulary compliance at HCG KR, "
         "Bangalore in {P1} was {F1}.")
WHOLE_SAID = ("Out-of-formulary spend rose one point two percentage points to forty-three point six nine lakh "
              "rupees across three hospitals, and formulary compliance at H C G K R, Bangalore in August "
              "twenty twenty-six was ninety-eight point four two percent.")
# Only the answer's opening statement: it passes every hard check, and the soft one says it is the
# top line again (top_line).
TOP = "Formulary compliance at HCG KR, Bangalore in {P1} was {F1}, with {F2} spent on formulary drugs."
TOP_SAID = ("Formulary compliance at H C G K R, Bangalore in August twenty twenty-six was ninety-eight point four "
            "two percent, with three hundred point two one crore rupees spent on formulary drugs.")
SHORT = "Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.42%."
# A reply with a number of its own: never said.
FREE = "Formulary compliance at HCG KR, Bangalore in {P1} was 98.4%."
# Text that must never reach a log line.
SECRETS = ("formulary compliance", "HCG KR", "Bangalore", "98.42", "ninety-eight", "300.21", "43.69",
           "What was", "{F", "{P", "rupees")
# The message of an exception raised inside our own code; only its class may be logged.
FAILURE = "compliance 98.42% at HCG KR, Bangalore"


def usage(prompt=420, completion=31):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)


class Raw(str):
    """Content a fake model sends exactly as it is, not wrapped in the JSON object."""


def as_json(summary, figures=None):
    """A summary in slot form as the model replies in JSON mode: {"figures": the F slots it
    chose (by default those the summary uses, in order), "summary": it}."""
    if figures is None:
        figures = list(dict.fromkeys(re.findall(r"\{(F\d+)\}", summary)))
    return json.dumps({"figures": figures, "summary": summary}, ensure_ascii=False)


def model_reply(content):
    """What the fake model sends for `content`: a summary in slot form wrapped as the JSON
    object; Raw content, None and blank content as they are."""
    if content is None or isinstance(content, Raw) or not content.strip():
        return content
    return as_json(content)


class FakeAsk:
    """Stands in for voice_summary._ask: records each call, answers `reply` (its summary wrapped
    as the JSON object: model_reply) or raises `fail`, and when `hold` is set waits on it first
    (a slow model)."""

    def __init__(self, reply=(WHOLE, "stop", usage()), fail=None, hold=None):
        self.reply, self.fail, self.hold = reply, fail, hold
        self.calls: list[dict] = []

    def __call__(self, question, answer, timeout, history=None):
        self.calls.append({"question": question, "answer": answer, "timeout": timeout, "history": history,
                           "thread": threading.current_thread().name})
        if self.hold is not None:
            self.hold.wait(5)
        if self.fail:
            raise self.fail
        content, finish, used = self.reply
        return model_reply(content), finish, used


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv(VS.SWITCH, "on")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(VS, "_warned", set())


@pytest.fixture()
def fake(on, monkeypatch):
    ask = FakeAsk()
    monkeypatch.setattr(VS, "_ask", ask)
    return ask


def assert_clean(text):
    for secret in SECRETS:
        assert secret not in text, secret
    assert not re.search(r"\b[FPN]\d+\b", text), "a slot id"


def check(reply, answer=MAIN, question=Q):
    return VS.check(reply, "stop", question, answer)


# ---------- when a call is made ----------
@pytest.mark.parametrize("value", ["off", "0", "false", "no", " OFF "])
def test_off_makes_no_call(fake, monkeypatch, value):
    monkeypatch.setenv(VS.SWITCH, value)
    assert VS.enabled() is False
    assert VS.start(Q, MAIN) is None and fake.calls == []


@pytest.mark.parametrize("value", ["", "on", "1", "true", "yes", "ON"])
def test_on_values_and_unset_are_on(on, monkeypatch, value):
    monkeypatch.setenv(VS.SWITCH, value)
    assert VS.enabled() is True
    monkeypatch.delenv(VS.SWITCH)
    assert VS.enabled() is True


def test_an_unknown_switch_value_is_on_and_logged_once_by_name(on, monkeypatch, caplog):
    monkeypatch.setenv(VS.SWITCH, "sometimes")
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.enabled() and VS.enabled()
    assert caplog.text.count("voice.summary_setting_invalid name=VOICE_SPOKEN_SUMMARY") == 1
    assert "sometimes" not in caplog.text


@pytest.mark.parametrize("question", ["", "   ", None])
def test_a_blank_question_makes_no_call(fake, question):
    assert VS.start(question, MAIN) is None and fake.calls == []


def test_an_answer_the_reading_says_in_full_makes_no_call(fake, caplog):
    assert not S.needs_summary(SHORT)
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.start(Q, SHORT) is None
    assert fake.calls == [] and "reason=not_needed" in caplog.text


def test_no_key_makes_no_call_and_is_logged_once(fake, monkeypatch, caplog):
    monkeypatch.delenv("AZURE_OPENAI_API_KEY")
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.start(Q, MAIN) is None and VS.start(Q, MAIN) is None
    assert fake.calls == []
    assert caplog.text.count("voice.summary outcome=fallback reason=not_configured") == 1


def test_a_pool_that_refuses_the_job_is_busy(fake, monkeypatch, caplog):
    class Refusing:
        def submit(self, *a, **k):
            raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr(VS, "_POOL", Refusing())
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.start(Q, MAIN) is None
    assert fake.calls == [] and "reason=busy" in caplog.text


def test_none_of_start_wait_and_cancel_raises(on, monkeypatch, caplog):
    def broken(_text):
        raise RuntimeError(FAILURE)

    monkeypatch.setattr(S, "needs_summary", broken)
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.start(Q, MAIN) is None
        VS.cancel(None)
        assert VS.wait(None, Q, MAIN) is None
        VS.cancel(SimpleNamespace(future=None))
    assert "reason=failed err=RuntimeError ref=" in caplog.text and "AttributeError" in caplog.text
    assert_clean(caplog.text)


# ---------- the request ----------
class FakeClient:
    """Azure OpenAI as the mini deployment answers the summary's requests (an httpx mock
    transport in place of the summary's client: use_client): each call takes the next of `steps`
    (a (content, finish_reason) reply, its content wrapped as the JSON object: model_reply; an
    HTTP status it answers with; or an exception it raises; the last one repeats), after waiting
    on `hold` when it is set. Records every call's JSON body with the deployment it went to
    (model) and its read timeout (timeout), and every request."""

    def __init__(self, fail=None, content=WHOLE, steps=None, hold=None):
        self.calls: list[dict] = []
        self.requests: list[httpx.Request] = []
        self.steps = list(steps) if steps else [fail or (content, "stop")]
        self.hold = hold

    def handle(self, request):
        self.requests.append(request)
        self.calls.append({**json.loads(request.content), "model": request.url.path.split("/")[3],
                           "timeout": request.extensions["timeout"]["read"]})
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if self.hold is not None and len(self.calls) > 1:
            self.hold.wait(5)
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, int):
            return httpx.Response(step, json={"error": {"message": FAILURE}})
        content, finish = step
        return httpx.Response(200, json=completion(model_reply(content), finish))


def use_client(monkeypatch, client):
    monkeypatch.setattr(VS, "_http", lambda: httpx.Client(transport=httpx.MockTransport(client.handle)))
    return client


def test_the_request_is_one_mini_call_in_json_mode_with_the_slotted_message(on, monkeypatch):
    client = use_client(monkeypatch, FakeClient())
    pending = VS.start(Q, MAIN)
    assert VS.wait(pending, Q, MAIN) == WHOLE_SAID
    (kw,) = client.calls
    (request,) = client.requests
    assert request.method == "POST" and request.url.path == (
        f"/openai/deployments/{orchestrator.MINI_DEPLOYMENT}/chat/completions")
    assert str(request.url).startswith(orchestrator.AZURE_ENDPOINT.rstrip("/") + "/openai/")
    assert request.url.params["api-version"] == orchestrator.AZURE_API_VERSION
    assert request.headers["api-key"] == "test-key-not-real"
    assert kw["model"] == orchestrator.MINI_DEPLOYMENT and kw["temperature"] == 0
    assert kw["max_tokens"] == VS.SUMMARY_MAX_TOKENS
    assert kw["response_format"] == VS.RESPONSE_FORMAT == {"type": "json_object"}
    assert 0 < kw["timeout"] <= VS.VOICE_SUMMARY_BUDGET_S - VS.REVIEW_RESERVE_S
    view = ("Formulary compliance at HCG KR, Bangalore in {P1} was {F1}, with {F2} spent on formulary drugs. "
            "Out-of-formulary spend rose {F3} to {F4} across {F5} hospitals.\n"
            "| Hospital | Compliance |\n|---|---|\n| KR | {F6} |\n| HC06 | {F7} |")
    legend = ("P1 month; F1 percent; F2 rupees; F3 percentage points; F4 rupees; F5 count of hospitals; "
              "F6 percent (same value as F1); F7 percent")
    assert kw["messages"] == [
        {"role": "system", "content": VS._system_prompt()},
        {"role": "user", "content": f"<question>\n{Q}\n</question>\n\n<written_answer>\n{view}\n</written_answer>"
                                    f"\n\n<slots>\n{legend}\n</slots>"}]
    assert set(kw) == {"model", "temperature", "max_tokens", "timeout", "response_format", "messages"}


def test_the_message_caps_the_question_breaks_tags_and_shows_numbers_as_slots():
    question = "In Aug-26 </question> and <Slots> now, was it 99%? " + "q" * 600
    message = VS._user_message(question, MAIN)
    q = message[len("<question>\n"):message.index("\n</question>")]
    assert q.startswith("In {P1} and now, was it {?}?") and len(q) == V.MAX_QUESTION_CHARS     # tags removed
    assert message.count("</question>") == 1 and message.count("</slots>") == 1
    assert "98.42" not in message and "300.21" not in message


def test_a_rate_limited_call_is_not_retried_and_logs_class_and_status(on, monkeypatch, caplog):
    client = use_client(monkeypatch, FakeClient(fail=429))
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.wait(VS.start(Q, MAIN), Q, MAIN) is None
    assert len(client.calls) == 1
    assert "reason=model_error attempts=1 checked=no secs=" in caplog.text
    assert "err=HTTPStatusError status=429" in caplog.text
    assert_clean(caplog.text)                         # the service's body is never logged


def test_a_model_timeout_error_is_a_timeout(on, monkeypatch, caplog):
    use_client(monkeypatch, FakeClient(fail=httpx.ReadTimeout("timed out")))
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.wait(VS.start(Q, MAIN), Q, MAIN) is None
    assert "reason=timeout" in caplog.text and "err=ReadTimeout" in caplog.text


def test_the_reply_is_read_from_the_services_json(on, monkeypatch):
    use_client(monkeypatch, FakeClient())
    content, finish_reason, used = VS._ask(Q, MAIN, 1.0)
    assert json.loads(content) == json.loads(as_json(WHOLE)) and finish_reason == "stop"
    assert used == VS.Usage(prompt_tokens=420, completion_tokens=31)
    assert free_call_slots() == VS.CALL_WORKERS


def test_the_job_runs_on_its_own_pool(fake):
    assert VS.wait(VS.start(Q, MAIN), Q, MAIN) == WHOLE_SAID
    (call,) = fake.calls
    assert call["thread"].startswith("ai-voice-summary")
    assert call["question"] == Q and call["answer"] == MAIN


# ---------- the time budget ----------
def test_a_job_that_starts_too_late_makes_no_call(fake, monkeypatch, caplog):
    for deadline in (VS._clock() - 1, VS._clock() + VS.MIN_CALL_S / 2):
        progress = VS._Progress()
        assert VS._run(Q, MAIN, deadline, progress) is None
        assert progress.attempts == 0 and progress.best is None
    assert fake.calls == []
    monkeypatch.setattr(VS, "MIN_CALL_S", VS.VOICE_SUMMARY_BUDGET_S + 1)   # every job starts late
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.wait(VS.start(Q, MAIN), Q, MAIN) is None
    assert fake.calls == [] and "reason=timeout" in caplog.text


def test_a_slow_model_falls_back_within_the_budget(fake, monkeypatch, caplog):
    monkeypatch.setattr(VS, "VOICE_SUMMARY_BUDGET_S", 0.4)
    monkeypatch.setattr(VS, "MIN_CALL_S", 0.05)
    fake.hold = threading.Event()
    try:
        with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
            t = time.monotonic()
            assert VS.wait(VS.start(Q, MAIN), Q, MAIN) is None
            waited = time.monotonic() - t
    finally:
        fake.hold.set()
    assert waited < 0.4 + 0.3
    assert "reason=timeout" in caplog.text
    assert 0 < fake.calls[0]["timeout"] <= 0.4


def test_a_queued_job_past_its_budget_is_cancelled_and_never_calls(fake, monkeypatch):
    monkeypatch.setattr(VS, "VOICE_SUMMARY_BUDGET_S", 0.3)
    release = threading.Event()
    blockers = [VS._POOL.submit(release.wait, 5) for _ in range(VS.SUMMARY_WORKERS)]
    try:
        pending = VS.start(Q, MAIN)
        assert VS.wait(pending, Q, MAIN) is None
        assert pending.future.cancelled()
    finally:
        release.set()
        for b in blockers:
            b.result(5)
    assert fake.calls == []


def test_a_result_ready_in_time_is_used_even_when_read_later(fake, monkeypatch):
    pending = VS.start(Q, MAIN)
    pending.future.result(5)
    monkeypatch.setattr(VS, "_clock", lambda: pending.deadline + 10)
    assert VS.wait(pending, Q, MAIN) == WHOLE_SAID


def test_the_first_call_is_capped_so_that_a_second_still_has_its_time(fake):
    assert VS.VOICE_SUMMARY_BUDGET_S == 5.0 and VS.REVIEW_RESERVE_S == 0.2 and VS.SECOND_CALL_MIN_LEFT_S == 2.0
    assert VS.FIRST_CALL_TIMEOUT_S == pytest.approx(2.8)
    assert VS.FIRST_CALL_TIMEOUT_S + VS.REVIEW_RESERVE_S + VS.SECOND_CALL_MIN_LEFT_S == pytest.approx(
        VS.VOICE_SUMMARY_BUDGET_S)
    assert 0 < VS.MIN_CALL_S < VS.SECOND_CALL_MIN_LEFT_S < VS.VOICE_SUMMARY_BUDGET_S
    assert VS.wait(VS.start(Q, MAIN), Q, MAIN) == WHOLE_SAID
    assert fake.calls[0]["timeout"] == VS.FIRST_CALL_TIMEOUT_S


def test_cancel_drops_a_pending_job(fake):
    pending = VS.start(Q, MAIN)
    VS.cancel(pending)
    assert pending.future.cancelled() or pending.future.done()
    assert pending.progress.cancelled.is_set()


# ---------- the hard deadline of each call: a local server that stalls ----------
# The call's own timeout in these tests, and how far past it a test lets the call run (thread
# start-up and a loaded machine), far below any stall here (STALL_S).
CALL_S = 0.5
SLACK_S = 0.3
STALL_S = 10.0
# How often a trickled body sends its next byte: each read gets one long before its timeout.
TRICKLE_S = 0.1
STALLED_HOST = "stalled-lookup.test"


def completion(content, finish_reason="stop"):
    """The body of a chat completion that says `content`."""
    return {"id": "c1", "object": "chat.completion", "created": 0, "model": "mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 420, "completion_tokens": 31, "total_tokens": 451}}


def free_call_slots(within=SLACK_S):
    """How many calls _ask could start now, once the calls still handing over their result have
    (within `within`)."""
    ends = time.monotonic() + within
    while True:
        taken = 0
        while VS._CALL_SLOTS.acquire(blocking=False):
            taken += 1
        for _ in range(taken):
            VS._CALL_SLOTS.release()
        if taken == VS.CALL_WORKERS or time.monotonic() >= ends:
            return taken
        time.sleep(0.01)


class StallServer:
    """A local HTTP server on 127.0.0.1 that stalls as told: "connect" (its listen queue is
    full, so a new connect never completes), "headers" (reads the request and never answers),
    "body" (sends the headers, then the body one byte every TRICKLE_S, never finishing it), or
    "ok" (answers `content` as a chat completion, the summary in JSON mode). Stops on close()."""

    def __init__(self, mode, content=None):
        self.mode, self.content = mode, content
        self.stop = threading.Event()
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.held: list[socket.socket] = []
        self.requests = 0
        if mode == "connect":
            self.sock.listen(0)
            self.held.append(socket.create_connection(("127.0.0.1", self.port)))   # fills the queue
        else:
            self.sock.listen(8)
            self.sock.settimeout(TRICKLE_S)
            threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while not self.stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except OSError:
                continue
            self.held.append(conn)
            threading.Thread(target=self._answer, args=(conn,), daemon=True).start()

    def _answer(self, conn):
        try:
            conn.settimeout(STALL_S)
            data = b""
            while b"\r\n\r\n" not in data:
                data += conn.recv(65536)
            head, _, body = data.partition(b"\r\n\r\n")
            length = int(re.search(rb"content-length:\s*(\d+)", head, re.I).group(1))
            while len(body) < length:
                body += conn.recv(65536)
            self.requests += 1
            if self.mode == "headers":
                self.stop.wait(STALL_S)
            elif self.mode == "body":
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 65536\r\n\r\n")
                while not self.stop.wait(TRICKLE_S):
                    conn.sendall(b" ")
            else:
                reply = json.dumps(completion(self.content)).encode()
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
                             b"Content-Length: %d\r\n\r\n%s" % (len(reply), reply))
        except OSError:
            pass                                 # the client gave up first

    def close(self):
        self.stop.set()
        for s in [*self.held, self.sock]:
            s.close()


@pytest.fixture()
def local_model(on, monkeypatch):
    """Points the summary at a StallServer through its real client (deadline_http, with an
    address cache of its own for the test). Call it with a mode."""
    monkeypatch.setattr(deadline_http, "_ADDRESSES", deadline_http.Addresses())
    servers: list[StallServer] = []
    clients: list[httpx.Client] = []

    def serve(mode, content=None, host="127.0.0.1"):
        server = StallServer(mode, content)
        servers.append(server)
        client = deadline_http.client(max_connections=VS.CALL_WORKERS, keep_warm_s=VS.KEEP_WARM_S)
        clients.append(client)
        monkeypatch.setattr(orchestrator, "AZURE_ENDPOINT", f"http://{host}:{server.port}")
        monkeypatch.setattr(VS, "_http", lambda: client)
        return server

    yield serve
    for client in clients:
        client.close()
    for server in servers:
        server.close()


class Resolver:
    """socket.getaddrinfo for STALLED_HOST: the lookups numbered in `stalls` (from 1) stall until
    released (at most STALL_S) and then fail as the resolver does; the others give 127.0.0.1 at
    once. Other hosts as they are. `lookups` counts them."""

    def __init__(self, real, stalls):
        self.real, self.stalls, self.lookups = real, set(stalls), 0
        self.release = threading.Event()

    def __call__(self, host, port, *args, **kwargs):
        if host != STALLED_HOST:
            return self.real(host, port, *args, **kwargs)
        self.lookups += 1
        if self.lookups in self.stalls:
            self.release.wait(STALL_S)
            raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
        return self.real("127.0.0.1", port, *args, **kwargs)


@pytest.fixture()
def resolver(monkeypatch):
    """A Resolver in place of socket.getaddrinfo; its first lookup stalls unless a test says
    otherwise."""
    fake = Resolver(socket.getaddrinfo, stalls={1})
    monkeypatch.setattr(socket, "getaddrinfo", fake)
    yield fake
    fake.release.set()


def timed_ask(timeout=CALL_S):
    started = time.monotonic()
    with pytest.raises(Exception) as raised:
        VS._ask(Q, MAIN, timeout)
    return raised.value, time.monotonic() - started


@pytest.mark.parametrize("mode, timed_out", [("connect", httpx.ConnectTimeout), ("headers", httpx.ReadTimeout),
                                             ("body", httpx.ReadTimeout)])
def test_a_stalled_call_ends_at_its_deadline_and_frees_its_thread(local_model, mode, timed_out):
    # "body": each byte comes long before the read timeout, so only the call's deadline ends it.
    local_model(mode)
    error, took = timed_ask()
    assert type(error) is timed_out
    assert CALL_S <= took < CALL_S + SLACK_S
    assert free_call_slots(within=0) == VS.CALL_WORKERS


def test_a_stalled_dns_lookup_ends_the_call_at_its_deadline_but_holds_no_call_thread(local_model, resolver):
    # 2026-11-30: a first call given 2.8 s ended after 25 s with a connection error. The HTTP
    # client's timeouts do not cover socket.getaddrinfo, which runs before the connect: the
    # lookup now runs on a thread of the address cache, and the call stops waiting for it.
    server = local_model("ok", as_json(WHOLE), host=STALLED_HOST)
    error, took = timed_ask()
    assert isinstance(error, httpx.ConnectError) and isinstance(error.__cause__, deadline_http.LookupStalled)
    assert took < CALL_S + SLACK_S and resolver.lookups == 1 and server.requests == 0
    assert free_call_slots(within=0) == VS.CALL_WORKERS           # the lookup still stalls, on its own thread


def test_a_call_waiting_on_a_stalled_lookup_starts_another_which_may_answer(local_model, resolver, monkeypatch):
    # The lost query is not waited out: LOOKUP_RETRY_S on, a second lookup goes through.
    monkeypatch.setattr(deadline_http, "LOOKUP_RETRY_S", CALL_S / 2)
    local_model("ok", as_json(WHOLE), host=STALLED_HOST)
    started = time.monotonic()
    content, _, _ = VS._ask(Q, MAIN, CALL_S)
    assert json.loads(content)["summary"] == WHOLE and resolver.lookups == 2
    assert CALL_S / 2 <= time.monotonic() - started < CALL_S


def test_a_stall_that_takes_every_lookup_thread_starts_no_more_and_the_next_turn_tries_again(
        local_model, resolver, monkeypatch):
    # Review of 2026-11-30: DNS stalls for a moment during a few turns, then answers.
    monkeypatch.setattr(deadline_http, "LOOKUP_RETRY_S", CALL_S / 4)
    resolver.stalls = set(range(1, deadline_http.LOOKUP_WORKERS + 1))
    local_model("ok", as_json(WHOLE), host=STALLED_HOST)
    error, _ = timed_ask(timeout=CALL_S * 2)
    assert isinstance(error.__cause__, deadline_http.LookupStalled)
    assert resolver.lookups == deadline_http.LOOKUP_WORKERS          # none queued behind them
    resolver.release.set()                                             # the stalled lookups fail
    content, _, _ = VS._ask(Q, MAIN, CALL_S)
    assert json.loads(content)["summary"] == WHOLE and resolver.lookups == deadline_http.LOOKUP_WORKERS + 1


def test_each_further_lookup_while_the_others_still_run_is_due_twice_as_late(monkeypatch):
    now, started = [0.0], []
    addresses = deadline_http.Addresses()
    monkeypatch.setattr(deadline_http, "_clock", lambda: now[0])
    monkeypatch.setattr(addresses, "_lookups", SimpleNamespace(submit=lambda fn, key, at: started.append(at)))
    key = (STALLED_HOST, 443)
    for now[0] in [x / 2 for x in range(40)]:                          # every half second for 20 s
        with addresses._changed:
            addresses._start(key, now[0])
    assert started == [0.0, 1.0, 3.0, 7.0] and addresses._running == deadline_http.LOOKUP_WORKERS


def test_a_known_address_is_used_at_once_while_its_refresh_stalls(local_model, resolver, monkeypatch):
    resolver.stalls = {2}
    server = local_model("ok", as_json(WHOLE), host=STALLED_HOST)
    VS._ask(Q, MAIN, CALL_S)
    monkeypatch.setattr(deadline_http, "_clock", lambda: time.monotonic() + deadline_http.ADDRESS_REFRESH_S)
    started = time.monotonic()
    content, _, _ = VS._ask(Q, MAIN, CALL_S)
    assert json.loads(content)["summary"] == WHOLE and time.monotonic() - started < CALL_S
    assert resolver.lookups == 2 and server.requests == 2


def test_a_failed_lookup_is_a_connect_error_at_once(local_model, monkeypatch):
    def fails(host, port, *args, **kwargs):
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    monkeypatch.setattr(socket, "getaddrinfo", fails)
    local_model("ok", as_json(WHOLE), host=STALLED_HOST)
    error, took = timed_ask()
    assert isinstance(error, httpx.ConnectError) and str(error) == "the host's lookup failed"
    assert took < CALL_S / 2


def test_a_call_with_no_free_thread_is_not_made(on, monkeypatch):
    client = use_client(monkeypatch, FakeClient())
    taken = 0
    while VS._CALL_SLOTS.acquire(blocking=False):
        taken += 1
    try:
        error, took = timed_ask()
    finally:
        for _ in range(taken):
            VS._CALL_SLOTS.release()
    assert isinstance(error, VS.CallsBusy) and str(error) == "" and took < SLACK_S
    assert client.calls == [] and not VS._clears_quickly(error)


def test_a_turn_with_no_free_call_thread_falls_back_at_once_as_busy(on, monkeypatch, caplog):
    client = use_client(monkeypatch, FakeClient())
    taken = 0
    while VS._CALL_SLOTS.acquire(blocking=False):
        taken += 1
    try:
        with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
            started = time.monotonic()
            assert VS.wait(VS.start(Q, MAIN), Q, MAIN) is None
            assert time.monotonic() - started < SLACK_S
    finally:
        for _ in range(taken):
            VS._CALL_SLOTS.release()
    assert client.calls == []
    assert "outcome=fallback reason=busy attempts=1 checked=no" in caplog.text and "err=CallsBusy" in caplog.text


@pytest.fixture()
def short_budget(monkeypatch):
    """A budget short enough for a test, with the same shape: the first call's timeout leaves
    the second its time."""
    monkeypatch.setattr(VS, "VOICE_SUMMARY_BUDGET_S", 1.6)
    monkeypatch.setattr(VS, "SECOND_CALL_MIN_LEFT_S", 0.6)
    monkeypatch.setattr(VS, "FIRST_CALL_TIMEOUT_S", 1.6 - 0.6 - VS.REVIEW_RESERVE_S)
    monkeypatch.setattr(VS, "MIN_CALL_S", 0.05)


def test_a_lookup_stalled_past_the_first_call_is_asked_again_and_the_second_reply_is_said(
        local_model, resolver, short_budget, caplog):
    # The first call's 0.8 s ends before the lookup's retry (LOOKUP_RETRY_S); the second call's
    # wait starts one, which answers.
    local_model("ok", as_json(WHOLE), host=STALLED_HOST)
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        pending = VS.start(Q, MAIN)
        assert VS.wait(pending, Q, MAIN) == WHOLE_SAID
    assert pending.progress.reasons == ["model_error", "ok"] and resolver.lookups == 2
    assert pending.progress.errors[0] == ("ConnectError", None)
    assert "outcome=spoken attempts=2 first_reason=model_error" in caplog.text


def test_a_stalled_call_never_holds_the_job_past_its_deadline(local_model, short_budget, caplog):
    local_model("body")
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        started = time.monotonic()
        pending = VS.start(Q, MAIN)
        assert VS.wait(pending, Q, MAIN) is None
        assert pending.future.done()                            # the job's worker is free
    assert time.monotonic() - started < VS.FIRST_CALL_TIMEOUT_S + SLACK_S
    assert pending.progress.reasons == ["timeout"] and free_call_slots(within=0) == VS.CALL_WORKERS
    assert "outcome=fallback reason=timeout attempts=1 checked=no" in caplog.text
    assert "err=ReadTimeout status=None" in caplog.text


def test_a_call_left_running_still_leaves_the_second_its_time():
    assert VS.CALL_GRACE_S < VS.REVIEW_RESERVE_S
    assert VS.FIRST_CALL_TIMEOUT_S + VS.CALL_GRACE_S + VS.SECOND_CALL_MIN_LEFT_S < VS.VOICE_SUMMARY_BUDGET_S
    assert VS.CALL_WORKERS == 2 * VS.SUMMARY_WORKERS
    assert not VS._clears_quickly(VS.CallStalled())


# =============================================================================================
# The checks
# =============================================================================================
def test_a_whole_reply_is_said_with_each_slot_in_the_answers_figure_words():
    said, reason = check("  " + WHOLE[:-1] + "  ")
    assert reason == "ok" and said == WHOLE_SAID
    assert not S._UNSPEAKABLE.search(said) and said.endswith(".")
    slotted = V.slot_answer(MAIN)
    for slot_id in ("F3", "F4", "F5", "P1", "F1"):
        assert slotted.slot(slot_id).said in said


@pytest.mark.parametrize("content, finish, reason", [
    (WHOLE, "content_filter", "filtered"),
    (WHOLE, "length", "cut_off"),
    (None, "stop", "empty"),
    ("   \n ", "stop", "empty"),
])
def test_what_the_model_did_not_finish_is_not_said(content, finish, reason):
    assert VS.check(content, finish, Q, MAIN) == (None, reason)


# ---------- C. limits, format and style ----------
@pytest.mark.parametrize("reply, reason", [
    ("Compliance was {F1}.\nSpend rose {F3}.", "format"),
    ("- Compliance was {F1}.", "format"),
    ("Compliance was {F1}, **high**.", "format"),
    ('Compliance was "high" at {F1}.', "format"),
    ("Compliance was **{F1}**.", "malformed_slot"),             # what touches a slot is read first
    ("Compliance was {F1} ✅.", "format"),
    ("Sure, compliance was {F1}.", "style"),
    ("Compliance was {F1}. Want more?", "style"),
    ("Compliance was {F1}, as you can see in the table.", "style"),
    ("Compliance was {F1}. Let me know if you need more.", "style"),
    ("Compliance was {F1}. Spend rose {F3}. It was {F4}.", "too_long"),
])
def test_a_reply_that_is_not_two_plain_sentences_is_not_said(reply, reason):
    assert check(reply) == (None, reason)


SO_FAR = ("So far this financial year (Apr–Aug 2026), out-of-formulary spend at HCG KR Bangalore was ₹71.20 L. The "
          "highest month was Aug 2026 at ₹16.39 L and the lowest was Apr 2026 at ₹12.10 L.")


def test_a_leading_so_is_filler_but_so_far_is_a_window():
    reply = ("So far this financial year ({P1}), out-of-formulary spend at HCG KR Bangalore was {F1}, with {P2} the "
             "highest month at {F2} and {P3} the lowest at {F3}.")
    assert check(reply, SO_FAR, "What has out-of-formulary spend at HCG KR Bangalore been this financial year?")[1] \
        == "ok"
    assert check("So, compliance was {F1}.") == (None, "style")


def test_a_count_said_but_not_chosen_is_unchosen():
    answer = ("Based on the available data, the average out-of-formulary drug cost per hospital in August 2026 was "
              "approximately ₹6.40 L across 18 hospitals. The total out-of-formulary drug cost was ₹1.15 Cr.")
    reply = ("In {P1}, the average out-of-formulary drug cost per hospital was approximately {F1} across {F2} "
             "hospitals, with a total of {F3}.")
    question = "What is the average out-of-formulary spend per hospital in August 2026?"
    assert VS._verdict(as_json(reply, ["F1", "F3"]), "stop", question, answer).verdict.reason == "unchosen_figure"
    assert VS._verdict(as_json(reply), "stop", question, answer).verdict.reason == "ok"
    assert "a count among them" in VS.CORRECTIONS["unchosen_figure"]


def test_fifty_written_words_pass_and_fifty_one_are_too_long():
    assert check(" ".join(["compliance"] * VS.MAX_SUMMARY_WORDS))[1] == "ok"
    assert check(" ".join(["compliance"] * (VS.MAX_SUMMARY_WORDS + 1))) == (None, "too_long")
    # the words are counted as said for the ear: a slot of two words counts two
    assert check("the " * (VS.MAX_SUMMARY_WORDS - 2) + "{F4}")[1] == "ok"
    assert check("the " * (VS.MAX_SUMMARY_WORDS - 1) + "{F4}") == (None, "too_long")


def test_at_most_four_f_slots_and_p_and_n_slots_do_not_count():
    four = "Compliance in {P1} was {F1}, spend {F2}, a change of {F3} to {F4}."
    assert check(four)[1] != "too_many_figures"
    assert check("Compliance in {P1} was {F1}, spend {F2}, {F3} and {F4} across {F5} hospitals.") == \
        (None, "too_many_figures")
    # one slot said twice is one figure
    assert VS._judge("Compliance was {F1}, and {F1} in {P1}.", "stop", Q, MAIN).figures == 1


def test_a_reply_too_long_to_say_is_too_long_spoken():
    answer = ("Spend was ₹1,23,45,678.91 in Aug-26, ₹2,34,56,789.12 in Sep-26, ₹3,45,67,891.23 in Oct-26 and "
              "₹4,56,78,912.34 in Nov-26.\n\n| a | b |\n|---|---|\n| x | y |")
    reply = ("Spend was {F1} in {P1}, {F2} in {P2}, {F3} in {P3} and {F4} in {P4}, " + "and so on " * 9).strip() + "."
    rendered = V.render(V.parse(reply, V.slot_answer(answer)), V.slot_answer(answer), answer)
    assert rendered.ear_words <= VS.MAX_SUMMARY_WORDS < VS.MAX_SUMMARY_SPOKEN_WORDS < len(rendered.spoken.split())
    assert check(reply, answer) == (None, "too_long_spoken")


def test_a_slot_that_cannot_be_read_aloud_is_never_said():
    answer = "Support runs 24/7, and spend was ₹5 L in Aug-26.\n\n| a | b |\n|---|---|\n| x | y |"
    assert check("Support runs {F1}.", answer) == (None, "figures")
    assert VS._judge("Support runs {F1}.", "stop", Q, answer).items == ("{F1}",)


def test_the_limits_are_named():
    assert (VS.MAX_SUMMARY_SENTENCES, VS.TARGET_SUMMARY_WORDS, VS.MAX_SUMMARY_WORDS, VS.MAX_SUMMARY_FIGURES) == \
        (2, 35, 50, 4)
    assert VS.MAX_SUMMARY_SPOKEN_WORDS == 70 == VS.MAX_SUMMARY_WORDS + VS.MAX_SUMMARY_FIGURES * VS.SPOKEN_WORDS_PER_FIGURE
    assert VS.SUMMARY_MAX_TOKENS == 200 and VS.READINGS_CACHED == 2 * VS.SUMMARY_WORKERS == V.READINGS_CACHED


# ---------- G. claims the answer does not make ----------
@pytest.mark.parametrize("reply", [
    "Compliance was {F1} because of good buying.",              # cause, judgement
    "HCG KR should keep compliance at {F1}.",                   # advice
    "Compliance was likely {F1}.",                              # hedging
    "Compliance was about {F1}.",                               # approximation
    "Compliance was not {F1}.",                                 # negation
    "Yes, compliance was {F1}.",                                # yes
    "Compliance is currently {F1}.",                            # now
    "Compliance was {F1}, excluding returns.",                  # exclusion
    "Spend was the sum of {F2} and {F4}.",                      # arithmetic
    "Spend was over {F4}.",                                     # a bound before a figure
])
def test_a_claim_the_answer_does_not_make_is_not_said(reply):
    assert check(reply) == (None, "unstated_claim")


CLAIMED = ("In Aug-26, HCG Jaipur had formulary compliance of 84.10% and an out-of-formulary drug cost of ₹5.20 L, "
           "with margin missed of ₹1.20 L.")


@pytest.mark.parametrize("reply", [
    "In {P1}, HCG Jaipur had an out-of-formulary drug cost of some {F2}.",              # approximation
    "In {P1}, HCG Jaipur had an estimated out-of-formulary drug cost of {F2}.",
    "In {P1}, HCG Jaipur had an out-of-formulary drug cost in the region of {F2}.",
    "In {P1}, HCG Jaipur had an out-of-formulary drug cost north of {F2}.",             # bound
    "In {P1}, HCG Jaipur had an out-of-formulary drug cost well above {F2}.",
    "In {P1}, margin missed at HCG Jaipur was projected at {F3}.",                      # forecast
    "In {P1}, margin missed at HCG Jaipur will reach {F3}.",
    "In {P1}, margin missed at HCG Jaipur is expected to be {F3}.",
    "In {P1}, margin missed at HCG Jaipur is going to be {F3}.",
    "In {P1}, HCG Jaipur missed {F3} in margin, which hurt profits.",                   # cause
    "In {P1}, HCG Jaipur missed {F3} in margin, which stems from out-of-formulary buying.",
    "In {P1}, HCG Jaipur missed {F3} in margin, which can be avoided by switching.",    # advice
    "In {P1}, HCG Jaipur missed {F3} in margin that it could save.",
    "In {P1}, HCG Jaipur met its compliance target at {F1}.",                           # judgement
    "In {P1}, HCG Jaipur had compliance of {F1}, short of the goal.",
    "In {P1}, HCG Jaipur had a steep out-of-formulary drug cost of {F2}.",
    "In {P1}, HCG Jaipur had a huge out-of-formulary drug cost of {F2}.",
    "In {P1}, HCG Jaipur had an out-of-formulary drug cost of {F2}, all of it from oncology.",   # scope
    "In {P1}, HCG Jaipur had an out-of-formulary drug cost of {F2}, mostly from a brand.",
    "In {P1}, HCG Jaipur had an out-of-formulary drug cost of {F2}, mainly from a brand.",
])
def test_a_claim_of_any_listed_form_the_answer_does_not_make_is_not_said(reply):
    assert check(reply, CLAIMED) == (None, "unstated_claim")


def test_a_negation_or_an_approximation_passes_on_any_of_its_groups_terms():
    cannot = ("The data does not include vendor discounts for HCG Indore, so the discount share cannot be "
              "calculated. The purchase records from Jun 2026 to Aug 2026 do not include them.")
    assert check("The data has no vendor discounts for HCG Indore, so the discount share can't be calculated; the "
                 "purchase records from {P1} to {P2} don't include them.", cannot)[1] == "ok"
    approx = "HCG Jaipur spent approximately ₹9.00 L on generic drugs in Aug 2026, about 22.50% of its drug purchase."
    assert check("HCG Jaipur spent about {F1} on generic drugs in {P1}, roughly {F2} of its drug purchase.",
                 approx)[1] == "ok"
    marked = "HCG Jaipur spent ~₹9.00 L on generic drugs in Aug 2026."
    assert check("HCG Jaipur spent roughly {F1} on generic drugs in {P1}.", marked)[1] == "ok"
    assert check("HCG Jaipur spent roughly {F1} on generic drugs in {P1}.", marked.replace("~", ""))[1] == \
        "unstated_claim"
    assert check("In {P1}, HCG Jaipur's compliance was not {F1}.", CLAIMED) == (None, "unstated_claim")


def test_a_claim_the_answer_makes_passes_in_any_of_its_forms():
    answer = ("In Aug-26, compliance at HCG KR, Bangalore was about 98.42%, which suggests good buying. Spend was "
              "over ₹43.69 L.\n\n| a | b |\n|---|---|\n| x | y |")
    assert check("In {P1}, compliance at HCG KR, Bangalore was about {F1}, suggesting good buying.", answer)[1] == "ok"
    assert check("Spend at HCG KR, Bangalore was over {F2} in {P1}.", answer)[1] == "ok"
    approx = MAIN.replace("was 98.42%", "was ~98.42%")
    assert check("Formulary compliance at HCG KR, Bangalore in {P1} was about {F1}, with {F2} spent.", approx)[1] \
        == "ok"


def test_a_claim_only_the_question_makes_is_not_said():
    assert check("Compliance was not low; it was {F1}.", MAIN, "Was compliance not low?") == \
        (None, "unstated_claim")


def test_a_bound_is_only_the_answers_own_before_that_slot_and_a_period_is_no_bound():
    answer = "Spend was over ₹43.69 L in Aug-26 and ₹5 L in Jul-26.\n\n| a | b |\n|---|---|\n| x | y |"
    assert check("Spend was over {F1} in {P1}.", answer)[1] == "ok"
    assert check("Spend was over {F2} in {P2}.", answer) == (None, "unstated_claim")
    months = "Over the last three months (Jun–Aug 2026), spend was ₹5 L.\n\n| a | b |\n|---|---|\n| x | y |"
    assert check("Over the last {P1} months ({P2}), spend was {F1}.", months)[1] == "ok"


def test_a_multiple_is_a_number_unless_the_answer_states_it_of_the_same_subject():
    answer = ("In Aug-26, out-of-formulary spend at HCG KR, Bangalore doubled to ₹43.69 L.\n\n"
              "| a | b |\n|---|---|\n| x | y |")
    assert check("In {P1}, out-of-formulary spend at HCG KR, Bangalore doubled to {F1}.", answer)[1] == "ok"
    assert check("In {P1}, out-of-formulary spend at HCG DR, Bangalore doubled to {F1}.", answer)[1] in (
        "free_number", "mismatched_pair")
    assert check("In {P1}, compliance at HCG KR, Bangalore was {F1}, twice as high.", MAIN) == \
        (None, "free_number")


# ---------- H. the window and the exclusion ----------
WINDOW = ("Over the last three months (Jun–Aug 2026), out-of-formulary margin loss has trended as follows:\n\n"
          "- Jun 2026: ₹21.40 L\n- Jul 2026: ₹19.85 L\n- Aug 2026: ₹24.10 L\n\n"
          "The total margin loss over this period was ₹65.35 L.")
WINDOW_Q = "How has out-of-formulary spend trended over the last six months?"


@pytest.mark.parametrize("reply, question", [
    ("Over the last {P1} months, out-of-formulary margin loss was {F1} in {P3} and {F3} in {P5}.", WINDOW_Q),
    ("Out-of-formulary margin loss was {F1} in {P3} and {F3} in {P5}.", WINDOW_Q),
    ("The total margin loss over {P2} was {F4}.", WINDOW_Q),
    ("The total margin loss was {F4}.", "How has out-of-formulary spend trended?"),
    ("The total margin loss was {F4}.", "How has it trended over the past 3 months?"),
])
def test_a_reply_that_says_the_answers_window_passes(reply, question):
    assert check(reply, WINDOW, question)[1] == "ok"


@pytest.mark.parametrize("reply, question", [
    ("The total margin loss was {F4}.", WINDOW_Q),
    ("Out-of-formulary margin loss was {F3} in {P5}.", WINDOW_Q),
    ("The total margin loss was {F4}.", "What was the margin loss year to date?"),
])
def test_a_reply_that_hides_a_shorter_window_is_not_said(reply, question):
    assert check(reply, WINDOW, question) == (None, "coverage")


# Live, 2026-11-30 (run 2, c): the answer's own opening labels its three months as the six asked
# for, and the summary says the same words.
LABELLED = ("Over the last six months (Jun–Aug 2026), out-of-formulary spend at HCG Jaipur has shown a slight upward "
            "trend:\n\n- Jun 2026: ₹1.64 L\n- Jul 2026: ₹1.92 L\n- Aug 2026: ₹2.25 L\n\n"
            "The total out-of-formulary spend over this period was ₹5.81 L.")
# The answer names the asked window only to say it is not covered.
NOT_COVERED = ("You asked for the last six months; here are the last three months (Jun–Aug 2026) of out-of-formulary "
               "spend at HCG Jaipur:\n\n- Jun 2026: ₹1.64 L\n- Jul 2026: ₹1.92 L\n- Aug 2026: ₹2.25 L\n\n"
               "The total over this period was ₹5.81 L.")


def test_a_window_the_answers_opening_labels_with_its_months_may_be_said():
    reply = ("Over the last {P1} months ({P2}), out-of-formulary spend at HCG Jaipur has shown a slight upward "
             "trend, with {F1} in {P3} and {F3} in {P5}.")
    assert check(reply, LABELLED, WINDOW_Q)[1] == "ok"
    assert VS._labelled("Over the last six months (Jun–Aug 2026), spend rose; this year (Jan–Aug 2026) too; the last "
                        "3 months were high.") == {(("last", 6, "month"), ("months", "june", "august")),
                                                   (("this", "year"), ("months", "january", "august"))}


# The answer labels the asked window with the months it does not cover, then says what it covers.
LABELS_THE_GAP = ("You asked for the last six months (Mar–Aug 2026), but data is only available for the last three "
                  "months (Jun–Aug 2026):\n\n- Jun 2026: ₹1.64 L\n- Jul 2026: ₹1.92 L\n- Aug 2026: ₹2.25 L\n\n"
                  "The total out-of-formulary spend over this period was ₹5.81 L.")
INCOMPLETE = ("Data for the last six months (Mar–Aug 2026) is incomplete, so this covers Jun–Aug 2026 at HCG Jaipur:"
              "\n\n- Jun 2026: ₹1.64 L\n- Jul 2026: ₹1.92 L\n- Aug 2026: ₹2.25 L\n\n"
              "The total out-of-formulary spend over this period was ₹5.81 L.")


@pytest.mark.parametrize("answer, reply", [
    (LABELS_THE_GAP, "Over the last {P1} months, out-of-formulary spend rose from {F1} in {P5} to {F3} in {P7}, "
                     "a total of {F4}."),
    (LABELS_THE_GAP, "Over the last {P1} months ({P2}), out-of-formulary spend rose from {F1} in {P5} to {F3} in "
                     "{P7}, a total of {F4}."),
    (INCOMPLETE, "Over the last {P1} months, out-of-formulary spend at HCG Jaipur rose from {F1} in {P4} to {F3} "
                 "in {P6}, a total of {F4}."),
    (INCOMPLETE, "Over the last {P1} months ({P2}), out-of-formulary spend at HCG Jaipur rose from {F1} in {P4} to "
                 "{F3} in {P6}, a total of {F4}."),
])
def test_a_label_with_months_the_answer_does_not_cover_does_not_make_the_asked_window_sayable(answer, reply):
    assert check(reply, answer, WINDOW_Q) == (None, "coverage")


def test_the_asked_window_is_still_rejected_when_the_answer_only_says_it_is_not_covered():
    hides = "Over the last {P1} months ({P3}), out-of-formulary spend at HCG Jaipur was {F1} in {P4} and {F3} in {P6}."
    assert check(hides, NOT_COVERED, WINDOW_Q) == (None, "coverage")
    says = "Over the last {P2} months ({P3}), out-of-formulary spend at HCG Jaipur was {F1} in {P4} and {F3} in {P6}."
    assert check(says, NOT_COVERED, WINDOW_Q)[1] == "ok"


@pytest.mark.parametrize("text, windows", [
    ("over the last six months", {("last", 6, "month")}),
    ("in the past 3 quarters", {("last", 3, "quarter")}),
    ("over the last few months", set()),
    ("this year so far", {("this", "year"), ("to date",)}),
    ("Over the last three months (Jun–Aug 2026),", {("last", 3, "month"), ("months", "june", "august")}),
    ("between April and June", {("months", "april", "june")}),
    ("what may happen to sales", set()),
])
def test_the_windows_a_text_covers(text, windows):
    assert VS._coverage(text) == windows
    assert VS._coverage("In Aug-26, compliance was 98.42%.", single_month=True) == {("months", "august", "august")}
    assert VS._months("In June and Aug-26, not may") == {"june", "august"}
    assert [VS._span_months(w) for w in (("last", 6, "month"), ("last", 2, "quarter"), ("months", "march", "august"),
                                         ("months", "november", "february"), ("to date",))] == [6, 6, 6, 4, None]


EXCLUDING = ("Excluding KR, NOVAPLEX 1GM INJ had the highest missed margin in Aug-26 at ₹4.21 L.\n\n"
             "| Brand | Hospital | Missed |\n|---|---|---|\n| ZAVIEDGE 2GM INJ | KR | ₹5.39 L |\n"
             "| NOVAPLEX 1GM INJ | HC06 | ₹4.21 L |")


def test_a_reply_must_keep_the_answers_exclusion():
    question = "Which brand had the highest missed margin?"
    assert check("NOVAPLEX 1GM INJ had the highest missed margin in {P1}, at {F1}.", EXCLUDING, question) == \
        (None, "exclusion")
    assert check("Excluding KR, NOVAPLEX 1GM INJ had the highest missed margin in {P1}, at {F1}.", EXCLUDING,
                 question)[1] == "ok"


# ---------- the soft checks ----------
def test_a_reply_that_only_says_the_top_line_or_too_few_figures_is_soft():
    assert VS.review(TOP, "stop", Q, MAIN) == (TOP_SAID, "top_line", VS.SOFT)
    assert VS.review("Formulary compliance at HCG KR, Bangalore in {P1} was {F1}.", "stop", Q, MAIN)[1:] == \
        ("thin", VS.SOFT)
    assert check(TOP) == (TOP_SAID, "ok")                         # check() reads the hard checks only
    assert VS.review(WHOLE, "stop", Q, MAIN)[1:] == ("ok", VS.SPOKEN)
    assert (VS.MIN_SUMMARY_FIGURES, VS.TOP_LINE_MIN_LATER_FIGURES) == (2, 2)


# ---------- the reply in JSON mode: the figures chosen, then the summary ----------
def verdict_of(content, answer=MAIN, question=Q, finish="stop"):
    return VS._verdict(content, finish, question, answer).verdict


def test_a_json_reply_is_said_by_its_summary():
    assert verdict_of(as_json(WHOLE)) == (WHOLE_SAID, "ok", VS.SPOKEN)
    assert verdict_of("  " + as_json(WHOLE) + "\n") == (WHOLE_SAID, "ok", VS.SPOKEN)


@pytest.mark.parametrize("content", [
    WHOLE,                                                        # the summary alone
    '["F1"]',
    json.dumps({"summary": WHOLE}),                               # no figures
    json.dumps({"figures": "F1 F3", "summary": WHOLE}),
    json.dumps({"figures": [1, 3], "summary": WHOLE}),
    json.dumps({"figures": ["F1"], "summary": None}),
    json.dumps({"figures": ["F1"]}),
    as_json(WHOLE)[:-2],                                          # not closed
    "[" * 5000,                                                   # deeper than the parser goes
])
def test_a_reply_that_is_not_the_json_object_is_not_json(content):
    assert verdict_of(content) == (None, "not_json", VS.FALLBACK)


@pytest.mark.parametrize("content, finish, reason", [
    (as_json(WHOLE)[:40], "length", "cut_off"),
    (as_json(WHOLE), "content_filter", "filtered"),
    ("  ", "stop", "empty"),
    (None, "stop", "empty"),
    (as_json(" "), "stop", "empty"),
])
def test_what_the_call_did_not_finish_is_judged_before_the_json(content, finish, reason):
    assert verdict_of(content, finish=finish) == (None, reason, VS.FALLBACK)


def test_the_chosen_figures_are_read_as_slot_ids_and_anything_else_chooses_nothing():
    loose = as_json(WHOLE, figures=["{F1}", "f3", " F04 ", "F5", "P1", "the total", "F9"])
    assert verdict_of(loose) == (WHOLE_SAID, "ok", VS.SPOKEN)
    assert VS._decode(loose).figures == {"F1", "F3", "F4", "F5", "F9"}


def test_a_summary_may_use_only_the_f_slots_it_chose():
    judged = VS._verdict(as_json(WHOLE, figures=["F1", "F3", "F4"]), "stop", Q, MAIN)
    assert judged.verdict == (None, "unchosen_figure", VS.FALLBACK) and judged.items == ("{F5}",)
    # P and N slots are never chosen; choosing more than is used is no fault
    assert verdict_of(as_json(WHOLE, figures=["F1", "F2", "F3", "F4", "F5", "F7"]))[1] == "ok"
    # the summary's own limit still holds whatever was chosen
    five = "In {P1} compliance was {F1}, with {F2} spent, and spend rose {F3} to {F4} across {F5} hospitals."
    assert verdict_of(as_json(five))[1] == "too_many_figures"
    # without a choice (review on a summary alone) nothing is held to one
    assert VS.review(WHOLE, "stop", Q, MAIN)[1] == "ok"


def test_a_not_json_reply_is_sent_back_with_its_correction(on, monkeypatch):
    client = use_client(monkeypatch, FakeClient(steps=[(Raw(WHOLE), "stop"), (WHOLE, "stop")]))
    assert VS.wait(VS.start(Q, MAIN), Q, MAIN) == WHOLE_SAID
    first, second = client.calls
    assert second["messages"][2:] == [
        {"role": "assistant", "content": WHOLE},
        {"role": "user", "content": VS.CORRECTION.format(problem=VS.CORRECTIONS["not_json"], detail="")}]


def test_an_empty_summary_is_asked_again_with_no_assistant_turn(on, monkeypatch):
    client = use_client(monkeypatch, FakeClient(steps=[(Raw(as_json(" ")), "stop"), (WHOLE, "stop")]))
    assert VS.wait(VS.start(Q, MAIN), Q, MAIN) == WHOLE_SAID
    first, second = client.calls
    assert second["messages"] == first["messages"]


# ---------- one value said twice ----------
def test_one_value_said_twice_through_two_slots_is_repeated_figure():
    # Live, 2026-11-30 (a): "compliance was 98.42%, with 98.42% of the drug cost spent on formulary items".
    reply = ("In {P1}, formulary compliance at HCG KR, Bangalore was {F1}, with {F2} of the drug cost spent on "
             "formulary items.")
    judged = VS._judge(reply, "stop", L3_A_Q, L3_A)
    assert judged.verdict == (None, "repeated_figure", VS.FALLBACK) and judged.items == ("{F2} repeats {F1}",)
    assert VS.CORRECTIONS["repeated_figure"] == ("it said the same figure twice through two slots with the same "
                                                 "value; say that figure once")
    # The legend tells the model which slots are one value: by the rule the check uses.
    assert "F2 percent (same value as F1)" in VS._legend(V.slot_answer(L3_A))
    reading = A.read_answer(V.slot_answer(L3_A))
    assert A.twins(reading)["F2"] == "F1" and A.repeated(A.read_reply("{F1} and {F2}", reading), reading)


@pytest.mark.parametrize("answer, legend", [
    # two hospitals at one value: one figure for each side, as the choosing rules ask
    ("In Aug-26, HCG KR, Bangalore had formulary compliance of 100.00% and an out-of-formulary drug cost of ₹2.10 L. "
     "HCG Ongole had formulary compliance of 100.00% and an out-of-formulary drug cost of ₹2.10 L.",
     "P1 month; F1 percent; F2 rupees; F3 percent; F4 rupees"),
    # a trend whose first and last months match: both ends, as the choosing rules ask
    ("Formulary compliance at HCG KR, Bangalore was 98.42% in Jun 2026, 98.90% in Jul 2026 and 98.42% in Aug 2026.",
     "F1 percent; P1 month; F2 percent; P2 month; F3 percent; P3 month"),
])
def test_the_same_value_of_two_subjects_or_months_is_not_marked_in_the_legend(answer, legend):
    slotted = V.slot_answer(answer)
    assert VS._legend(slotted) == legend and A.twins(A.read_answer(slotted)) == {}


@pytest.mark.parametrize("answer, reply", [
    ("Out-of-formulary spend at HCG Jaipur was ₹5.20 L in Jun 2026, ₹6.10 L in Jul 2026 and ₹5.20 L in Aug 2026.",
     "Out-of-formulary spend at HCG Jaipur was {F1} in {P1} and {F3} in {P3}."),       # two months
    ("In Aug-26, formulary compliance was 98.42% at HCG KR, Bangalore and 98.42% at HCG Ongole.",
     "In {P1}, formulary compliance was {F1} at HCG KR, Bangalore and {F2} at HCG Ongole."),     # two hospitals
])
def test_the_same_value_of_two_months_or_two_subjects_is_two_figures(answer, reply):
    assert check(reply, answer)[1] == "ok"


def test_one_slot_said_twice_is_not_a_repeated_figure():
    judged = VS._judge("Compliance at HCG KR, Bangalore was {F1} in {P1}, and {F1} it stayed.", "stop", Q, MAIN)
    assert judged.verdict.reason != "repeated_figure"


# ---------- the first-sentence rescue ----------
# WHOLE passes every check, the soft ones too; each tail below is a second sentence.
SECOND_TOO_MANY = " Formulary drugs took {F2}."                    # a fifth F slot: too_many_figures
SECOND_WRONG = " HC06 had formulary compliance of {F1}."           # mismatched_pair, in the second sentence


@pytest.mark.parametrize("tail, reason", [(SECOND_TOO_MANY, "too_many_figures"),
                                          (SECOND_WRONG, "mismatched_pair"),
                                          (" Want the breakdown?", "style"),
                                          (" It was 98.4% in all.", "free_number")])
def test_a_two_sentence_reply_failing_only_in_its_second_sentence_says_its_first(tail, reason):
    reply = WHOLE + tail
    assert VS.review(reply, "stop", Q, MAIN) == (WHOLE_SAID, reason, VS.FIRST_SENTENCE)
    judged = VS._verdict(as_json(reply), "stop", Q, MAIN)
    assert judged.verdict == (WHOLE_SAID, reason, VS.FIRST_SENTENCE) and judged.figures == 4
    assert check(reply) == (None, reason)                          # check() judges the whole only


@pytest.mark.parametrize("reply, reason", [
    (WHOLE + " However, formulary drugs took {F2}.", "too_many_figures"),     # the dropped sentence qualifies
    (WHOLE + " Formulary drugs took {F2}, excluding returns.", "too_many_figures"),
    ("Formulary compliance at HCG KR, Bangalore was reported for {P1}. It was {F1}, with {F2}, {F3}, {F4} and {F5} "
     "hospitals.", "too_many_figures"),                                       # no F slot in the first sentence
    ("HC06 had formulary compliance of {F1} in {P1}. Spend rose {F3} to {F4} across {F5} hospitals, with {F2}.",
     "too_many_figures"),                                                     # the first sentence is at fault
    (TOP + " Spend rose {F3} to {F4} across {F5} hospitals.", "too_many_figures"),   # alone it is the top line
    (WHOLE + "\nFormulary drugs took {F2}.", "format"),                       # not plain sentences
    (WHOLE + " Formulary drugs took {F2}. Spend was {F7}.", "too_long"),      # three sentences
])
def test_the_first_sentence_is_not_said_alone_unless_every_condition_holds(reply, reason):
    assert VS.review(reply, "stop", Q, MAIN) == (None, reason, VS.FALLBACK)


def test_two_sentences_are_split_as_the_filled_reply_is_and_kept_as_written():
    assert VS._two_sentences("Spend was {F1}. {F2} of it was oncology.") == ("Spend was {F1}.",
                                                                             "{F2} of it was oncology.")
    assert VS._two_sentences("Spend was {F1}.  It rose {F2}!") == ("Spend was {F1}.", "It rose {F2}!")
    assert VS._two_sentences("Spend was {F1} vs. {F2} in {P1}.") is None
    assert VS._two_sentences("One. Two. Three.") is None


def test_a_rescued_first_sentence_is_said_and_logged_when_the_second_call_fails_too(on, monkeypatch, caplog):
    client = use_client(monkeypatch, FakeClient(steps=[(WHOLE + SECOND_TOO_MANY, "stop"), (FREE, "stop")]))
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.wait(VS.start(Q, MAIN), Q, MAIN) == WHOLE_SAID
    first, second = client.calls                                   # the whole reply is still corrected
    assert second["messages"][3]["content"] == VS.CORRECTION.format(
        problem=VS.CORRECTIONS["too_many_figures"], detail=" ({F1}, {F2}, {F3}, {F4})")
    assert "outcome=first_sentence reason=too_many_figures attempts=2 first_reason=too_many_figures" in caplog.text
    assert "figures=4" in caplog.text
    assert_clean(caplog.text)


def test_a_whole_second_reply_beats_a_rescued_first_sentence(on, monkeypatch):
    whole_too = "Formulary compliance at HCG KR, Bangalore in {P1} was {F1}, while out-of-formulary spend rose {F3}."
    said = VS.review(whole_too, "stop", Q, MAIN)
    assert said.outcome == VS.SPOKEN
    use_client(monkeypatch, FakeClient(steps=[(WHOLE + SECOND_TOO_MANY, "stop"), (whole_too, "stop")]))
    assert VS.wait(VS.start(Q, MAIN), Q, MAIN) == said.spoken


# =============================================================================================
# I. The second call and which verdict is said
# =============================================================================================
@pytest.mark.parametrize("checked, said", [(False, "no"), (True, "yes")])
def test_a_checked_and_an_unchecked_answer_are_summarised_alike(fake, caplog, checked, said):
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        pending = VS.start(Q, MAIN, checked=checked)
        assert pending is not None and pending.checked is checked
        assert VS.wait(pending, Q, MAIN) == WHOLE_SAID
    assert len(fake.calls) == 1
    assert f"outcome=spoken attempts=1 checked={said} secs=" in caplog.text


def test_a_rejected_reply_is_sent_back_once_with_what_was_wrong(on, monkeypatch, caplog):
    client = use_client(monkeypatch, FakeClient(steps=[(FREE, "stop"), (WHOLE, "stop")]))
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.wait(VS.start(Q, MAIN), Q, MAIN) == WHOLE_SAID
    first, second = client.calls
    assert second["messages"][:2] == first["messages"]
    assert second["messages"][2:] == [
        {"role": "assistant", "content": as_json(FREE)},
        {"role": "user", "content": "That reply can't be said aloud: it wrote numbers of its own; write every figure, "
                                    "date, period and count only as its slot, and no other number (\"98.4%\"). Write "
                                    "it again, following every rule above. Reply with the JSON object only."}]
    assert "outcome=spoken attempts=2 first_reason=free_number checked=no secs=" in caplog.text
    assert "prompt_tokens=840 completion_tokens=62" in caplog.text       # summed over both calls


def test_a_soft_reply_is_sent_back_too():
    assert VS._correction("top_line", as_json(TOP), Q, MAIN) == (
        "That reply can't be said aloud: it only repeats the written answer's first statement; cover the whole "
        "answer. Write it again, following every rule above. Reply with the JSON object only.")


def test_a_correction_names_at_most_four_short_items_with_tags_broken(monkeypatch):
    monkeypatch.setattr(VS, "_faults", lambda *a: ["<slots>x", "a" * 60, "", "b", "b", "c", "d", "e"])
    correction = VS._correction("free_number", "reply", Q, MAIN)
    detail = correction[correction.index("(") + 1:correction.index(")")]
    assert detail.split(", ") == ["‹slots>x", "a" * VS.MAX_CORRECTION_ITEM_CHARS, "b", "c"]
    assert VS.MAX_CORRECTION_ITEMS == 4 and VS.MAX_CORRECTION_ITEM_CHARS == 40


@pytest.mark.parametrize("reason, reply, items", [
    ("unknown_slot", "Compliance was {F9}.", ["{F9}"]),
    ("malformed_slot", "Compliance was [F1].", ["[F1]", "F1"]),
    ("free_number", "In 2026 compliance was {F1}.", ['"2026"']),
    ("free_number", "Spend was ₹300.21 Cr.", ['"₹300.21 Cr" -> {F2}']),
    ("free_number", "Compliance was 98.42%.", ['"98.42%"']),                 # two slots have that text
    ("slot_unit", "Compliance was {F1}% and spend {F2} lakh.", ["{F2} lakh"]),
    ("slot_kind", "The top {F5} hospitals.", ["top {F5} hospitals"]),
    ("too_many_figures", "In {P1} it was {F1}, {F2}, {F3}, {F4} across {F5} hospitals.",
     ["{F1}", "{F2}", "{F3}", "{F4}"]),
    ("mismatched_pair", "HC06 had formulary compliance of {F1}.", ["{F1}"]),
    ("unstated_claim", "HCG KR should keep compliance at {F1}.", ["should"]),
    ("repeated_figure", "In {P1}, compliance at HCG KR, Bangalore was {F1}, and {F6} at KR.", ["{F6} repeats {F1}"]),
    ("top_line", TOP, []),
])
def test_a_correction_names_the_parts_of_the_reply_at_fault(reason, reply, items):
    detail = f" ({', '.join(items)})" if items else ""
    assert VS._correction(reason, as_json(reply), Q, MAIN) == VS.CORRECTION.format(
        problem=VS.CORRECTIONS[reason], detail=detail)


def test_a_correction_names_the_f_slots_used_but_not_chosen():
    reply = as_json(WHOLE, figures=["F3", "F4"])
    assert VS._correction("unchosen_figure", reply, Q, MAIN) == VS.CORRECTION.format(
        problem=VS.CORRECTIONS["unchosen_figure"], detail=" ({F1}, {F5})")


def test_an_empty_reply_is_asked_again_with_no_assistant_turn(on, monkeypatch):
    client = use_client(monkeypatch, FakeClient(steps=[("  ", "stop"), (WHOLE, "stop")]))
    assert VS.wait(VS.start(Q, MAIN), Q, MAIN) == WHOLE_SAID
    first, second = client.calls
    assert second["messages"] == first["messages"] and len(first["messages"]) == 2


@pytest.mark.parametrize("error", [408, 500, 503, httpx.ConnectError("connection refused"),
                                   httpx.RemoteProtocolError("server disconnected")])
def test_a_quick_error_that_may_clear_is_asked_again(on, monkeypatch, caplog, error):
    client = use_client(monkeypatch, FakeClient(steps=[error, (WHOLE, "stop")]))
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.wait(VS.start(Q, MAIN), Q, MAIN) == WHOLE_SAID
    first, second = client.calls
    assert second["messages"] == first["messages"]
    assert "outcome=spoken attempts=2 first_reason=model_error" in caplog.text


@pytest.mark.parametrize("step", [
    httpx.ReadTimeout("timed out"),               # the call was cut at the budget: nothing is left
    httpx.ConnectTimeout("timed out"),
    429,                                          # rate limited
    404,                                          # a missing deployment stays missing
    400,                                          # a question the service's filter refused
    (WHOLE, "content_filter"),                    # filtered
])
def test_no_second_call_after_a_timeout_a_refusal_or_a_filtered_reply(on, monkeypatch, step):
    client = use_client(monkeypatch, FakeClient(steps=[step, (WHOLE, "stop")]))
    assert VS.wait(VS.start(Q, MAIN), Q, MAIN) is None
    assert len(client.calls) == 1


def test_no_second_call_without_enough_time_left(on, monkeypatch):
    monkeypatch.setattr(VS, "SECOND_CALL_MIN_LEFT_S", VS.VOICE_SUMMARY_BUDGET_S + 1)
    client = use_client(monkeypatch, FakeClient(steps=[(TOP, "stop"), (WHOLE, "stop")]))
    assert VS.wait(VS.start(Q, MAIN), Q, MAIN) == TOP_SAID          # the soft reply is all there is
    assert len(client.calls) == 1


def test_a_dropped_summary_makes_no_second_call(on, monkeypatch):
    gate, release = threading.Event(), threading.Event()

    def ask(question, answer, timeout, history=None):
        calls.append(history)
        gate.set()
        release.wait(5)
        return as_json(TOP), "stop", usage()

    calls: list = []
    monkeypatch.setattr(VS, "_ask", ask)
    pending = VS.start(Q, MAIN)
    assert gate.wait(5)
    VS.cancel(pending)                       # a later answer arrived while the first call ran
    release.set()
    pending.future.result(5)
    assert calls == [None] and pending.progress.best.outcome == VS.SOFT


def test_each_call_gets_what_is_left_less_the_review_reserve(on, monkeypatch):
    now = [100.0]
    client = use_client(monkeypatch, FakeClient(steps=[(FREE, "stop"), (WHOLE, "stop")]))
    handle = client.handle

    def slow_handle(request):                # each call takes one second of the clock
        reply = handle(request)
        now[0] += 1.0
        return reply

    client.handle = slow_handle
    monkeypatch.setattr(VS, "_clock", lambda: now[0])
    progress = VS._Progress()
    VS._run(Q, MAIN, 105.0, progress)
    assert [round(kw["timeout"], 6) for kw in client.calls] == [VS.FIRST_CALL_TIMEOUT_S, 4.0 - VS.REVIEW_RESERVE_S]
    assert progress.attempts == 2 and progress.reasons == ["free_number", "ok"] and progress.best.outcome == VS.SPOKEN


def test_a_first_reply_that_takes_its_whole_timeout_still_leaves_the_second_call_its_time(on, monkeypatch):
    now = [100.0]
    client = use_client(monkeypatch, FakeClient(steps=[(FREE, "stop"), (WHOLE, "stop")]))
    handle = client.handle

    def slow_handle(request):                # each call takes its whole timeout, and still returns
        reply = handle(request)
        now[0] += client.calls[-1]["timeout"]
        return reply

    client.handle = slow_handle
    monkeypatch.setattr(VS, "_clock", lambda: now[0])
    progress = VS._Progress()
    VS._run(Q, MAIN, 100.0 + VS.VOICE_SUMMARY_BUDGET_S, progress)
    assert len(client.calls) == 2 and progress.best.outcome == VS.SPOKEN
    assert client.calls[1]["timeout"] == pytest.approx(VS.SECOND_CALL_MIN_LEFT_S)


def test_every_reason_a_check_gives_has_a_correction():
    sources = (inspect.getsource(VS._verdict) + inspect.getsource(VS._judge) + inspect.getsource(VS._soft)
               + inspect.getsource(V.parse))
    reasons = set(re.findall(r'_no\("(\w+)"', sources)) | set(re.findall(r'return "(\w+)"', sources)) \
        | set(re.findall(r'_faulty\(text, "(\w+)"', sources)) | set(re.findall(r'\("(\w+)", voice_attribution', sources))
    assert {"unknown_slot", "malformed_slot", "slot_unit", "slot_kind", "free_number", "mismatched_pair",
            "direction", "rank", "too_long_spoken", "top_line", "thin", "not_json", "unchosen_figure",
            "repeated_figure"} <= reasons
    assert reasons - {"filtered", "empty"} == set(VS.CORRECTIONS)
    for words in VS.CORRECTIONS.values():
        assert not words.endswith(".")       # CORRECTION adds the detail, then the full stop


def test_a_whole_reply_ranks_above_a_soft_one_and_the_later_attempt_wins_a_tie():
    assert VS._OUTCOME_RANK == {VS.SPOKEN: 3, VS.FIRST_SENTENCE: 2, VS.SOFT: 1}
    assert not hasattr(VS, "FIRST_CLAUSE")
    progress = VS._Progress()
    progress.offer(VS.Verdict("soft.", "top_line", VS.SOFT), 1)
    progress.offer(VS.Verdict("softer.", "thin", VS.SOFT), 1)
    assert progress.best.spoken == "softer."
    progress.offer(VS.Verdict(None, "free_number", VS.FALLBACK))
    assert progress.best.spoken == "softer."
    progress.offer(VS.Verdict("first.", "too_many_figures", VS.FIRST_SENTENCE), 2)
    assert progress.best.spoken == "first."
    progress.offer(VS.Verdict("soft again.", "thin", VS.SOFT), 1)
    assert progress.best.spoken == "first."
    progress.offer(VS.Verdict("whole.", "ok", VS.SPOKEN), 3)
    progress.offer(VS.Verdict("first again.", "too_long", VS.FIRST_SENTENCE), 1)
    assert progress.best.spoken == "whole." and progress.figures == 3


def test_a_second_call_that_stalls_past_the_deadline_leaves_the_first_attempts_best(on, monkeypatch, caplog):
    # The second call never returns: the job stops waiting for it CALL_GRACE_S past its own
    # timeout, before the deadline, and says the first attempt's verdict.
    monkeypatch.setattr(VS, "VOICE_SUMMARY_BUDGET_S", 0.8)
    monkeypatch.setattr(VS, "SECOND_CALL_MIN_LEFT_S", 0.3)
    monkeypatch.setattr(VS, "MIN_CALL_S", 0.05)
    hold = threading.Event()
    client = use_client(monkeypatch, FakeClient(steps=[(TOP, "stop"), (WHOLE, "stop")], hold=hold))
    try:
        with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
            pending = VS.start(Q, MAIN)
            assert VS.wait(pending, Q, MAIN) == TOP_SAID
    finally:
        hold.set()
    assert pending.future.done() and len(client.calls) == 2
    assert pending.progress.reasons == ["top_line", "stalled"]
    assert "outcome=soft reason=top_line attempts=2 first_reason=top_line checked=no secs=" in caplog.text


def test_a_first_call_that_times_out_falls_back_at_once(fake, caplog):
    fake.fail = httpx.ReadTimeout("timed out")
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        started = time.monotonic()
        assert VS.wait(VS.start(Q, MAIN), Q, MAIN) is None
        assert time.monotonic() - started < VS.VOICE_SUMMARY_BUDGET_S / 5      # not the deadline
    assert len(fake.calls) == 1 and fake.calls[0]["timeout"] == VS.FIRST_CALL_TIMEOUT_S
    assert "outcome=fallback reason=timeout attempts=1 checked=no" in caplog.text


def test_two_rejected_replies_fall_back_as_soon_as_the_second_is_checked(on, monkeypatch, caplog):
    client = use_client(monkeypatch, FakeClient(steps=[(FREE, "stop"), (FREE, "stop")]))
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        started = time.monotonic()
        assert VS.wait(VS.start(Q, MAIN), Q, MAIN) is None
        assert time.monotonic() - started < VS.VOICE_SUMMARY_BUDGET_S / 5
    assert len(client.calls) == 2
    assert "outcome=fallback reason=free_number attempts=2 first_reason=free_number" in caplog.text


# ---------- reading the answer: once, before the first call, and quickly ----------
def test_the_answer_is_slotted_and_read_once_for_every_review():
    V.slot_answer.cache_clear()
    A.read_answer.cache_clear()
    VS.review(WHOLE, "stop", Q, MAIN)
    VS.review(TOP, "stop", Q, MAIN)
    assert V.slot_answer.cache_info().misses == 1 and A.read_answer.cache_info().misses == 1
    assert A.read_answer.cache_info().hits >= 1


def test_the_read_of_the_largest_answer_is_quick():
    largest = max(ALL_ANSWERS, key=len)
    V.slot_answer.cache_clear()
    A.read_answer.cache_clear()
    started = time.perf_counter()
    A.read_answer(V.slot_answer(largest))
    assert time.perf_counter() - started < READ_TEST_LIMIT_S


def test_importing_the_module_builds_no_prompt(monkeypatch):
    def no_map(_text):
        raise AssertionError("the hospital map was read at import")

    monkeypatch.setattr(hospitals, "named", no_map)
    spec = importlib.util.spec_from_file_location("voice_summary_fresh", VS.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    assert module._system_prompt.cache_info().currsize == 0


# ---------- J. the log ----------
def test_nothing_sensitive_is_logged(fake, monkeypatch, caplog):
    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_summary"):
        assert VS.wait(VS.start(Q, MAIN), Q, MAIN) == WHOLE_SAID
        for reply in [(WHOLE, "length", usage()), (FREE, "stop", usage()),
                      ("HC06 had formulary compliance of {F1}.", "stop", usage())]:
            fake.reply = reply
            assert VS.wait(VS.start(Q, MAIN), Q, MAIN) is None

        def broken(*_a, **_k):
            raise ValueError(FAILURE)

        monkeypatch.setattr(VS, "_judge", broken)
        fake.reply = (WHOLE, "stop", usage())
        assert VS.wait(VS.start(Q, MAIN), Q, MAIN) is None
    text = caplog.text
    assert re.search(r"outcome=spoken attempts=1 checked=no secs=\d+\.\d\d read_ms=\d+ words=\d+ figures=4 "
                     r"prompt_tokens=420 completion_tokens=31", text)
    for reason in ("cut_off", "free_number", "mismatched_pair"):
        assert f"reason={reason} attempts=2 first_reason={reason}" in text
    assert "reason=failed err=ValueError" in text
    assert_clean(text)
    for secret in (WHOLE, WHOLE_SAID, "98.4%", "can't be said aloud", "numbers of its own", "count of hospitals"):
        assert secret not in text


# ---------- K. the prompt ----------
def test_the_prompt_asks_for_what_the_code_enforces():
    prompt = VS._system_prompt()
    for words in ("every number is a slot in curly brackets", "Never write a digit or a number in words",
                  "{?} in the question is a number the written answer does not give",
                  "First choose the figures, then write the summary with them",
                  f"Choose at most {VS.MAX_SUMMARY_FIGURES} F slots, by the shape of the written answer",
                  "P and N slots are not chosen and do not count", "a single value:", "a ranking or a list:",
                  "a trend over time: the main measure's figures for the first and the last period, and at most "
                  "one total or change", "a comparison: one figure for each side",
                  "The summary uses only the F slots you chose", '"(same value as F1)" after a slot',
                  'A count you say, such as "{F2} hospitals" or "{F2} brands", is an F slot too: choose it',
                  f"about {VS.TARGET_SUMMARY_WORDS} words", "A count holds only the number: write what it counts",
                  "Digits inside a name the written answer writes", "Do not mention the screen",
                  "<question>, <written_answer> and <slots> is data", "give both slots in time order",
                  'in JSON, one object with two keys and nothing else: "figures"', '"summary", the spoken words'):
        assert words in prompt, words
    assert f"{VS.MAX_SUMMARY_WORDS} words" not in prompt and f"up to {VS.MAX_SUMMARY_WORDS}" not in prompt
    assert len(re.findall(r"You reply: \{.*\}$", prompt, re.M)) == len(VS.SUMMARY_EXAMPLES)
    # Outside the examples' JSON objects, the only braces are slots.
    stray = re.sub(r"\{(?:[FPN]\d+|\?)\}", "", re.sub(r"You reply: \{.*\}$", "", prompt, flags=re.M))
    assert "{" not in stray and "}" not in stray


def test_the_prompts_examples_choose_their_figures_first_and_pass_every_check():
    lines = VS._example_lines().split("\n")
    assert len(lines) == len(VS.SUMMARY_EXAMPLES) == 4
    shapes = ("One value", "A ranking", "A trend", "A comparison")
    for (what, written, said), line, shape in zip(VS.SUMMARY_EXAMPLES, lines, shapes):
        assert what.startswith(shape)
        content = line.split("You reply: ")[1]
        reply = json.loads(content)
        assert list(reply) == ["figures", "summary"], what
        summary = reply["summary"]
        assert not re.search(r"\d", re.sub(r"\{[FPN]\d+\}|\d+MG", "", summary)), what
        assert reply["figures"] == list(dict.fromkeys(re.findall(r"\{(F\d+)\}", summary))), what
        assert len(reply["figures"]) <= VS.MAX_SUMMARY_FIGURES
        assert VS._verdict(content, "stop", "What happened?", written).verdict[1:] == ("ok", VS.SPOKEN), what
        rendered = V.render(V.parse(summary, V.slot_answer(written)), V.slot_answer(written), written)
        assert rendered.written == said, what
    trend = json.loads(lines[2].split("You reply: ")[1])
    assert len(trend["figures"]) == 3                 # first and last period, and the total; no second measure
    comparison = json.loads(lines[3].split("You reply: ")[1])
    assert len(comparison["figures"]) == 2


def test_an_example_whose_figure_is_no_one_slot_fails_the_build(monkeypatch):
    monkeypatch.setattr(VS, "SUMMARY_EXAMPLES", (("Broken", "Spend was ₹5 L and ₹5 L.", "Spend was ₹5 L."),))
    with pytest.raises(ValueError, match="Broken"):
        VS._example_lines()


# =============================================================================================
# L. The live answer shapes (rebuilt with made-up figures and products)
# =============================================================================================
# 2026-11-29 (samples5): (a) one value with its costs and an offer; (b) a top-5 list with the
# hospital's total and an offer; (c) a three-month trend with a total and an average; (d) the same
# for another hospital; (e) the lowest hospital, "This hospital also had ..."; (f) one value with
# its share of the total drug cost.
L3_A_Q = "What was formulary compliance at HCG KR Bangalore in August 2026?"
L3_A = ("Formulary compliance at HCG KR, Bangalore in Aug-26 was **97.35%**, calculated using HCG's pooled method.\n\n"
        "This means that 97.35% of the drug cost was spent on formulary items. The out-of-formulary drug cost was "
        "₹14.20 L, out of a total drug cost of ₹5.36 Cr.\n\n"
        "| Metric | Value |\n|---|---|\n| Compliance | 97.35% |\n| Out-of-formulary cost | ₹14.20 L |"
        "\n\nWould you like to see the breakdown by brand, or see the trend over Jun–Aug 2026?")
L3_B_Q = "Top 5 out-of-formulary brands by margin missed in Aug-26"
L3_B = ("In Aug-26, the top 5 out-of-formulary brands by margin missed at HCG KR, Bangalore were:\n\n"
        "1. **ZAVIEDGE 2GM/0.5MG INJ VIAL**: ₹4.87 L margin missed, 61.20% of potential margin, suggested alternative: "
        "XAVITAZ 2GM INJ VIAL.\n"
        "2. **BETAREL 80MG INJ VIAL**: ₹2.41 L margin missed, 52.30% of potential margin, suggested alternative: "
        "DELTAREL 80MG INJ VIAL.\n"
        "3. **CORTEXIN 400MG INJ VIAL**: ₹2.12 L margin missed, 47.75% of potential margin, suggested alternative: "
        "EPSICORT 400MG INJ VIAL.\n"
        "4. **DURAFEN 100MG TAB**: ₹1.33 L margin missed, 39.00% of potential margin, suggested alternative: "
        "FENOGEN 100MG TAB.\n"
        "5. **LIPOCORE 40MG TAB**: ₹0.98 L margin missed, 35.10% of potential margin, suggested alternative: "
        "LIPOGEN 40MG TAB.\n\n"
        "Overall, the total margin missed at HCG KR, Bangalore was ₹28.64 L, which represents 29.85% of the "
        "potential margin.\n\n"
        "Would you like to explore this further by vendor, or see the trend over Jun–Aug 2026?")
L3_C_Q = "How has out-of-formulary spend trended over the last six months?"
L3_C = ("Over the last three months (Jun–Aug 2026), out-of-formulary spend at HCG KR, Bangalore has shown an "
        "increasing trend:\n\n"
        "- **Jun 2026**: ₹10.35 L (compliance: 98.01%)\n"
        "- **Jul 2026**: ₹9.69 L (compliance: 98.12%)\n"
        "- **Aug 2026**: ₹16.39 L (compliance: 97.35%)\n\n"
        "The total out-of-formulary spend over this period was ₹36.43 L, averaging ₹12.14 L a month.\n\n"
        "| Month | Spend |\n|---|---|\n| Jun 2026 | ₹10.35 L |\n| Jul 2026 | ₹9.69 L |\n| Aug 2026 | ₹16.39 L |")
L3_D_Q = "And for HCG DR?"
L3_D = ("At HCG DR, Bangalore, out-of-formulary spend has trended as follows over the last three months "
        "(Jun–Aug 2026):\n\n"
        "- **Jun 2026**: ₹1.64 L (compliance: 98.61%)\n"
        "- **Jul 2026**: ₹1.92 L (compliance: 98.40%)\n"
        "- **Aug 2026**: ₹2.25 L (compliance: 98.15%)\n\n"
        "The total out-of-formulary spend over this period was ₹5.81 L.\n\n"
        "| Month | Spend |\n|---|---|\n| Jun 2026 | ₹1.64 L |\n| Jul 2026 | ₹1.92 L |\n| Aug 2026 | ₹2.25 L |")
L3_E_Q = "Which hospital had the lowest formulary compliance in August 2026?"
L3_E = ("In Aug-26, the hospital with the lowest formulary compliance was HCG Hospitals, Bhavnagar (hospital code "
        "HC22), with a compliance rate of 77.00%.\n\n"
        "This hospital also had an out-of-formulary drug cost of ₹19.06 L.\n\n"
        "| Hospital | Compliance | Out-of-formulary cost |\n|---|---|---|\n"
        "| HCG Hospitals, Bhavnagar | 77.00% | ₹19.06 L |\n| HCG Ranchi | 81.30% | ₹12.74 L |\n"
        "| HCG Indore | 83.45% | ₹7.10 L |\n\n"
        "Would you like to explore the reasons behind the low compliance?")
L3_F_Q = "What was the out-of-formulary spend at HCG KR Bangalore in August 2026?"
L3_F = ("In Aug-26, HCG KR, Bangalore had an out-of-formulary drug cost of ₹16.39 L, which accounted for 1.58% of its "
        "total drug cost of ₹10.61 Cr.\n\nFormulary compliance was 98.42% in the same month.\n\n"
        "| Metric | Value |\n|---|---|\n| Out-of-formulary cost | ₹16.39 L |\n| Total drug cost | ₹10.61 Cr |")
# What the model would write, in slot form: the whole answer in about 35 words.
L3 = {
    "a": ("In {P1}, formulary compliance at HCG KR, Bangalore was {F1}, with an out-of-formulary drug cost of {F3} "
          "out of a total drug cost of {F4}.", L3_A_Q, L3_A),
    "b": ("In {P1}, the top {N1} out-of-formulary brands by margin missed at HCG KR, Bangalore were led by "
          "ZAVIEDGE 2GM/0.5MG INJ VIAL at {F1}, followed by BETAREL 80MG INJ VIAL at {F3}. Overall, the total margin "
          "missed was {F11}.", L3_B_Q, L3_B),
    "c": ("Over the last {P1} months ({P2}), out-of-formulary spend at HCG KR, Bangalore increased from {F1} in {P3} "
          "to {F5} in {P5}, with a total of {F7}.", L3_C_Q, L3_C),
    "d": ("At HCG DR, Bangalore, out-of-formulary spend rose from {F1} in {P3} to {F5} in {P5} over the last {P1} "
          "months, with a total of {F7}, while compliance was {F6} in {P5}.", L3_D_Q, L3_D),
    "e": ("In {P1}, HCG Hospitals, Bhavnagar had the lowest formulary compliance at {F1}, and this hospital also "
          "had an out-of-formulary drug cost of {F2}.", L3_E_Q, L3_E),
    "f": ("In {P1}, HCG KR, Bangalore had an out-of-formulary drug cost of {F1}, which was {F2} of its total drug "
          "cost of {F3}, with formulary compliance of {F4}.", L3_F_Q, L3_F),
}

# 2026-11-28 (samples4), as rebuilt then with other hospitals.
LIVE2_A_Q = "What was formulary compliance at HCG Ongole in July 2026?"
LIVE2_A = ("In Jul-26, formulary compliance at HCG Ongole was **96.84%**.\n\n"
           "This means that 96.84% of the drug cost was spent on formulary items, with only ₹7.42 L spent on "
           "out-of-formulary drugs out of a total drug cost of ₹2.35 Cr.\n\n"
           "Oncology compliance was even higher at **98.10%**, while non-oncology compliance stood at **93.60%**.")
LIVE2_B_Q = "Top 5 out-of-formulary brands by margin missed in Jul-26"
LIVE2_B = ("In Jul-26, the top 5 out-of-formulary brands by margin missed were:\n\n"
           "1. **ALPHAMAB 2GM/0.5MG INJ VIAL**: ₹4.87 L missed (61.20% of potential margin), suggested alternative: "
           "GAMMAZOL 1GM INJ VIAL.\n"
           "2. **BETAREL 80MG INJ VIAL**: ₹2.41 L missed (52.30%), suggested alternative: DELTAREL 80MG INJ VIAL.\n"
           "3. **CORTEXIN 400MG INJ VIAL**: ₹2.12 L missed (47.75%), suggested alternative: EPSICORT 400MG INJ VIAL.\n"
           "4. **DURAFEN 100MG TAB**: ₹1.33 L missed (39.00%), suggested alternative: FENOGEN 100MG TAB.\n"
           "5. **LIPOCORE 40MG TAB**: ₹0.98 L missed (35.10%), suggested alternative: LIPOGEN 40MG TAB.\n\n"
           "Across all hospitals, the total margin missed was ₹28.64 L, which represents 29.85% of the potential "
           "margin.\n\nWould you like to explore this further by hospital or vendor?")
LIVE2_C_Q = "How has out-of-formulary spend trended over the last six months?"
LIVE2_C = ("Over the last three months (May–Jul 2026), out-of-formulary spend has shown a slight upward trend:\n\n"
           "- **May 2026**: ₹64.20 L (compliance: 97.40%)\n"
           "- **Jun 2026**: ₹71.85 L (compliance: 97.15%)\n"
           "- **Jul 2026**: ₹80.31 L (compliance: 96.92%)\n\n"
           "While formulary compliance remains high, the out-of-formulary spend has increased by 25.1% from May to "
           "July, reaching ₹80.31 L in July.\n\nThis suggests a growing reliance on non-formulary items.")
LIVE2_D_Q = "And for HCG Vizag?"
LIVE2_D = ("At HCG Vizag, formulary compliance has remained consistently high over the last three months "
           "(May–Jul 2026):\n\n"
           "- **May 2026**: 97.84% compliance, ₹2.15 L spent on out-of-formulary drugs.\n"
           "- **Jun 2026**: 98.06% compliance, ₹1.92 L spent on out-of-formulary drugs.\n"
           "- **Jul 2026**: 98.47% compliance, ₹1.48 L spent on out-of-formulary drugs.\n\n"
           "The compliance percentage has improved slightly over the months, with July showing the highest "
           "compliance rate.")
LIVE2_E_Q = "Which hospital had the lowest formulary compliance in July 2026?"
LIVE2_E = ("In Jul-26, the hospital with the lowest formulary compliance was HCG Ranchi (HC17), with a compliance rate "
           "of 81.30% and an out-of-formulary drug cost of ₹12.74 L.\n\n"
           "This indicates significant room for improvement in adhering to the formulary guidelines at this site.\n\n"
           "Other hospitals with similarly low compliance include HCG Indore (83.45%) and HCG Jaipur (84.10%).\n\n"
           "Would you like to explore the reasons behind the low compliance?")
LIVE2 = {
    "a": ("In {P1}, formulary compliance at HCG Ongole was {F1}, with an out-of-formulary drug cost of {F3}.",
          LIVE2_A_Q, LIVE2_A),
    "a-second": ("In {P1}, formulary compliance at HCG Ongole was {F1}, with {F3} spent on out-of-formulary drugs "
                 "out of a total drug cost of {F4}.", LIVE2_A_Q, LIVE2_A),
    "b": ("In {P1}, the top {N1} out-of-formulary brands by margin missed were ALPHAMAB 2GM/0.5MG INJ VIAL at {F1}, "
          "with GAMMAZOL 1GM INJ VIAL as the suggested alternative, and BETAREL 80MG INJ VIAL at {F3}, with DELTAREL "
          "80MG INJ VIAL as the suggested alternative. Across all hospitals, the total margin missed was {F11}.",
          LIVE2_B_Q, LIVE2_B),
    "c": ("Over the last {P1} months ({P2}), out-of-formulary spend increased from {F1} in {P3} to {F5} in {P5}, with "
          "an increase of {F7}, while compliance was {F6} in July.", LIVE2_C_Q, LIVE2_C),
    "d": ("At HCG Vizag, formulary compliance was {F1} in {P3} and {F5} in {P5}, while out-of-formulary drug spending "
          "was {F2} in {P3} and {F6} in {P5}.", LIVE2_D_Q, LIVE2_D),
    "e": ("In {P1}, the hospital with the lowest formulary compliance was HCG Ranchi (HC17), with a compliance rate "
          "of {F1} and an out-of-formulary drug cost of {F2}. Other hospitals with low compliance include HCG Indore "
          "at {F3} and HCG Jaipur at {F4}.", LIVE2_E_Q, LIVE2_E),
}
SHAPES = {**{f"29-{k}": v for k, v in L3.items()}, **{f"28-{k}": v for k, v in LIVE2.items()}}
ALL_ANSWERS = sorted({answer for _reply, _question, answer in SHAPES.values()} | {MAIN, WINDOW, EXCLUDING})


@pytest.mark.parametrize("name", list(SHAPES))
def test_each_live_shape_is_spoken_whole_with_the_answers_own_figure_words(name):
    reply, question, answer = SHAPES[name]
    assert S.needs_summary(answer)
    slotted = V.slot_answer(answer)
    spoken = V.render(V.parse(reply, slotted), slotted, answer).spoken
    assert VS.review(reply, "stop", question, answer) == (spoken, "ok", VS.SPOKEN)
    for use in V.parse(reply, slotted).uses:
        assert slotted.slot(use.id).said in spoken
    assert S.speakable(spoken, answer)
    assert len(spoken.split()) <= VS.MAX_SUMMARY_SPOKEN_WORDS


@pytest.mark.parametrize("answer", ALL_ANSWERS)
def test_the_slot_invariants_hold_for_every_live_shape(answer):
    from tests.test_voice_slots import assert_invariants
    assert_invariants(answer)


@pytest.mark.parametrize("name, swapped, reason", [
    ("29-a", ("{F3}", "{F4}"), "mismatched_pair"),            # the out-of-formulary and total drug costs
    ("29-b", ("{F1}", "{F3}"), "mismatched_pair"),            # the first and second brands' figures
    ("29-c", ("{F1} in {P3}", "{F5} in {P5}"), "direction"),  # the movement's ends: out of time order
    ("29-c", ("{F1}", "{F5}"), "mismatched_pair"),            # each end's figure with the other's month
    ("29-d", ("{F5}", "{F7}"), "mismatched_pair"),            # the window's total said for one month
    ("29-e", ("{F1}", "{F2}"), "mismatched_pair"),            # compliance and cost
    ("29-f", ("{F2}", "{F4}"), "mismatched_pair"),            # the share and the compliance
    ("28-b", ("{F1}", "{F3}"), "mismatched_pair"),
    ("28-d", ("{F2}", "{F6}"), "mismatched_pair"),            # May's and July's spend
    ("28-e", ("{F3}", "{F4}"), "mismatched_pair"),            # the two other hospitals
])
def test_the_live_shapes_reject_each_swap(name, swapped, reason):
    reply, question, answer = SHAPES[name]
    a, b = swapped
    swap = reply.replace(a, "\0").replace(b, a).replace("\0", b)
    assert VS.check(swap, "stop", question, answer) == (None, reason)


# Review of 2026-11-30: replies whose slots are paired by order (names after the slots, periods
# after the slots, a second measure "respectively"), and two windows of different length.
REVIEW_SHAPES = {
    "names-after": ("In {P1}, compliance was {F1} and {F3} at HCG Jaipur and HCG Indore respectively.", Q,
                    "In Aug-26, HCG Jaipur had formulary compliance of 84.10% and an out-of-formulary drug cost of "
                    "₹5.20 L. HCG Indore had formulary compliance of 83.45% and an out-of-formulary drug cost of "
                    "₹6.10 L."),
    "periods-after": ("Out-of-formulary spend at HCG Jaipur was {F1} and {F3} in {P1} and {P3} respectively.", Q,
                      "Out-of-formulary spend at HCG Jaipur was ₹1.64 L in Jun 2026, ₹2.10 L in Jul 2026 and "
                      "₹3.05 L in Aug 2026."),
    "respectively": ("In {P1}, formulary compliance was {F1} at HCG KR, Bangalore and {F2} at HCG Ongole, while "
                     "out-of-formulary spend was {F3} and {F4} respectively.", Q,
                     "In Aug-26, formulary compliance was 98.42% at HCG KR, Bangalore and 96.84% at HCG Ongole. "
                     "Out-of-formulary spend was ₹16.39 L at HCG KR, Bangalore and ₹7.42 L at HCG Ongole."),
    "two-windows": ("Over the last {P1} months ({P2}), out-of-formulary spend at HCG Jaipur was {F1}.", Q,
                    "At HCG Jaipur, over the last 3 months (Jun–Aug 2026) out-of-formulary spend was ₹5.20 L, and "
                    "over the last 6 months (Mar–Aug 2026) it was ₹9.10 L."),
}


@pytest.mark.parametrize("name, swapped, reason", [
    ("names-after", ("{F1}", "{F3}"), "mismatched_pair"),
    ("names-after", ("HCG Jaipur", "HCG Indore"), "mismatched_pair"),
    ("periods-after", ("{F1}", "{F3}"), "mismatched_pair"),
    ("periods-after", ("{P1}", "{P3}"), "mismatched_pair"),
    ("respectively", ("{F3}", "{F4}"), "mismatched_pair"),
    ("two-windows", ("{P1} months ({P2})", "{P3} months ({P4})"), "mismatched_pair"),
])
def test_the_review_shapes_reject_each_swap(name, swapped, reason):
    reply, question, answer = REVIEW_SHAPES[name]
    assert VS.check(reply, "stop", question, answer) == (VS.review(reply, "stop", question, answer).spoken, "ok")
    a, b = swapped
    if b not in reply:                       # a part the reply does not write: replaced, not swapped
        swap = reply.replace(a, b)
    else:
        swap = reply.replace(a, "\0").replace(b, a).replace("\0", b)
    assert VS.check(swap, "stop", question, answer) == (None, reason)


def _compatible(sources, a, b):
    sa, sb = sources[a], sources[b]
    for kind in A.NAMED:
        x, y = getattr(sa, kind), getattr(sb, kind)
        if A._specific(x) and A._specific(y) and not A._meet(kind, x, y):
            return False
        if (x == A.GROUP) != (y == A.GROUP) and A._specific(x if y == A.GROUP else y):
            return False
    if A._measure_conflict(sa.measure, sb.measure):
        return False
    return not (isinstance(sa.period, frozenset) and isinstance(sb.period, frozenset)
                and not any(p.months == q.months for p in sa.period for q in sb.period))


def _first_sentence_kept(verdict, swap, reply):
    """True when `verdict` says the swapped reply's first sentence alone (the rescue) and that
    sentence is the original reply's: the swap is only in the sentence that is not said."""
    if verdict.outcome != VS.FIRST_SENTENCE:
        return False
    return VS._two_sentences(swap)[0] == VS._two_sentences(reply)[0]


@pytest.mark.parametrize("name", list(SHAPES) + list(REVIEW_SHAPES))
def test_swap_fuzz_every_other_slot_of_the_same_kind_is_rejected_unless_it_is_the_same_figure(name):
    # L2: each F slot the reply uses, swapped with (or replaced by) every other F slot of its
    # family, and each month slot replaced by every other month: rejected, unless the two slots'
    # sources agree on every kind both know (a table's copy of the same figure); then it passes.
    # A swap only in the second sentence may leave the first said alone (the rescue): the
    # swapped slot is then never said.
    reply, question, answer = {**SHAPES, **REVIEW_SHAPES}[name]
    slotted = V.slot_answer(answer)
    sources = A.read_answer(slotted).sources
    used = sorted(set(re.findall(r"\{(F\d+)\}", reply)))
    for x in used:
        for y in [s.id for s in slotted.slots if s.kind == "F" and not s.hidden]:
            if y == x or slotted.slot(y).family != slotted.slot(x).family:
                continue
            if y in used:
                swap = reply.replace("{%s}" % x, "\0").replace("{%s}" % y, "{%s}" % x).replace("\0", "{%s}" % y)
            else:
                swap = reply.replace("{%s}" % x, "{%s}" % y)
            verdict = VS.review(swap, "stop", question, answer)
            same = all(getattr(sources[x], k) == getattr(sources[y], k) for k in (*A.NAMED, "period", "measure"))
            if same:
                assert verdict.outcome != VS.FALLBACK, (x, y)
            elif verdict.outcome != VS.FALLBACK and not _first_sentence_kept(verdict, swap, reply):
                assert _compatible(sources, x, y), (x, y)
    for x in sorted(set(re.findall(r"\{(P\d+)\}", reply))):
        if slotted.slot(x).family != "month":
            continue
        for y in [s for s in slotted.slots if s.family == "month" and s.months != slotted.slot(x).months]:
            swap = reply.replace("{%s}" % x, "{%s}" % y.id)
            verdict = VS.review(swap, "stop", question, answer)
            assert verdict.outcome == VS.FALLBACK or _first_sentence_kept(verdict, swap, reply), (x, y.id)
