"""One live voice conversation: the browser's socket on one side, Azure Voice Live on the other.

    browser  <-- /ai/voice-live/socket (app/api/voice_live_ws.py) -->  Conversation  <-- WebSocket -->  Voice Live
                                                                           |
                                                     chat_service.start_turn(..., voice=True)

The browser sends its microphone (PCM16, 16 kHz) and control messages; Voice Live listens, decides
when the user has finished, talks back and calls tools. A data question is a tool call
(ask_hcg_analytics): it runs as a chat turn in the chat the browser has open, exactly as a typed
question does (chat_service.TurnRunner with voice=True), so its steps, answer, charts, table,
badge and follow-ups reach the screen through the browser's own chat code and the same reply is
saved. Its spoken words come from voice_reply.SpokenTurn (the answer's checked summary, else its
first statement), said by Voice Live as a pre-generated message, so the wording is exact.

The protocol with the browser (text frames are JSON, binary frames are audio):

  browser -> server  start {ticket} (read by the route), audio (binary), turn_ack {turn, accepted,
                     session_id, context}, cancel {turn}, played {replies: [{reply, ms}]},
                     playback_idle {reply}, stop, end
  server -> browser  ready, unavailable {reason}, user_speaking, user_stopped, user_transcript
                     {text}, reply_start {reply}, audio (binary, PCM16 24 kHz), reply_audio_done
                     {reply}, assistant_transcript {reply, text}, reply_end {reply, status},
                     playback_stop {reply}, turn_start {turn, question}, turn_event {turn, event},
                     turn_end {turn, outcome}, ended {reason}

Conversation is an actor. Readers (the browser, Voice Live, each turn's runner, a clock) only put
what they read into one queue; one coroutine, _dispatch, owns all the state and never waits on
anyone: what it sends goes into two outboxes that their own writers drain. To the browser, a
reply's markers (reply_start, reply_audio_done, assistant_transcript, reply_end) travel in order
with its audio; every other message goes ahead of them, user_speaking and playback_stop first of
all. Waits (a turn's acknowledgement, the end of an answered turn, the moment it may speak) are
state and deadlines checked on every event and clock tick. So two questions can never interleave,
and the user's barge-in is never held up behind a tool call.

What may be said, and when:
  - every reply's audio is held until voice_live_speech.SpeechGate has checked its transcript:
    a line the model writes may not say a figure the user did not say (an unchecked figure is
    never played: none of the reply plays; it is left to finish unheard, as it may go on to call
    a tool, and when it calls none the bridge looks the question up itself, with nothing said in
    its place);
  - while a question is worked on nothing is said until its result: a reply of the model's that
    calls ask_hcg_analytics plays no word (voice_live_speech.SpeechGate.before_call), muted whole
    and the call still running (every line of the model's holds its audio until a call can no
    longer follow, so it is muted, never cut), and a line that promises a lookup in a reply that
    calls nothing is muted too when the bridge makes the lookup (below); one it does not follow
    up (asking the user to say a question again, a side remark while an analysis runs) plays. The
    bridge has no waiting or progress lines of its own;
  - the bridge's own lines (results, fixed lines) are said only when nothing else is: no reply
    under way, the user not speaking, the user's last turn answered, the browser done playing;
  - a result's tool output is sent at the moment it is said, so the model never believes
    something was said that was not; Voice Live's transcript of it is compared with the text.
When the user speaks over a reply nothing more of it plays: the browser stops at once and says how
much it played, and Voice Live keeps only that much of the reply (conversation.item.truncate); a
result of the bridge's the user heard none of is said again after their turn. A new question
while the last one is still being worked on cancels it (TurnRunner.cancel), unless it has been
answered: an answered turn always finishes and is saved, and the new one waits for it. A new
question drops every earlier result not yet said: it would come after the new question, and its
figures would sound like the new answer (the answer stays on screen). Every
turn re-reads the user first (deps.approved_user): an account revoked mid-conversation ends it.

A lookup the model missed: a reply of the model's that ends without calling ask_hcg_analytics when
it should have (it said a figure of its own, muted; or, answering the user's turn, it said it was
looking the question up, voice_live_speech.promises_lookup, or announced the call, while no
analysis was under way for the model to mean) has the bridge look the question up itself, with
the user's own words of that turn (never an earlier turn's), at most once a user turn, as a call
of its own taken like any other; the promise is muted, and nothing of the bridge's is said
before the result. In the round-4 live runs (2026-12-01) the model said "Sure, checking HCG KR
Bangalore's compliance now." and ended its reply in 7 of 9 data steps, and the user heard nothing
more. The bridge cannot have the model make the call instead: in the round-5 live probes every
response.create after the model's own line came back empty, tool_choice forced or not, with
instructions or without.

Which words a question is judged on: a tool call is tied to the user turn it answers (Voice Live's
user item: the call's item followed back through previous_item_id, else the turn last committed
when its reply was created). A question with a figure that turn's words do not hold waits for that
turn's transcript (voice_live_speech.USER_TRANSCRIPT_WAIT_S); then a question with a figure the
user did not say is replaced by their words of that turn, never an earlier turn's. When that
turn's words never come, the model is told its question did not come through (NOT_HEARD) and
asks the user, in a line of its own, to say it again (one request a question round, however many
calls did not come through); for the bridge's own lookup, which has no call to tell, the user
hears MISSING_QUESTION. Such a request for the user's question belongs to the question round it
was made in, and so does the bridge's own lookup: once the user begins another turn or another
question begins, it is never said (made, even when it already waits for its turn's transcript),
and its call is told it was cancelled, with no reply asked for.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import logging
import re
import secrets
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Deque, Dict, List, NamedTuple, Optional, Tuple

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from app.ai import orchestrator, page_context, speech, voice_live_config, voice_live_session, voice_reply
from app.ai import voice_live_speech as lines
from app.ai.voice_live_session import UPSTREAM_CLOSE_TIMEOUT_S, UPSTREAM_OPEN_TIMEOUT_S
from app.ai.voice_live_speech import Comparison, Ledger, SpeechGate
from app.ai.voice_reply import Spoken, SpokenTurn
from app.core.deps import approved_user
from app.models import User
from app.services import chat_service

log = logging.getLogger(__name__)
# As in the orchestrator: the app configures no logging, so the conversation's INFO lines would
# go nowhere. A plain stderr handler only when nobody configured one.
if not log.handlers and not logging.getLogger().handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)

# ---- close codes (mirrored in the browser's liveProtocol.ts LIVE_CLOSE) ----
CLOSE_NORMAL = 1000
CLOSE_INTERNAL = 1011             # an internal error, or Voice Live dropped after `ready`
CLOSE_BAD_FIRST_MESSAGE = 4400
CLOSE_TICKET = 4401               # the ticket is bad, expired or used, or the user is unknown
CLOSE_NOT_APPROVED = 4403
CLOSE_FIRST_MESSAGE_TIMEOUT = 4408
CLOSE_REPLACED = 4409             # the same user opened a newer conversation
CLOSE_UNAVAILABLE = 4503

# ---- why a conversation ended (`ended` {reason}) ----
IDLE = "idle"
MAX_LENGTH = "max_length"
REPLACED = "replaced"
UPSTREAM = "upstream"
USER = "user"
SLOW_LINK = "slow_link"
DROPPED = "dropped"               # the browser's socket went: nobody to tell
REVOKED = "revoked"               # the user's account is no longer approved
_CLOSE_CODES = {REPLACED: CLOSE_REPLACED, UPSTREAM: CLOSE_INTERNAL, REVOKED: CLOSE_NOT_APPROVED}

# ---- the browser's messages and audio ----
# A browser text frame longer than this is not read.
MAX_CLIENT_MESSAGE_BYTES = 8192
# One audio frame: PCM16 mono at voice_live_session.INPUT_RATE, 100 ms recommended (3,200
# bytes), at most half a second.
MAX_AUDIO_FRAME_BYTES = 16000
# The most audio the browser may send: real time and half again, with a little slack for a
# burst after a stall. A frame past it is dropped.
AUDIO_RATE_SLACK_S = 2.0
MAX_AUDIO_RATE_FACTOR = 1.5
# The most replies one `played` message may report.
MAX_PLAYED_REPLIES = 64
# Voice Live's audio: PCM16 mono at voice_live_session.OUTPUT_RATE.
_OUTPUT_BYTES_PER_MS = voice_live_session.OUTPUT_RATE * 2 / 1000
_INPUT_BYTES_PER_S = voice_live_session.INPUT_RATE * 2

# ---- the actor ----
INBOX_MAX = 256
CLOCK_TICK_S = 0.5
# How far past a held reply's wait for a call the wake-up that re-judges it runs (_wake_after):
# asyncio may run a timer up to its clock's resolution early, and a reply re-judged a moment
# before its wait is over would wait on for the next audio chunk.
WAKE_SLACK_S = 0.01
# Audio waiting for a slow browser: about 43 s at 24 kHz. Past it the link cannot keep up.
MAX_OUTBOX_AUDIO_BYTES = 2 * 1024 * 1024
# Events waiting for Voice Live. Past it Voice Live is not reading.
MAX_UPSTREAM_QUEUE = 200
# How long the opening waits for each of session.created and session.updated.
SESSION_READY_TIMEOUT_S = 5.0
# How long a send to the browser may take while the conversation closes.
BROWSER_CLOSE_TIMEOUT_S = 2.0

# ---- turns ----
# The longest question a tool call may pass on.
MAX_TOOL_QUESTION_CHARS = 500
# How long the browser has to acknowledge a turn_start (it starts the turn from its chat code).
TURN_ACK_TIMEOUT_S = 3.0
# How long the check before a turn runs (the user still approved, the chat still there) may take.
TURN_CHECK_TIMEOUT_S = 10.0
# A new question after an answered one waits for the answered turn to be saved (it may still be
# waiting for its follow-up chips), so the new turn's history holds the answer; at most this long.
ANSWERED_TAIL_WAIT_S = orchestrator.FOLLOWUP_WAIT_S + 5
# The longest a turn may run without an answer before it is called failed.
MAX_TOOL_S = orchestrator.TURN_DEADLINE_S + 30
# Labels the turns' log lines (chat_service.TurnReply's route).
SOURCE = "voice-live"

# ---- speaking ----
# How long after the user's turn ends with no reply to it begun the bridge stops waiting for one.
AWAIT_REPLY_SETTLE_S = 1.5
# How far ahead of the clock the browser starts a reply (its playback lead), and how long past the
# end of a reply's audio the bridge waits for the browser's playback_idle before speaking anyway.
PLAYBACK_LEAD_S = 0.06
PLAYBACK_IDLE_GRACE_S = 2.0
# How long a response.create of ours may wait for its response.created.
PENDING_CREATE_TIMEOUT_S = 5.0
# How often a result Voice Live said with other figures is said again, corrected.
MAX_SPOKEN_CORRECTIONS = 1
# How often a result the user heard none of (they spoke as it began) is said again.
MAX_UNHEARD_RESAYS = 2
# How often per user turn the bridge looks the question up itself, for a reply of the model's that
# should have called ask_hcg_analytics and did not (a figure of its own, or a lookup it promised).
MAX_LOOKUPS_PER_TURN = 1
# How often per user turn the model asks the user, in its own words, to say a question again that
# did not come through; past that, MISSING_QUESTION is said.
MAX_ASK_AGAIN_PER_TURN = 1
# The most conversation items whose previous_item_id is kept (a call is followed back through them
# to its user turn, a few items away).
MAX_ITEMS_KEPT = 64

# What a queued line is: a result of a turn (summary, clarify), a fixed line, or a reply of the
# model's own that the bridge asks for (no words of the bridge's): a request to say a question
# again. None expires.
SUMMARY = "summary"
CLARIFY = "clarify"
FIXED = "fixed"
ASK_AGAIN = "ask_again"
# The results said again when the user heard none of them.
_RESAID = frozenset({SUMMARY, CLARIFY})
_KIND_OF_STATUS = {voice_reply.ANSWERED: SUMMARY, voice_reply.NEEDS_DETAIL: CLARIFY, voice_reply.FAILED: FIXED}
# The tool output of a call whose question did not come through: the model asks the user to say
# it again (ASK_AGAIN), or, past MAX_ASK_AGAIN_PER_TURN, MISSING_QUESTION is said for it.
_NOT_HEARD_OUTPUT = {"status": voice_live_session.NOT_HEARD}
_MISSING_OUTPUT = {"status": voice_reply.NEEDS_DETAIL, "spoken_to_user": lines.MISSING_QUESTION}
# Why the bridge looked a question up itself (logged): the model's reply said a figure of its own
# (muted), or it said it was looking the question up, or announced the call, and made none.
_FIGURE = "figure"
_PROMISED = "promised"

# A turn's states.
_QUEUED = "queued"          # waits for an answered turn to end
_ACK = "ack"                # turn_start sent, waits for the browser's turn_ack
_CHECKING = "checking"      # acknowledged, its chat is being looked up
_RUNNING = "running"
_DONE = "done"

# What the check before a turn found (_turn_check).
_CHAT_OK = "ok"
_CHAT_GONE = "gone"
_NOT_APPROVED = "not_approved"
_CHECK_FAILED = "failed"

# What the browser's ordered stream holds: a reply's reply_start, its audio, its other markers.
_START = "start"
_AUDIO = "audio"
_MARK = "mark"

# What the readers put in the inbox.
_BROWSER = "browser"
_BROWSER_GONE = "browser_gone"
_UPSTREAM_EVENT = "upstream"
_UPSTREAM_GONE = "upstream_gone"
_RUNNER = "runner"
_RUNNER_END = "runner_end"
_TURN_CHECKED = "turn_checked"
_TICK = "tick"
_END = "end"

_WORDS = re.compile(r"[a-z0-9]+")


def _normalised(question: str) -> str:
    return " ".join(_WORDS.findall(question.lower()))


@dataclass
class _Turn:
    question: str
    call_ids: List[str]
    response_id: Optional[str]
    spoken: SpokenTurn
    no: int = 0
    state: str = _QUEUED
    deadline: float = 0.0
    started_at: float = 0.0
    session_id: Optional[int] = None
    context: Optional[Dict[str, Any]] = None
    runner: Any = None
    reader: Optional[asyncio.Task] = None
    result: Optional[Spoken] = None
    output: Optional[Dict[str, Any]] = None   # the tool output once sent
    item: Optional[str] = None                # the user turn (Ledger key) its question is from


@dataclass
class _Speech:
    text: str
    kind: str
    turn: Optional[_Turn] = None
    outputs: List[Tuple[str, Dict[str, Any]]] = field(default_factory=list)
    source: Optional[str] = None
    # A correction says CORRECTION_LEAD and then `given`, the text first given.
    corrections: int = 0
    given: Optional[str] = None
    # How often it was said again because the user heard none of it.
    resays: int = 0
    # A request for the user's question (ASK_AGAIN, MISSING_QUESTION said for one): the question
    # round it was made in (Conversation._round). None for any other line.
    round: Optional[int] = None


@dataclass
class _Reply:
    response_id: str
    speech: Optional[_Speech]
    number: Optional[int] = None
    item_id: Optional[str] = None
    held: List[bytes] = field(default_factory=list)
    started_at: float = 0.0
    delivered_ms: float = 0.0
    transcript: str = ""
    transcript_done: bool = False
    captioned: bool = False
    audio_seen: bool = False      # Voice Live sent audio of it
    withdrawn: bool = False       # released, then dropped before its reply_start left: the browser never had it
    cancelled: bool = False
    for_user_turn: bool = False
    muted: Optional[str] = None   # a reply of the model's the gate muted, and why (lines.REASON_*): left to finish
    called_tool: bool = False     # it called a tool (any words of the model's before a call are in the same reply)
    announced_call: bool = False  # it announced a call to ask_hcg_analytics (its function_call item)
    user_item: Optional[str] = None   # the user's last turn (Ledger key) when it was created
    round: int = 0                # the question round when it was created
    audio_done: bool = False      # Voice Live's audio.done came while its audio was held


class _Call(NamedTuple):
    """A tool call of the model's: its id, the tool, its arguments, the reply that made it, the
    user turn it is tied to (Ledger key) and the question round its reply was created in. The
    bridge's own lookup (_look_up_instead) is one with no call id and no arguments."""
    call_id: Optional[str]
    name: Any
    args: Dict[str, Any]
    reply: Optional[_Reply]
    item: Optional[str]
    round: int

    @property
    def own(self) -> bool:
        """The bridge's own lookup: it passes on the user's words of its turn, and no output is
        sent for it."""
        return self.call_id is None


class Conversation:
    """One live conversation (see the module docstring). run() opens Voice Live, serves until the
    conversation ends, and closes both sides; it never raises for the route to handle."""

    def __init__(self, ws: Any, user: User, cfg: voice_live_config.Settings,
                 session_factory: Callable[[], Any], *,
                 connect: Optional[Callable[[voice_live_config.Settings], Awaitable[Any]]] = None,
                 start_turn: Optional[Callable[..., Any]] = None,
                 clock: Callable[[], float] = time.monotonic, tick_s: float = CLOCK_TICK_S):
        self.id = secrets.token_hex(4)
        self._ws = ws
        self._user = user
        self._user_id = user.id
        self._cfg = cfg
        self._factory = session_factory
        # Looked up at call time, so a test can replace them on their modules.
        self._connect = connect or (lambda c: voice_live_session.connect(c))
        self._start_turn = start_turn or (lambda *a, **k: chat_service.start_turn(*a, **k))
        self._clock = clock
        self._tick_s = tick_s
        self._inbox: asyncio.Queue = asyncio.Queue(maxsize=INBOX_MAX)
        self._upstream: Any = None
        self._end: Optional[str] = None
        self._ready = False
        self._tasks: List[asyncio.Task] = []
        # outboxes: the browser's messages that go first, and its ordered stream of replies
        # ((reply number, _START / _AUDIO / _MARK, text or audio))
        self._control: Deque[str] = deque()
        self._stream: Deque[Tuple[int, str, Any]] = deque()
        self._audio_bytes = 0
        self._browser_wake = asyncio.Event()
        self._up_out: Deque[Dict[str, Any]] = deque()
        self._up_wake = asyncio.Event()
        # listening and speaking
        self._ledger = Ledger()
        self._gate = SpeechGate(self._ledger, clock)
        self._replies: Dict[str, _Reply] = {}
        self._by_number: Dict[int, _Reply] = {}
        self._reply_no = 0
        self._says: Dict[str, _Speech] = {}
        self._queue: List[_Speech] = []
        self._pending_create: Optional[str] = None
        self._pending_create_at = 0.0
        self._response_active = False
        self._user_speaking = False
        self._awaiting_user_reply = False
        self._committed_at: Optional[float] = None
        self._browser_playing = False
        self._playing_until = 0.0
        self._last_spoken: Optional[str] = None
        self._lookups = 0
        self._asked_again = 0
        # The question round: it moves on when the user begins a turn or a new question begins. A
        # request for the user's question made in an earlier round is never said (_request).
        self._round = 0
        # Tool calls waiting for the transcript of their user turn, in order.
        self._parked: List[_Call] = []
        # Each conversation item's previous_item_id (conversation.item.created), the oldest first.
        self._previous: Dict[str, Optional[str]] = {}
        # turns
        self._turn_no = 0
        self._turns: Dict[int, _Turn] = {}
        self._current: Optional[_Turn] = None
        self._waiting: Optional[_Turn] = None
        self._zombies: List[Any] = []
        # the clock and the log
        self._opened_at = 0.0
        self._last_activity = 0.0
        self._bytes_in = 0
        self._assistant_ms = 0.0
        self._warned: set = set()
        self._session_ids: set = set()
        self._counts = {"turns": 0, "cancelled": 0, "busy": 0, "interruptions": 0, "corrections": 0,
                        "unverified": 0, "looked_up": 0, "question_rewritten": 0, "question_unheard": 0}
        self._usage = {"text_in": 0, "audio_in": 0, "cached_in": 0, "text_out": 0, "audio_out": 0}
        # The one-off wake-up that re-judges held audio the moment its wait for a call is over
        # (_wake_after); the clock's tick would come up to CLOCK_TICK_S later.
        self._wake: Optional[asyncio.TimerHandle] = None

    # =========================================================================================
    # Opening, serving, closing
    # =========================================================================================
    async def run(self) -> None:
        try:
            if await self._open():
                await self._serve()
        except Exception:
            log.exception("voice_live.conversation_failed conv=%s", self.id)
            self._end = self._end or UPSTREAM
        finally:
            await self._shut()

    def request_end(self, reason: str) -> None:
        """End the conversation from outside (a newer one of the same user's replaced it)."""
        try:
            self._inbox.put_nowait((_END, reason, None))
        except asyncio.QueueFull:
            self._end = self._end or reason

    async def _open(self) -> bool:
        try:
            self._upstream = await asyncio.wait_for(self._connect(self._cfg), UPSTREAM_OPEN_TIMEOUT_S)
            await asyncio.wait_for(self._expect("session.created"), SESSION_READY_TIMEOUT_S)
            await self._upstream.send(voice_live_session.session_config(self._cfg))
            await asyncio.wait_for(self._expect("session.updated"), SESSION_READY_TIMEOUT_S)
        except _Refused as refused:
            log.warning("voice_live.session_refused conv=%s code=%s", self.id, refused.code)
            return await self._unavailable()
        except Exception as e:
            log.warning("voice_live.upstream_failed conv=%s error=%s", self.id, type(e).__name__)
            return await self._unavailable()
        self._ready = True
        now = self._clock()
        self._opened_at = self._last_activity = now
        await self._ws.send_text(json.dumps({
            "type": "ready", "conversation": self.id, "input_rate": voice_live_session.INPUT_RATE,
            "output_rate": voice_live_session.OUTPUT_RATE, "idle_s": self._cfg.idle_s, "max_s": self._cfg.max_s}))
        return True

    async def _expect(self, event_type: str) -> None:
        while True:
            event = await self._upstream.recv()
            if event.get("type") == "error":
                error = event.get("error") if isinstance(event.get("error"), dict) else {}
                raise _Refused(_code(error.get("code")))
            if event.get("type") == event_type:
                return

    async def _unavailable(self) -> bool:
        self._end = UPSTREAM
        with contextlib.suppress(Exception):
            await self._ws.send_text(json.dumps({"type": "unavailable", "reason": "upstream"}))
        with contextlib.suppress(Exception):
            await self._ws.close(code=CLOSE_UNAVAILABLE)
        return False

    async def _serve(self) -> None:
        self._tasks += [asyncio.create_task(c) for c in (
            self._read_browser(), self._read_upstream(), self._tick(), self._write_browser(), self._write_upstream())]
        await self._dispatch()

    async def _shut(self) -> None:
        if self._wake is not None:
            self._wake.cancel()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        reason = self._end or DROPPED
        for turn in self._turns.values():
            with _logged_failure(self.id, "turn"):
                if reason == USER and turn.state != _DONE and not turn.spoken.answered and turn.runner is not None:
                    turn.runner.cancel()
                    self._counts["cancelled"] += 1
                if turn.reader is not None and not turn.reader.done():
                    # Reading stops; a runner not cancelled goes on and saves its reply.
                    turn.reader.cancel()
                    await asyncio.gather(turn.reader, return_exceptions=True)
        if self._ready and reason != DROPPED:
            with _logged_failure(self.id, "browser_close"):
                await asyncio.wait_for(self._ws.send_text(json.dumps({"type": "ended", "reason": reason})),
                                       BROWSER_CLOSE_TIMEOUT_S)
                await asyncio.wait_for(self._ws.close(code=_CLOSE_CODES.get(reason, CLOSE_NORMAL)),
                                       BROWSER_CLOSE_TIMEOUT_S)
        if self._upstream is not None:
            try:
                await asyncio.shield(asyncio.wait_for(self._upstream.close(), UPSTREAM_CLOSE_TIMEOUT_S))
            except Exception:
                with contextlib.suppress(Exception):
                    self._upstream.abort()
        if self._ready:
            self._log_conversation(reason)

    def _log_conversation(self, reason: str) -> None:
        secs = self._clock() - self._opened_at
        log.info("voice_live.conversation conv=%s user=%s session_ids=%s model=%s voice=%s end=%s secs=%.0f "
                 "user_audio_min=%.2f assistant_audio_min=%.2f turns=%d cancelled=%d busy=%d interruptions=%d "
                 "corrections=%d unverified=%d looked_up=%d question_rewritten=%d question_unheard=%d "
                 "text_in=%d audio_in=%d cached_in=%d text_out=%d audio_out=%d",
                 self.id, self._user_id, ",".join(str(s) for s in sorted(self._session_ids)) or "-",
                 self._cfg.model, self._cfg.voice, reason, secs, self._bytes_in / _INPUT_BYTES_PER_S / 60,
                 self._assistant_ms / 60000, self._counts["turns"], self._counts["cancelled"], self._counts["busy"],
                 self._counts["interruptions"], self._counts["corrections"], self._counts["unverified"],
                 self._counts["looked_up"], self._counts["question_rewritten"], self._counts["question_unheard"],
                 self._usage["text_in"], self._usage["audio_in"], self._usage["cached_in"], self._usage["text_out"],
                 self._usage["audio_out"])

    # =========================================================================================
    # Readers and writers: they only read, write and queue
    # =========================================================================================
    async def _read_browser(self) -> None:
        try:
            while True:
                message = await self._ws.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                await self._inbox.put((_BROWSER, message.get("text"), message.get("bytes")))
        except Exception:
            pass
        await self._inbox.put((_BROWSER_GONE, None, None))

    async def _read_upstream(self) -> None:
        try:
            while True:
                await self._inbox.put((_UPSTREAM_EVENT, await self._upstream.recv(), None))
        except voice_live_session.UpstreamClosed:
            pass
        except Exception:
            log.exception("voice_live.upstream_read_failed conv=%s", self.id)
        await self._inbox.put((_UPSTREAM_GONE, None, None))

    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(self._tick_s)
            await self._inbox.put((_TICK, None, None))

    async def _read_runner(self, turn: _Turn) -> None:
        async with contextlib.aclosing(turn.runner.events()) as events:
            async for ev in events:
                await self._inbox.put((_RUNNER, turn.no, ev))
        await self._inbox.put((_RUNNER_END, turn.no, None))

    async def _check_turn(self, turn: _Turn) -> None:
        try:
            outcome = await run_in_threadpool(_turn_check, self._factory, self._user_id, turn.session_id)
        except Exception:
            log.exception("voice_live.turn_check_failed conv=%s ref=%s", self.id, secrets.token_hex(4))
            outcome = _CHECK_FAILED
        await self._inbox.put((_TURN_CHECKED, turn.no, outcome))

    async def _write_browser(self) -> None:
        try:
            while True:
                await self._browser_wake.wait()
                self._browser_wake.clear()
                while self._control or self._stream:
                    if self._control:
                        await self._ws.send_text(self._control.popleft())
                        continue
                    _number, part, payload = self._stream.popleft()
                    if part == _AUDIO:
                        self._audio_bytes -= len(payload)
                        await self._ws.send_bytes(payload)
                    else:
                        await self._ws.send_text(payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            await self._inbox.put((_BROWSER_GONE, None, None))

    async def _write_upstream(self) -> None:
        try:
            while True:
                await self._up_wake.wait()
                self._up_wake.clear()
                while self._up_out:
                    await self._upstream.send(self._up_out.popleft())
        except asyncio.CancelledError:
            raise
        except Exception:
            await self._inbox.put((_UPSTREAM_GONE, None, None))

    # ---- what the dispatcher sends: never awaited ----
    def _to_browser(self, message: Dict[str, Any], first: bool = False) -> None:
        text = json.dumps(message, ensure_ascii=False)
        if first:
            self._control.appendleft(text)
        else:
            self._control.append(text)
        self._browser_wake.set()

    def _to_stream(self, number: int, part: str, payload: Any) -> None:
        self._stream.append((number, part, payload))
        if part == _AUDIO:
            self._audio_bytes += len(payload)
        self._browser_wake.set()
        if self._audio_bytes > MAX_OUTBOX_AUDIO_BYTES:
            self._finish(SLOW_LINK)

    def _mark(self, reply: _Reply, message: Dict[str, Any]) -> None:
        """A marker of a reply the browser has, in order with its audio."""
        if reply.number is not None and not reply.withdrawn:
            self._to_stream(reply.number, _MARK, json.dumps(message, ensure_ascii=False))

    def _flush_stream(self) -> frozenset:
        """Drop the audio waiting for the browser. A reply whose reply_start had not left goes
        whole (withdrawn), and Voice Live keeps none of it (truncated at 0 ms: the browser never
        had it, so it reports nothing of it); the markers of the replies the browser has go on, in
        order. Returns the numbers of the replies withdrawn."""
        unsent = frozenset(number for number, part, _payload in self._stream if part == _START)
        self._stream = deque(entry for entry in self._stream if entry[1] == _MARK and entry[0] not in unsent)
        self._audio_bytes = 0
        for number in sorted(unsent):
            reply = self._by_number[number]
            reply.withdrawn = True
            if reply.item_id:
                self._to_upstream(voice_live_session.truncate(reply.item_id, 0))
        return unsent

    def _to_upstream(self, event: Dict[str, Any]) -> None:
        self._up_out.append(event)
        self._up_wake.set()
        if len(self._up_out) > MAX_UPSTREAM_QUEUE:
            self._finish(UPSTREAM)

    def _finish(self, reason: str) -> None:
        if self._end is None:
            self._end = reason

    # =========================================================================================
    # The dispatcher
    # =========================================================================================
    async def _dispatch(self) -> None:
        while self._end is None:
            kind, a, b = await self._inbox.get()
            if kind == _BROWSER:
                self._on_browser(a, b)
            elif kind == _UPSTREAM_EVENT:
                self._on_upstream(a)
            elif kind == _RUNNER:
                self._on_runner_event(a, b)
            elif kind == _RUNNER_END:
                self._on_runner_end(a)
            elif kind == _TURN_CHECKED:
                self._on_turn_checked(a, b)
            elif kind == _TICK:
                self._on_tick()
            elif kind == _BROWSER_GONE:
                self._finish(DROPPED)
            elif kind == _UPSTREAM_GONE:
                self._finish(UPSTREAM)
            elif kind == _END:
                self._finish(a)
            if self._end is None:
                self._speak()

    def _activity(self) -> None:
        self._last_activity = self._clock()

    def _bad(self, kind: str) -> None:
        if kind not in self._warned:
            self._warned.add(kind)
            log.warning("voice_live.bad_client_message conv=%s kind=%s", self.id, kind)

    # ---- the browser ----
    def _on_browser(self, text: Optional[str], data: Optional[bytes]) -> None:
        if data is not None:
            self._on_audio(data)
            return
        if text is None or len(text.encode("utf-8")) > MAX_CLIENT_MESSAGE_BYTES:
            self._bad("too_big" if text is not None else "empty")
            return
        try:
            message = json.loads(text)
        except ValueError:
            self._bad("not_json")
            return
        kind = message.get("type") if isinstance(message, dict) else None
        handlers = {"turn_ack": self._on_turn_ack, "cancel": self._on_cancel, "played": self._on_played,
                    "playback_idle": self._on_playback_idle, "stop": self._on_stop,
                    "end": lambda _m: self._finish(USER)}
        handler = handlers.get(kind) if isinstance(kind, str) else None
        if handler is None:
            self._bad("unknown")
            return
        handler(message)

    def _on_audio(self, data: bytes) -> None:
        if len(data) < 2 or len(data) % 2 or len(data) > MAX_AUDIO_FRAME_BYTES:
            self._bad("audio_frame")
            return
        elapsed = self._clock() - self._opened_at
        if self._bytes_in + len(data) > (elapsed + AUDIO_RATE_SLACK_S) * _INPUT_BYTES_PER_S * MAX_AUDIO_RATE_FACTOR:
            self._bad("audio_rate")
            return
        self._bytes_in += len(data)
        self._to_upstream(voice_live_session.append(data))

    def _on_turn_ack(self, message: Dict[str, Any]) -> None:
        turn = self._turns.get(_int(message.get("turn")))
        if turn is None or turn.state != _ACK:
            return
        session_id = _int(message.get("session_id"))
        if message.get("accepted") is not True or session_id is None:
            self._busy(turn)
            return
        turn.state, turn.session_id = _CHECKING, session_id
        turn.deadline = self._clock() + TURN_CHECK_TIMEOUT_S
        turn.context = page_context.normalise(message.get("context")) or None
        self._session_ids.add(session_id)
        self._tasks.append(asyncio.create_task(self._check_turn(turn)))

    def _on_cancel(self, message: Dict[str, Any]) -> None:
        turn = self._turns.get(_int(message.get("turn")))
        if turn is not None and turn.state != _DONE:
            self._stop(turn)

    def _on_stop(self, _message: Dict[str, Any]) -> None:
        if self._current is not None:
            self._stop(self._current)
        if self._waiting is not None:
            self._stop(self._waiting)
        self._queue.clear()
        if self._response_active:
            self._to_upstream(voice_live_session.cancel())

    def _on_played(self, message: Dict[str, Any]) -> None:
        replies = message.get("replies")
        if not isinstance(replies, list) or len(replies) > MAX_PLAYED_REPLIES:
            self._bad("played")
            return
        for entry in replies:
            number = _int(entry.get("reply")) if isinstance(entry, dict) else None
            ms = _int(entry.get("ms")) if isinstance(entry, dict) else None
            reply = self._by_number.get(number)
            if reply is None or ms is None or ms < 0:
                continue
            if reply.item_id and ms < reply.delivered_ms:
                self._to_upstream(voice_live_session.truncate(reply.item_id, ms))
        self._browser_playing = False
        self._activity()

    def _on_playback_idle(self, message: Dict[str, Any]) -> None:
        if _int(message.get("reply")) == self._reply_no:
            self._browser_playing = False
        self._activity()

    # ---- Voice Live ----
    def _on_upstream(self, event: Dict[str, Any]) -> None:
        handler = self._UPSTREAM_HANDLERS.get(event.get("type"))
        if handler is not None:
            handler(self, event)

    def _on_speech_started(self, _event: Dict[str, Any]) -> None:
        """The user speaks: nothing more of any reply under way plays. Voice Live cancels the
        active one itself (interrupt_response); a reply of ours it creates after this, as the
        user speaks, is cancelled when it is created (_on_response_created)."""
        if self._browser_playing or any(r.number and not r.cancelled for r in self._replies.values()):
            self._counts["interruptions"] += 1
        self._user_speaking = True
        self._awaiting_user_reply = True
        self._committed_at = None
        self._lookups = self._asked_again = 0
        self._round += 1
        self._drop_requests()
        self._to_browser({"type": "user_speaking"}, first=True)
        unsent = self._flush_stream()
        for reply in list(self._replies.values()):
            self._interrupt(reply, unsent)
        self._browser_playing = False

    def _on_speech_stopped(self, _event: Dict[str, Any]) -> None:
        self._user_speaking = False
        self._to_browser({"type": "user_stopped"})

    def _on_committed(self, event: Dict[str, Any]) -> None:
        now = self._clock()
        self._user_speaking = False
        self._committed_at = now
        self._ledger.turn_ended(now, _item_id(event.get("item_id")))

    def _on_user_transcript(self, event: Dict[str, Any]) -> None:
        text = event.get("transcript") if isinstance(event.get("transcript"), str) else ""
        self._ledger.add_user(text, _item_id(event.get("item_id")))
        if text.strip():
            self._activity()
            self._to_browser({"type": "user_transcript", "text": text})
        elif self._committed_at is not None:
            self._awaiting_user_reply = False
        self._unpark()

    def _on_user_transcript_failed(self, event: Dict[str, Any]) -> None:
        self._ledger.add_user("", _item_id(event.get("item_id")))
        if self._committed_at is not None:
            self._awaiting_user_reply = False
        self._unpark()

    def _on_item_created(self, event: Dict[str, Any]) -> None:
        item = event.get("item") if isinstance(event.get("item"), dict) else {}
        item_id = _item_id(item.get("id"))
        if item_id is None:
            return
        self._previous[item_id] = _item_id(event.get("previous_item_id"))
        if len(self._previous) > MAX_ITEMS_KEPT:
            del self._previous[next(iter(self._previous))]

    def _on_response_created(self, event: Dict[str, Any]) -> None:
        response = event.get("response") if isinstance(event.get("response"), dict) else {}
        response_id = response.get("id")
        if not isinstance(response_id, str):
            return
        metadata = response.get("metadata") if isinstance(response.get("metadata"), dict) else {}
        say_id = metadata.get(voice_live_session.SAY_METADATA_KEY)
        speech = self._says.pop(say_id, None) if isinstance(say_id, str) else None
        if speech is None and say_id is None and self._pending_create in self._says and not self._awaiting_user_reply:
            # No metadata came back: the first reply after our create, with no user turn
            # pending, is ours.
            speech = self._says.pop(self._pending_create)
        if speech is not None or self._pending_create == ASK_AGAIN:
            self._pending_create = None
        reply = _Reply(response_id, speech, user_item=self._ledger.latest(), round=self._round)
        if speech is None and self._awaiting_user_reply and self._committed_at is not None:
            reply.for_user_turn = True
            self._committed_at = None
        self._replies[response_id] = reply
        self._response_active = True
        self._gate.open(response_id, speech.text if speech else None, lookup_follows=self._looks_up_for(reply))
        if self._user_speaking:
            # Created as the user began to speak (our create crossed their speech_started): it
            # would play over them, or from its middle once they stop.
            self._interrupt(reply, frozenset())
            self._to_upstream(voice_live_session.cancel())

    def _on_output_item(self, event: Dict[str, Any]) -> None:
        item = event.get("item") if isinstance(event.get("item"), dict) else {}
        reply = self._replies.get(event.get("response_id"))
        if reply is None:
            return
        if item.get("type") == "message" and isinstance(item.get("id"), str):
            reply.item_id = item["id"]
        elif item.get("type") == "function_call" and item.get("name") == voice_live_session.ASK:
            # Before its arguments: the reply is a data call.
            self._before_call(reply)

    def _before_call(self, reply: _Reply) -> None:
        """A reply of the model's calls ask_hcg_analytics: no word of it plays (any it says is muted
        whole), as the answer is spoken for it."""
        reply.announced_call = True
        if not reply.cancelled:
            self._after_gate(reply, self._gate.before_call(reply.response_id))

    def _on_transcript_delta(self, event: Dict[str, Any]) -> None:
        reply = self._replies.get(event.get("response_id"))
        if reply is not None and not reply.cancelled:
            delta = event.get("delta") if isinstance(event.get("delta"), str) else ""
            self._after_gate(reply, self._gate.feed(reply.response_id, delta))

    def _on_audio_delta(self, event: Dict[str, Any]) -> None:
        reply = self._replies.get(event.get("response_id"))
        if reply is None:
            return
        first, reply.audio_seen = not reply.audio_seen, True
        if reply.cancelled:
            return
        try:
            chunk = base64.b64decode(event.get("delta") or "", validate=True)
        except (binascii.Error, ValueError, TypeError):
            return
        if not chunk:
            return
        if first:
            # Voice Live sends a reply's whole transcript before its audio: it ends here, and
            # its last clause is judged now rather than at transcript.done, after all the audio.
            self._after_gate(reply, self._gate.finish(reply.response_id))
        elif not self._gate.cleared(reply.response_id):
            # Held: what it waits for (a call that may follow its line) may be over by now.
            self._after_gate(reply, self._gate.recheck(reply.response_id))
        if reply.cancelled:
            return
        if self._gate.cleared(reply.response_id):
            self._release(reply, chunk)
        else:
            reply.held.append(chunk)
            self._gate.holding(reply.response_id)
            self._wake_after(self._gate.call_wait_left(reply.response_id))

    def _wake_after(self, seconds: Optional[float]) -> None:
        """Re-judge the held replies (_on_tick) in `seconds`, when a held reply's wait for a call will
        be over (SpeechGate.call_wait_left), so small talk plays the moment no call can follow it
        rather than at the next audio chunk or clock tick. One wake-up at a time: another reply's
        wait is seen by that one or the tick."""
        if seconds is None or self._wake is not None:
            return
        self._wake = asyncio.get_running_loop().call_later(seconds + WAKE_SLACK_S, self._woken)

    def _woken(self) -> None:
        self._wake = None
        with contextlib.suppress(asyncio.QueueFull):
            self._inbox.put_nowait((_TICK, None, None))     # a full inbox: the tick comes anyway

    def _on_audio_done(self, event: Dict[str, Any]) -> None:
        reply = self._replies.get(event.get("response_id"))
        if reply is None or reply.cancelled:
            return
        if reply.held:
            reply.audio_done = True     # marked after the held audio, once it is released (_after_gate)
            return
        self._mark(reply, {"type": "reply_audio_done", "reply": reply.number})

    def _on_transcript_done(self, event: Dict[str, Any]) -> None:
        reply = self._replies.get(event.get("response_id"))
        if reply is None or reply.cancelled:
            return
        reply.transcript = event.get("transcript") if isinstance(event.get("transcript"), str) else ""
        reply.transcript_done = True
        self._after_gate(reply, self._gate.finish(reply.response_id, reply.transcript))

    def _on_function_call(self, event: Dict[str, Any]) -> None:
        call_id, name = event.get("call_id"), event.get("name")
        if not isinstance(call_id, str) or not call_id:
            return
        self._activity()
        try:
            args = json.loads(event.get("arguments") or "{}")
        except (TypeError, ValueError):
            args = {}
        reply = self._replies.get(event.get("response_id"))
        call = _Call(call_id, name, args if isinstance(args, dict) else {}, reply,
                     self._user_turn(_item_id(event.get("item_id")), reply),
                     reply.round if reply is not None else self._round)
        if reply is not None:
            if name == voice_live_session.ASK:
                self._before_call(reply)
            reply.called_tool = True
        self._take(call)

    def _user_turn(self, item_id: Optional[str], reply: Optional[_Reply]) -> Optional[str]:
        """The user turn (Ledger key) a call answers: its item followed back through
        previous_item_id to the first user turn on the way; else the user's last turn when its reply
        was created; else their last turn."""
        seen: set = set()
        while item_id is not None and item_id not in seen:
            if self._ledger.is_turn(item_id):
                return item_id
            seen.add(item_id)
            item_id = self._previous.get(item_id)
        if reply is not None and reply.user_item is not None:
            return reply.user_item
        return self._ledger.latest()

    def _take(self, call: _Call) -> None:
        """Take a call now, or park it while it needs its user turn's transcript, which may still
        come (_needs_transcript): it is judged once that has come (or USER_TRANSCRIPT_WAIT_S
        passed). The calls after a parked one wait too, so they are taken in order (_unpark)."""
        if self._parked or self._needs_transcript(call):
            self._parked.append(call)
            return
        self._call(call)

    def _needs_transcript(self, call: _Call) -> bool:
        """True while a call to ask_hcg_analytics waits for the transcript of its user turn (it may
        still come): the bridge's own lookup (it passes on that turn's words), or a call whose
        question holds a figure that turn's words so far do not."""
        if call.name != voice_live_session.ASK or not self._ledger.pending(call.item, self._clock()):
            return False
        question = call.args.get("question")
        return call.own or (isinstance(question, str)
                            and not self._ledger.question_figures_ok(question.strip(), call.item))

    def _unpark(self) -> None:
        """Take the parked calls, in order, as far as the first still waiting for its transcript."""
        while self._parked and not self._needs_transcript(self._parked[0]):
            self._call(self._parked.pop(0))

    def _call(self, call: _Call) -> None:
        if call.name == voice_live_session.STOP:
            self._on_stop_tool(call.call_id)
        elif call.name == voice_live_session.REPEAT:
            self._on_repeat_tool(call.call_id)
        elif call.name == voice_live_session.ASK:
            self._on_ask(call)
        else:
            self._to_upstream(voice_live_session.tool_output(call.call_id, {"status": "failed"}))
        self._ledger.tool_called(call.item)

    def _on_response_done(self, event: Dict[str, Any]) -> None:
        response = event.get("response") if isinstance(event.get("response"), dict) else {}
        self._response_active = False
        self._add_usage(response.get("usage"))
        reply = self._replies.pop(response.get("id"), None)
        if reply is None:
            return
        if not reply.cancelled:
            # It is over, so a call it has not announced will not come: a line held for one plays.
            self._after_gate(reply, self._gate.ended(reply.response_id))
        self._gate.close(reply.response_id)
        status = response.get("status") if isinstance(response.get("status"), str) else "unknown"
        self._mark(reply, {"type": "reply_end", "reply": reply.number, "status": status})
        if reply.cancelled and reply.number is None and reply.audio_seen and reply.item_id:
            # Its audio never reached the browser, which reports nothing of it: Voice Live keeps
            # none of it either.
            self._to_upstream(voice_live_session.truncate(reply.item_id, 0))
        if reply.speech is not None and status == "completed" and not reply.cancelled:
            self._verify_spoken(reply)
        reason = self._missed_call(reply, status)
        if reason is not None:
            self._look_up_instead(reply, reason)
        if reply.for_user_turn:
            self._awaiting_user_reply = False

    def _on_error(self, event: Dict[str, Any]) -> None:
        error = event.get("error") if isinstance(event.get("error"), dict) else {}
        code = _code(error.get("code"))
        if code == "conversation_already_has_active_response" and self._pending_create in self._says:
            speech = self._says.pop(self._pending_create)
            self._pending_create = None
            speech.outputs = []     # already sent
            self._queue.insert(0, speech)
            return
        log.warning("voice_live.upstream_error conv=%s code=%s", self.id, code)

    def _on_notice(self, event: Dict[str, Any]) -> None:
        detail = event.get("warning") if isinstance(event.get("warning"), dict) else {}
        log.info("voice_live.upstream_notice conv=%s type=%s code=%s", self.id, event.get("type"),
                 _code(detail.get("code")))

    _UPSTREAM_HANDLERS: Dict[str, Callable[["Conversation", Dict[str, Any]], None]] = {
        "input_audio_buffer.speech_started": _on_speech_started,
        "input_audio_buffer.speech_stopped": _on_speech_stopped,
        "input_audio_buffer.committed": _on_committed,
        "conversation.item.created": _on_item_created,
        "conversation.item.input_audio_transcription.completed": _on_user_transcript,
        "conversation.item.input_audio_transcription.failed": _on_user_transcript_failed,
        "response.created": _on_response_created,
        "response.output_item.added": _on_output_item,
        "response.audio_transcript.delta": _on_transcript_delta,
        "response.audio.delta": _on_audio_delta,
        "response.audio.done": _on_audio_done,
        "response.audio_transcript.done": _on_transcript_done,
        "response.function_call_arguments.done": _on_function_call,
        "response.done": _on_response_done,
        "error": _on_error,
        "warning": _on_notice,
        "rate_limits.updated": _on_notice,
    }

    def _add_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        given = usage.get("input_token_details") if isinstance(usage.get("input_token_details"), dict) else {}
        made = usage.get("output_token_details") if isinstance(usage.get("output_token_details"), dict) else {}
        for key, source, name in (("text_in", given, "text_tokens"), ("audio_in", given, "audio_tokens"),
                                  ("cached_in", given, "cached_tokens"), ("text_out", made, "text_tokens"),
                                  ("audio_out", made, "audio_tokens")):
            self._usage[key] += _int(source.get(name)) or 0

    # ---- what the user hears ----
    def _release(self, reply: _Reply, chunk: bytes) -> None:
        now = self._clock()
        if reply.number is None:
            self._reply_no += 1
            reply.number, reply.started_at = self._reply_no, now
            self._by_number[reply.number] = reply
            self._to_stream(reply.number, _START, json.dumps({"type": "reply_start", "reply": reply.number}))
            if reply.transcript_done:
                self._caption(reply)
        ms = len(chunk) / _OUTPUT_BYTES_PER_MS
        reply.delivered_ms += ms
        self._assistant_ms += ms
        self._browser_playing = True
        self._playing_until = reply.started_at + PLAYBACK_LEAD_S + reply.delivered_ms / 1000
        self._activity()
        self._to_stream(reply.number, _AUDIO, chunk)

    def _after_gate(self, reply: _Reply, verdict: str) -> None:
        if verdict == lines.CLEARED:
            held, reply.held = reply.held, []
            for chunk in held:
                self._release(reply, chunk)
            if reply.audio_done:
                reply.audio_done = False
                self._mark(reply, {"type": "reply_audio_done", "reply": reply.number})
            if reply.transcript_done:
                self._caption(reply)
        elif verdict == lines.FINDING:
            self._unverified(reply)

    def _caption(self, reply: _Reply) -> None:
        """What a reply says, for the screen: only once the gate has cleared all of it (a figure
        it finds is never shown either), and after its reply_start (the browser ties a caption to
        a reply it has)."""
        if reply.captioned or reply.number is None:
            return
        reply.captioned = True
        self._mark(reply, {"type": "assistant_transcript", "reply": reply.number, "text": reply.transcript})

    def _interrupt(self, reply: _Reply, unsent: frozenset) -> None:
        """The user spoke over a reply not finished: none of it plays from here on. A result of
        ours they heard none of (it never reached the browser, or was withdrawn before it left:
        `unsent`) is said again once they have had their turn, without its tool output again, at
        most MAX_UNHEARD_RESAYS times; a stop or a newer question drops it as any result."""
        if reply.cancelled:
            return
        reply.cancelled = True
        reply.held.clear()
        self._gate.close(reply.response_id)
        speech = reply.speech
        heard = reply.number is not None and reply.number not in unsent
        if speech is not None and not heard and speech.kind in _RESAID and speech.resays < MAX_UNHEARD_RESAYS:
            self._queue.insert(0, replace(speech, outputs=[], source=None, resays=speech.resays + 1))

    def _unverified(self, reply: _Reply) -> None:
        """The gate found a reply out: its transcript says a figure nobody may say, or it is a reply
        of the model's that calls ask_hcg_analytics with words (SpeechGate.before_call) or promises a
        lookup and calls nothing (voice_live_speech.promises_lookup). None of it plays from here on
        (its held audio goes, and the browser stops what it had). A reply of ours is cancelled and
        said again, corrected. A reply the model writes is left to finish unheard: it may go on to
        call ask_hcg_analytics, and cancelling it would lose the call. When it ends without calling
        a tool, the question goes to the analysis instead (_missed_call)."""
        if reply.cancelled:
            return
        reply.cancelled = True
        reply.held.clear()
        if reply.number is not None and reply.number not in self._flush_stream():
            self._to_browser({"type": "playback_stop", "reply": reply.number})
        self._counts["unverified"] += 1
        reason = self._gate.reason(reply.response_id)
        log.warning("voice_live.unverified_figure conv=%s n=%d reason=%s ours=%s", self.id,
                    self._gate.unallowed(reply.response_id), reason, reply.speech is not None)
        self._gate.close(reply.response_id)
        if reply.speech is not None:
            self._to_upstream(voice_live_session.cancel())
            self._correct(reply.speech)
            return
        reply.muted = reason

    def _missed_call(self, reply: _Reply, status: str) -> Optional[str]:
        """Why a reply of the model's, now over, should have called ask_hcg_analytics and did not:
        it said a figure of its own (muted, or held past the cap: _FIGURE), or, answering the user's
        turn and not cut short by them, it said it was looking the question up
        (voice_live_speech.promises_lookup: muted) or announced the call (_PROMISED). None when it
        called a tool or had no call to make, and for a promise made while an analysis is under way
        (_analysing): it means that one ("Just a moment, I'm getting that for you." to "How long
        will it take?"), and a lookup of the user's side remark would cancel it."""
        if reply.called_tool or reply.speech is not None:
            return None
        if reply.muted in (lines.REASON_FIGURE, lines.REASON_HOLD):
            return _FIGURE
        promised = (reply.muted == lines.REASON_PROMISE or reply.announced_call
                    or lines.promises_lookup(reply.transcript))
        if (self._looks_up_for(reply) and (reply.muted is not None or not reply.cancelled) and status != "cancelled"
                and promised):
            return _PROMISED
        return None

    def _looks_up_for(self, reply: _Reply) -> bool:
        """Whether the bridge makes the lookup a reply of the model's promises, should it call
        nothing (_missed_call, _look_up_instead): a reply to the user's turn, with no analysis under
        way for it to mean, in the question round it was made in, while the turn's lookups are not
        used up. Only then is its promise muted (SpeechGate.open): one nothing follows plays, as the
        model's request to say a question again ("... and I'll check it.") must."""
        return (reply.speech is None and reply.for_user_turn and not self._analysing()
                and reply.round == self._round and self._lookups < MAX_LOOKUPS_PER_TURN)

    def _analysing(self) -> bool:
        """An analysis is under way whose result the model has not been given yet."""
        return any(turn is not None and turn.state != _DONE and turn.output is None
                   for turn in (self._current, self._waiting))

    def _look_up_instead(self, reply: _Reply, reason: str) -> None:
        """A reply of the model's should have called ask_hcg_analytics and did not (_missed_call):
        the bridge looks the question up itself, with the user's own words of the turn the reply
        answered, never an earlier turn's, as a call of its own (_Call.own) taken like any: it
        waits for that turn's transcript, and when those words never come the user is asked for
        the question. At most MAX_LOOKUPS_PER_TURN times a user turn, and not once the question
        round of `reply` is over (the user spoke again, or another question began), whether it
        is over now or by the time the lookup is taken (_on_ask). Nothing is said before the
        result: the model's reply, a promise or a figure, was muted, and the bridge has no line of
        its own."""
        if reply.round != self._round or self._lookups >= MAX_LOOKUPS_PER_TURN:
            return
        self._lookups += 1
        self._counts["looked_up"] += 1
        log.info("voice_live.looked_up conv=%s reason=%s", self.id, reason)
        self._take(_Call(None, voice_live_session.ASK, {}, reply, self._user_turn(reply.item_id, reply), reply.round))

    def _verify_spoken(self, reply: _Reply) -> None:
        """Voice Live's transcript of a reply of ours against the text it was given."""
        speech = reply.speech
        result: Comparison = lines.compare(reply.transcript, speech.text)
        if result.kind == lines.EXACT:
            return
        if result.kind == lines.WORDING:
            log.info("voice_live.spoken_wording_differs conv=%s words_said=%d words_given=%d", self.id,
                     len(reply.transcript.split()), len(speech.text.split()))
            return
        log.warning("voice_live.spoken_mismatch conv=%s said_figures=%d given_figures=%d extra=%d", self.id,
                    result.said_figures, result.given_figures, result.extra)
        self._correct(speech)

    def _correct(self, speech: _Speech) -> None:
        if speech.corrections >= MAX_SPOKEN_CORRECTIONS:
            return
        self._counts["corrections"] += 1
        given = speech.given or speech.text
        self._queue.insert(0, _Speech(f"{lines.CORRECTION_LEAD} {given}", speech.kind,
                                      corrections=speech.corrections + 1, given=given))

    def _speak(self) -> None:
        """Say the oldest line waiting, when nothing else is being said or heard."""
        now = self._clock()
        if not self._queue or not self._may_speak(now):
            return
        speech = self._queue.pop(0)
        turn = speech.turn
        outputs = list(speech.outputs)
        if turn is not None and speech.kind in (SUMMARY, CLARIFY, FIXED) and turn.result is not None \
                and turn.output is None:
            turn.output = {"status": turn.result.status, "spoken_to_user": speech.text}
            outputs += [(call_id, turn.output) for call_id in turn.call_ids]
        for call_id, payload in outputs:
            self._to_upstream(voice_live_session.tool_output(call_id, payload))
        if speech.kind == ASK_AGAIN:
            self._pending_create, self._pending_create_at = speech.kind, now
            self._to_upstream(voice_live_session.ask_again())
            return
        say_id = secrets.token_hex(6)
        self._says[say_id] = speech
        self._pending_create, self._pending_create_at = say_id, now
        self._to_upstream(voice_live_session.say(speech.text, say_id))
        if turn is not None and turn.output is not None and speech.source is not None:
            if turn.result.status in (voice_reply.ANSWERED, voice_reply.NEEDS_DETAIL):
                self._last_spoken = speech.text
            log.info("voice_live.turn conv=%s turn=%d status=%s secs=%.1f source=%s", self.id, turn.no,
                     turn.result.status, now - turn.started_at if turn.started_at else 0.0, speech.source)

    def _may_speak(self, now: float) -> bool:
        playing = self._browser_playing and now <= self._playing_until + PLAYBACK_IDLE_GRACE_S
        return not (self._response_active or self._user_speaking or self._awaiting_user_reply or playing
                    or self._pending_create is not None)

    # ---- tools ----
    def _on_stop_tool(self, call_id: str) -> None:
        for turn in (self._waiting, self._current):
            if turn is not None:
                self._stop(turn)
        self._queue = [s for s in self._queue if not s.resays]
        self._queue.append(_Speech(lines.STOPPED_LINE, FIXED, outputs=[
            (call_id, {"status": "stopped", "spoken_to_user": lines.STOPPED_LINE})]))

    def _on_repeat_tool(self, call_id: str) -> None:
        if self._last_spoken:
            self._queue.append(_Speech(self._last_spoken, SUMMARY, outputs=[
                (call_id, {"status": voice_reply.ANSWERED, "spoken_to_user": self._last_spoken})]))
        else:
            self._queue.append(_Speech(lines.NOTHING_TO_REPEAT, FIXED, outputs=[
                (call_id, {"status": voice_reply.FAILED, "spoken_to_user": lines.NOTHING_TO_REPEAT})]))

    def _on_ask(self, call: _Call) -> None:
        if call.own and call.round != self._round:
            # The bridge's own lookup waited for its turn's transcript and the user has moved on
            # since (another turn, or another question): it is never made. There is no call to tell.
            log.info("voice_live.lookup_dropped conv=%s", self.id)
            return
        call_id = call.call_id
        response_id = call.reply.response_id if call.reply is not None else None
        question = call.args.get("question").strip() if isinstance(call.args.get("question"), str) else ""
        if call.own:
            # The bridge's own lookup: the user's own words of the turn, never an earlier turn's.
            question = self._ledger.said(call.item)
            if not question:
                log.info("voice_live.question_unheard conv=%s figures=0", self.id)
                self._counts["question_unheard"] += 1
        elif question and not self._ledger.question_figures_ok(question, call.item):
            # A paraphrase may never save a figure the user did not say as their question: their
            # own words of this turn are passed on instead, never an earlier turn's. When this
            # turn's words never came, there are none: the user is asked to say it again.
            own = self._ledger.said(call.item)
            invented = len(lines.figures(question) - lines.HARMLESS_NUMBERS - lines.figures(own))
            outcome = "question_rewritten" if own else "question_unheard"
            log.info("voice_live.%s conv=%s figures=%d", outcome, self.id, invented)
            self._counts[outcome] += 1
            question = own
        if not question or len(question) > MAX_TOOL_QUESTION_CHARS:
            self._ask_again(call)
            return
        for turn in (self._current, self._waiting):
            if turn is not None and turn.state != _DONE and (
                    _normalised(question) == _normalised(turn.question)
                    or (response_id is not None and response_id == turn.response_id)
                    or (call.item is not None and call.item == turn.item)):
                # The same question (one reply's calls, or the model's call and the bridge's own
                # lookup for the same user turn): one analysis answers them all.
                if not call.own:
                    turn.call_ids.append(call_id)
                    if turn.output is not None:
                        self._to_upstream(voice_live_session.tool_output(call_id, turn.output))
                return
        self._drop_unsaid_results()
        turn = _Turn(question, [] if call.own else [call_id], response_id, SpokenTurn(), item=call.item)
        current = self._current
        if current is not None and current.state != _DONE:
            if current.spoken.answered:
                if self._waiting is not None:
                    self._stop(self._waiting)
                turn.deadline = self._clock() + ANSWERED_TAIL_WAIT_S
                self._waiting = turn
            elif any(not runner.done for runner in self._zombies):
                self._busy(turn)
                return
            else:
                self._stop(current)
                self._begin(turn)
        else:
            self._begin(turn)

    def _ask_again(self, call: _Call) -> None:
        """A call whose question did not come through (none, too long, or one with a figure the user
        did not say when their words of the turn never came): the model is told so (NOT_HEARD) and
        asks the user to say it again in a line of its own, checked as any, at most
        MAX_ASK_AGAIN_PER_TURN times a user turn; past that, MISSING_QUESTION is said. The bridge's
        own lookup has no call to tell, and the model makes no reply after its own line: the user
        hears MISSING_QUESTION. One request answers every such call of a question round (one
        reply may make two): a later one joins the request still waiting. None is asked for once
        the call's question round is over (_request)."""
        waiting = next((s for s in self._queue if s.round == call.round), None)
        if waiting is not None:
            if not call.own:
                waiting.outputs.append((call.call_id, _NOT_HEARD_OUTPUT if waiting.kind == ASK_AGAIN
                                        else _MISSING_OUTPUT))
            return
        if call.own:
            self._request(_Speech(lines.MISSING_QUESTION, FIXED, round=call.round))
        elif self._asked_again < MAX_ASK_AGAIN_PER_TURN:
            self._asked_again += 1
            self._request(_Speech("", ASK_AGAIN, outputs=[(call.call_id, _NOT_HEARD_OUTPUT)], round=call.round))
        else:
            self._request(_Speech(lines.MISSING_QUESTION, FIXED, outputs=[(call.call_id, _MISSING_OUTPUT)],
                                  round=call.round))

    def _request(self, speech: _Speech) -> None:
        """Queue a request for the user's question. One made in a question round that is over (the
        user began another turn, or another question began, since) is never said: the user has
        moved on, and asking them to repeat would answer a question nobody is asking now
        (_withdraw)."""
        if speech.round != self._round:
            self._withdraw(speech)
        else:
            self._queue.append(speech)

    def _drop_requests(self) -> None:
        """The question round moved on: every request for the user's question still waiting is
        never said (_withdraw)."""
        for speech in [s for s in self._queue if s.round is not None]:
            self._withdraw(speech)
        self._queue = [s for s in self._queue if s.round is None]

    def _withdraw(self, speech: _Speech) -> None:
        """A request not said: its calls are told they were cancelled, with no reply asked for (a
        NOT_HEARD output would have the model ask the user to repeat a question they have moved on
        from)."""
        for call_id, _payload in speech.outputs:
            self._to_upstream(voice_live_session.tool_output(call_id, {"status": "cancelled"}))

    # ---- turns ----
    def _begin(self, turn: _Turn) -> None:
        self._turn_no += 1
        turn.no, turn.state = self._turn_no, _ACK
        turn.deadline = self._clock() + TURN_ACK_TIMEOUT_S
        self._turns[turn.no] = turn
        self._current = turn
        self._counts["turns"] += 1
        self._to_browser({"type": "turn_start", "turn": turn.no, "question": turn.question})

    def _busy(self, turn: _Turn) -> None:
        """The question cannot run now: said so, and the model told."""
        self._counts["busy"] += 1
        self._queue.append(_Speech(lines.BUSY_LINE, FIXED, outputs=[
            (call_id, {"status": "busy", "spoken_to_user": lines.BUSY_LINE}) for call_id in turn.call_ids]))
        if turn.no:
            self._to_browser({"type": "turn_end", "turn": turn.no, "outcome": "failed"})
        self._done(turn)

    def _drop_unsaid_results(self) -> None:
        """A new question: every earlier result still waiting to be said (an answer, a clarifying
        question or an apology, said again or not) is dropped: said after the new question, the old
        result would sound like the new answer. Only silenced (_silence): a turn still running finishes and is saved, and the reply
        under way, which carries the new question, is not cancelled. The question round moves on:
        no request for the user's question made before it (a call of the same reply among them) is
        said while the new one is worked on (_request)."""
        for turn in [s.turn for s in self._queue if s.turn is not None]:
            self._silence(turn)     # once is enough: again, it finds nothing left to do
        self._round += 1
        self._drop_requests()

    def _silence(self, turn: _Turn) -> None:
        """Nothing more of a turn is said: its lines waiting go, and its calls not answered yet
        are told it was cancelled."""
        self._queue = [s for s in self._queue if s.turn is not turn]
        if turn.output is None:
            turn.output = {"status": "cancelled"}
            for call_id in turn.call_ids:
                self._to_upstream(voice_live_session.tool_output(call_id, turn.output))

    def _stop(self, turn: _Turn) -> None:
        """Stop a turn the user no longer wants. One not answered yet is cancelled (its question
        stays saved, no reply is); an answered one is only silenced: it finishes and is saved."""
        self._silence(turn)
        if turn.spoken.answered:
            if self._response_active:
                self._to_upstream(voice_live_session.cancel())
            return
        self._counts["cancelled"] += 1
        if turn.runner is not None:
            turn.runner.cancel()
            self._zombies.append(turn.runner)
        if turn.reader is not None:
            turn.reader.cancel()
        if turn.state in (_ACK, _CHECKING, _RUNNING):
            self._to_browser({"type": "turn_end", "turn": turn.no, "outcome": "stopped"})
        self._done(turn)

    def _done(self, turn: _Turn) -> None:
        turn.state = _DONE
        if self._waiting is turn:
            self._waiting = None
        if self._current is turn:
            self._current = None
            if self._waiting is not None:
                waiting, self._waiting = self._waiting, None
                self._begin(waiting)

    def _on_turn_checked(self, number: int, outcome: str) -> None:
        turn = self._turns.get(number)
        if turn is None or turn.state != _CHECKING:
            return
        if outcome == _NOT_APPROVED:
            # Revoked or rejected since the conversation opened: no analysis runs for it, and the
            # conversation ends at once (`ended` revoked, closed with CLOSE_NOT_APPROVED; the
            # browser's turn ends with the socket).
            log.warning("voice_live.not_approved conv=%s turn=%d", self.id, turn.no)
            self._waiting = None
            self._done(turn)
            self._finish(REVOKED)
            return
        if outcome != _CHAT_OK:
            self._fail(turn, lines.SESSION_GONE if outcome == _CHAT_GONE else speech.ERROR)
            return
        turn.runner = self._start_turn(turn.session_id, self._user, turn.question, mode="fast",
                                       context=turn.context, source=SOURCE, voice=True,
                                       session_factory=self._factory)
        turn.state, turn.started_at = _RUNNING, self._clock()
        turn.reader = asyncio.create_task(self._read_runner(turn))

    def _on_runner_event(self, number: int, ev: Dict[str, Any]) -> None:
        turn = self._turns.get(number)
        if turn is None or turn.state != _RUNNING:
            return
        self._activity()
        self._to_browser({"type": "turn_event", "turn": turn.no, "event": voice_reply.for_browser(ev)})
        spoken = turn.spoken.add(ev)
        if spoken is not None:
            self._result(turn, spoken)

    def _on_runner_end(self, number: int) -> None:
        turn = self._turns.get(number)
        if turn is None or turn.state != _RUNNING:
            return
        spoken = turn.spoken.finish()
        if spoken is not None:
            self._result(turn, spoken)
        outcome = "failed" if turn.result is not None and turn.result.status == voice_reply.FAILED else "done"
        self._to_browser({"type": "turn_end", "turn": turn.no, "outcome": outcome})
        self._done(turn)

    def _result(self, turn: _Turn, spoken: Spoken) -> None:
        if turn.result is not None or turn.output is not None:
            return
        turn.result = spoken
        self._queue.append(_Speech(spoken.words, _KIND_OF_STATUS[spoken.status], turn=turn, source=spoken.source))

    # ---- the clock ----
    def _on_tick(self) -> None:
        now = self._clock()
        turn = self._current
        if turn is not None and turn.state == _ACK and now > turn.deadline:
            self._busy(turn)
        elif turn is not None and turn.state == _CHECKING and now > turn.deadline:
            log.warning("voice_live.turn_check_timed_out conv=%s turn=%d", self.id, turn.no)
            self._fail(turn, speech.ERROR)
        elif turn is not None and turn.state == _RUNNING and turn.result is None and not turn.spoken.answered \
                and now - turn.started_at > MAX_TOOL_S:
            self._timed_out(turn)
        waiting = self._waiting
        if waiting is not None and now > waiting.deadline:
            self._waiting = None
            self._begin(waiting)
        if self._pending_create is not None and now - self._pending_create_at > PENDING_CREATE_TIMEOUT_S:
            self._says.pop(self._pending_create, None)
            self._pending_create = None
        self._unpark()
        if self._awaiting_user_reply and not self._user_speaking and self._committed_at is not None \
                and now - self._committed_at > AWAIT_REPLY_SETTLE_S:
            self._awaiting_user_reply = False
            self._committed_at = None
        self._zombies = [runner for runner in self._zombies if not runner.done]
        for response_id, verdict in self._gate.tick():
            reply = self._replies.get(response_id)
            if reply is not None:
                self._after_gate(reply, verdict)
        busy = (self._current is not None or self._response_active or self._queue
                or (self._browser_playing and now <= self._playing_until + PLAYBACK_IDLE_GRACE_S))
        if busy:
            self._last_activity = now
        elif now - self._last_activity > self._cfg.idle_s:
            self._finish(IDLE)
        if now - self._opened_at > self._cfg.max_s:
            self._finish(MAX_LENGTH)

    def _timed_out(self, turn: _Turn) -> None:
        log.warning("voice_live.turn_timed_out conv=%s turn=%d", self.id, turn.no)
        turn.runner.cancel()
        self._zombies.append(turn.runner)
        if turn.reader is not None:
            turn.reader.cancel()
        self._fail(turn, speech.ERROR)

    def _fail(self, turn: _Turn, words: str) -> None:
        """A turn that ends with no answer: `words` (a fixed line) said, as its result."""
        turn.result = Spoken(words, voice_reply.FAILED, voice_reply.FIXED)
        self._queue = [s for s in self._queue if s.turn is not turn]
        self._queue.append(_Speech(words, FIXED, turn=turn, source=voice_reply.FIXED))
        self._to_browser({"type": "turn_end", "turn": turn.no, "outcome": "failed"})
        self._done(turn)


class _Refused(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


_CODE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")


def _code(value: Any) -> str:
    """An error code from Voice Live, safe to log (never its message)."""
    return value if isinstance(value, str) and _CODE.match(value) else "unknown"


def _int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _item_id(value: Any) -> Optional[str]:
    """A conversation item's id from Voice Live (an empty one is none)."""
    return value if isinstance(value, str) and value else None


def _turn_check(factory: Callable[[], Any], user_id: int, session_id: int) -> str:
    """Whether a turn may run, read in one short session of its own: the user is still approved
    (re-read as every request re-reads it, deps.approved_user, so a revoked account loses live
    voice at its next question) and the chat still exists."""
    db = factory()
    try:
        try:
            approved_user(db, user_id)
        except HTTPException:
            return _NOT_APPROVED
        try:
            chat_service.get_session_or_404(db, session_id)
        except HTTPException:
            return _CHAT_GONE
        return _CHAT_OK
    finally:
        db.close()


@contextlib.contextmanager
def _logged_failure(conv: str, step: str):
    """One step of closing: a failure is logged and the next step still runs."""
    try:
        yield
    except Exception:
        log.exception("voice_live.close_step_failed conv=%s step=%s", conv, step)
