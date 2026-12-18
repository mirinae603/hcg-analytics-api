# tests/voice_live_fakes.py — fakes for the live conversation's tests: a browser socket, Azure Voice
# Live (scripted events with item ids and previous_item_id as Voice Live sends them, and a
# pre-generated reply spoken as given unless told to say it otherwise), a clock, a harness that
# runs one Conversation on its own event loop, and a reply in the shape the recordings show
# (recorded_reply).
from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any, Callable, Dict, List, Optional

from app.ai import voice_live_config, voice_live_session
from app.ai.voice_live_bridge import Conversation

CFG = voice_live_config.Settings("test-key-not-real-SECRET", "voicelive.test", "microsoft-realtime-flash-1",
                                 "en-IN-Priya:MAI-Voice-2.1-Flash", "2026-04-10", 120, 900, 4)
# Voice Live's audio: PCM16 at 24 kHz, 48 bytes a millisecond.
BYTES_PER_MS = 48
WAIT_S = 5.0
_CLOSED = object()


class Clock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeBrowser:
    """The browser's socket. It acknowledges each turn_start (accepted, with `session_id`) and
    reports playback_idle at each reply_end, unless told not to."""

    def __init__(self, session_id: Optional[int] = None, ack: bool = True, idle: bool = True,
                 context: Any = None):
        self.session_id, self.ack, self.idle, self.context = session_id, ack, idle, context
        self.messages: List[Dict[str, Any]] = []      # every text frame, parsed
        self.frames: List[Any] = []                   # every frame in order: dicts and bytes
        self.audio = bytearray()
        self.closed_with: Optional[int] = None
        self._q: Optional[asyncio.Queue] = None

    @property
    def q(self) -> asyncio.Queue:
        if self._q is None:
            self._q = asyncio.Queue()
        return self._q

    def push(self, message: Any) -> None:
        if isinstance(message, (bytes, bytearray)):
            self.q.put_nowait({"type": "websocket.receive", "bytes": bytes(message)})
        else:
            self.q.put_nowait({"type": "websocket.receive", "text": json.dumps(message)})

    def drop(self) -> None:
        self.q.put_nowait({"type": "websocket.disconnect", "code": 1006})

    async def receive(self) -> Dict[str, Any]:
        return await self.q.get()

    async def send_text(self, text: str) -> None:
        message = json.loads(text)
        self.messages.append(message)
        self.frames.append(message)
        if message["type"] == "turn_start" and self.ack:
            self.push({"type": "turn_ack", "turn": message["turn"], "accepted": True, "session_id": self.session_id,
                       "context": self.context})
        if message["type"] == "reply_end" and self.idle:
            self.push({"type": "playback_idle", "reply": message["reply"]})

    async def send_bytes(self, data: bytes) -> None:
        self.frames.append(bytes(data))
        self.audio += data

    async def close(self, code: int = 1000, reason: Optional[str] = None) -> None:
        self.closed_with = code

    def of(self, kind: str) -> List[Dict[str, Any]]:
        return [m for m in self.messages if m["type"] == kind]

    def types(self) -> List[str]:
        return [m["type"] for m in self.messages]


class FakeVoiceLive:
    """Azure Voice Live. It accepts the session (or refuses it with `refuse`, an error code),
    speaks every pre-generated reply as given (as `mutate(text)` when set), echoes its metadata
    (unless `echo` is False), answers response.cancel with a cancelled response.done, and records
    what it was sent. Scripted helpers push the events a user turn or a model reply makes."""

    def __init__(self, refuse: Optional[str] = None, echo: bool = True,
                 mutate: Optional[Callable[[str], str]] = None, speak: bool = True, audio_ms: int = 200):
        self.refuse, self.echo, self.mutate, self.speak, self.audio_ms = refuse, echo, mutate, speak, audio_ms
        self.sent: List[Dict[str, Any]] = []
        self.closed = self.aborted = False
        self._q: Optional[asyncio.Queue] = None
        self._n = 0
        self._items = 0
        self.active: Optional[str] = None
        # The user's last turn (its item id): a model reply's items follow it.
        self.user_item: Optional[str] = None

    @property
    def q(self) -> asyncio.Queue:
        if self._q is None:
            self._q = asyncio.Queue()
            self._q.put_nowait({"type": "session.created", "session": {"id": "sess_1"}})
        return self._q

    def push(self, *events: Dict[str, Any]) -> None:
        for event in events:
            self.q.put_nowait(event)

    def drop(self) -> None:
        self.q.put_nowait(_CLOSED)

    async def recv(self) -> Dict[str, Any]:
        event = await self.q.get()
        if event is _CLOSED:
            raise voice_live_session.UpstreamClosed()
        return event

    async def send(self, event: Dict[str, Any]) -> None:
        self.sent.append(event)
        kind = event["type"]
        if kind == "session.update":
            if self.refuse:
                self.push({"type": "error", "error": {"type": "invalid_request_error", "code": self.refuse,
                                                      "message": "secret detail SECRET"}})
            else:
                self.push({"type": "session.updated", "session": event["session"]})
        elif kind == "response.create" and "pre_generated_assistant_message" in event["response"] and self.speak:
            text = event["response"]["pre_generated_assistant_message"]["content"][0]["text"]
            metadata = event["response"].get("metadata") if self.echo else None
            self.reply(self.mutate(text) if self.mutate else text, metadata=metadata)
        elif kind == "response.cancel" and self.active:
            self.push({"type": "response.done", "response": {"id": self.active, "status": "cancelled", "output": []}})
            self.active = None

    async def close(self) -> None:
        self.closed = True

    def abort(self) -> None:
        self.aborted = True

    # ---- scripted events ----
    def next_id(self) -> str:
        self._n += 1
        return f"resp_{self._n}"

    def next_item(self, kind: str = "item") -> str:
        self._items += 1
        return f"{kind}_{self._items}"

    def user_turn(self) -> str:
        """The user speaks and stops: their turn is committed as a user item, its transcript still
        to come (transcript()). Returns the item's id."""
        item = self.next_item()
        self.push({"type": "input_audio_buffer.speech_started", "item_id": item},
                  {"type": "input_audio_buffer.speech_stopped", "item_id": item},
                  {"type": "input_audio_buffer.committed", "item_id": item, "previous_item_id": self.user_item},
                  {"type": "conversation.item.created", "previous_item_id": self.user_item,
                   "item": {"id": item, "type": "message", "role": "user", "status": "completed"}})
        self.user_item = item
        return item

    def transcript(self, item: str, text: str) -> None:
        self.push({"type": "conversation.item.input_audio_transcription.completed", "item_id": item,
                   "content_index": 0, "transcript": text})

    def user_speaks(self, text: str) -> str:
        item = self.user_turn()
        self.transcript(item, text)
        return item

    def reply(self, text: str, metadata: Optional[Dict[str, Any]] = None, audio_ms: Optional[int] = None,
              done: bool = True, usage: Optional[Dict[str, Any]] = None, call: Optional[tuple] = None) -> str:
        """A spoken reply: its whole transcript first, then its audio (as Voice Live sends it); with
        `call` ((name, args, call_id)), a function call between the two."""
        rid = self.next_id()
        self.active = rid
        audio = b"\x01\x00" * (BYTES_PER_MS // 2) * (self.audio_ms if audio_ms is None else audio_ms)
        events = [{"type": "response.created", "response": {"id": rid, "status": "in_progress",
                                                            **({"metadata": metadata} if metadata else {})}},
                  {"type": "response.output_item.added", "response_id": rid,
                   "item": {"id": f"item_{rid}", "type": "message", "role": "assistant"}}]
        for word in text.split(" "):
            events.append({"type": "response.audio_transcript.delta", "response_id": rid, "delta": word + " "})
        if call is not None:
            events += self.call_events(rid, *call)
        half = len(audio) // 2
        for chunk in (audio[:half], audio[half:]):
            events.append({"type": "response.audio.delta", "response_id": rid,
                           "delta": base64.b64encode(chunk).decode()})
        events += [{"type": "response.audio.done", "response_id": rid},
                   {"type": "response.audio_transcript.done", "response_id": rid, "transcript": text}]
        self.push(*events)
        if done:
            self.done(rid, usage=usage)
        return rid

    def done(self, rid: str, status: str = "completed", usage: Optional[Dict[str, Any]] = None) -> None:
        self.push({"type": "response.done", "response": {"id": rid, "status": status, "usage": usage or {
            "input_token_details": {"text_tokens": 10, "audio_tokens": 20, "cached_tokens": 5},
            "output_token_details": {"text_tokens": 3, "audio_tokens": 40}}}})
        if self.active == rid:
            self.active = None

    def call_events(self, rid: str, name: str, args: Dict[str, Any], call_id: Optional[str] = None,
                     after: Optional[str] = None) -> List[Dict[str, Any]]:
        """A function call of reply `rid`, as Voice Live sends it: its item (following `after`, by
        default the user's last turn), then its arguments."""
        item = self.next_item("tool")
        return [{"type": "response.output_item.added", "response_id": rid,
                 "item": {"id": item, "type": "function_call", "name": name, "call_id": call_id or f"call_{rid}"}},
                {"type": "conversation.item.created", "previous_item_id": after or self.user_item,
                 "item": {"id": item, "type": "function_call", "status": "in_progress"}},
                {"type": "response.function_call_arguments.done", "response_id": rid, "item_id": item,
                 "call_id": call_id or f"call_{rid}", "name": name, "arguments": json.dumps(args)}]

    def calls(self, name: str, args: Dict[str, Any], rid: Optional[str] = None, call_id: Optional[str] = None,
              done: bool = True, after: Optional[str] = None) -> str:
        """A model reply that calls a tool (answering the user turn `after`, by default their last)."""
        rid = rid or self.next_id()
        self.push({"type": "response.created", "response": {"id": rid, "status": "in_progress"}},
                  *self.call_events(rid, name, args, call_id, after))
        if done:
            self.done(rid)
        return rid

    def line_then_call(self, text: str, name: str, args: Dict[str, Any], call_id: Optional[str] = None,
                       audio_ms: Optional[int] = None) -> str:
        """A model reply that says a line of its own and then calls a tool, in the order the
        recordings show: the line's transcript, the call, then the line's audio, then
        response.done (every recorded call came before its line's first audio)."""
        rid = self.reply(text, done=False, audio_ms=audio_ms, call=(name, args, call_id))
        self.done(rid)
        return rid

    def of(self, kind: str) -> List[Dict[str, Any]]:
        return [e for e in self.sent if e["type"] == kind]

    def says(self) -> List[str]:
        return [e["response"]["pre_generated_assistant_message"]["content"][0]["text"]
                for e in self.of("response.create") if "pre_generated_assistant_message" in e["response"]]

    def outputs(self) -> List[Dict[str, Any]]:
        return [{"call_id": e["item"]["call_id"], **json.loads(e["item"]["output"])}
                for e in self.of("conversation.item.create")]


# Small talk as Voice Live sent it (events_gpt-4.1-mini.json): token deltas, the last mark with
# nothing after it.
RECORDED_SMALL_TALK = ["Hello", "!", " Yes", ",", " I", " can", " hear", " you", ".", " How", " can", " I", " assist",
                       " you", " with", " H", "CG", " hospital", " data", " today", "?"]


async def recorded_reply(h: "Harness", tokens: List[str], first_audio_s: float, delivery_s: float, chunks: int = 10,
                         chunk_ms: int = 300, metadata: Optional[Dict[str, Any]] = None) -> str:
    """A reply in the shape the recordings show: its transcript deltas (no space after the last
    mark), its first audio `first_audio_s` later, its audio over `delivery_s` on the clock, then
    audio.done, transcript.done and response.done together, after all the audio (unless the
    bridge cancelled it)."""
    up = h.upstream
    rid = up.next_id()
    up.active = rid
    up.push({"type": "response.created", "response": {"id": rid, "status": "in_progress",
                                                      **({"metadata": metadata} if metadata else {})}},
            {"type": "response.output_item.added", "response_id": rid, "item": {"id": f"item_{rid}", "type": "message"}})
    for token in tokens:
        up.push({"type": "response.audio_transcript.delta", "response_id": rid, "delta": token})
    await settle()
    await h.advance(first_audio_s)
    chunk = base64.b64encode(b"\x01\x00" * (BYTES_PER_MS // 2) * chunk_ms).decode()
    for _ in range(chunks):
        if up.active != rid:
            break
        up.push({"type": "response.audio.delta", "response_id": rid, "delta": chunk})
        await settle(0.02)
        await h.advance(delivery_s / chunks)
    if up.active == rid:
        up.push({"type": "response.audio.done", "response_id": rid},
                {"type": "response.audio_transcript.done", "response_id": rid, "transcript": "".join(tokens)})
        up.done(rid)
    await settle(0.1)
    return rid


async def until(condition: Callable[[], bool], what: str = "", timeout: float = WAIT_S) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what or condition}")
        await asyncio.sleep(0.005)


async def settle(seconds: float = 0.05) -> None:
    await asyncio.sleep(seconds)


class Harness:
    """One Conversation with fakes on both sides, run as a task of the running loop."""

    def __init__(self, user: Any, factory: Any, browser: FakeBrowser, upstream: FakeVoiceLive,
                 clock: Optional[Clock] = None, cfg: voice_live_config.Settings = CFG, tick_s: float = 0.005,
                 start_turn: Any = None):
        self.browser, self.upstream, self.clock = browser, upstream, clock or Clock()

        async def connect(_cfg):
            return upstream

        self.conversation = Conversation(browser, user, cfg, factory, connect=connect, start_turn=start_turn,
                                         clock=self.clock, tick_s=tick_s)
        self.task: Optional[asyncio.Task] = None

    async def start(self, ready: bool = True) -> "Harness":
        self.task = asyncio.create_task(self.conversation.run())
        if ready:
            await until(lambda: self.browser.of("ready"), "ready")
        return self

    async def end(self) -> None:
        self.browser.push({"type": "end"})
        await asyncio.wait_for(self.task, WAIT_S)

    async def advance(self, seconds: float) -> None:
        self.clock.now += seconds
        await settle(0.03)
