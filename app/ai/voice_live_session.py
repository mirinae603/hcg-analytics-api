"""The Azure Voice Live side of a live conversation: the session it is opened with, the events
this server sends it, and the connection.

Every event is built here, as plain dicts, so the bridge (app/ai/voice_live_bridge.py) never
spells one out and a test can check each against Voice Live's API (2026-04-10). connect() opens
the WebSocket with the key in the api-key header only (never in the URL), within bounded times,
and with its own logger held at INFO: the websockets library logs the handshake's headers, the
key among them, at DEBUG.

The session: Voice Live listens (Azure speech-to-text with HCG's words as a phrase list), cleans
the sound (deep noise suppression, server echo cancellation), decides when the user has finished
(azure_semantic_vad, filler words ignored while the assistant speaks) and stops its own reply
when the user speaks over it. Its model talks with the user and calls three tools; every figure
the user hears comes from ask_hcg_analytics, said through a pre-generated message (say()), so
its wording is exact. While a question is worked on the user hears nothing: the model calls
ask_hcg_analytics straight away, saying nothing before or after the call, and the next words are
the answer's summary (the chat shows the question being worked on); the bridge mutes any word of
a reply that calls it (voice_live_speech.SpeechGate.before_call). The instructions and the tool's
description were measured live (hcg-work/v7-voice-live/round5 to round7). Asked for a line first
(round 4: "Sure, checking KR's compliance now."), flash-1 said it and ended its reply with no call
in 7 of 9 live data steps. With the call a hard rule (round 5) it called 10 of 10 times; with a
short line required before every call as well (round 6) it called 30 of 30 times, and the user
found the line static. With that hard rule kept word for word and "say nothing before or after
the call" (round 7, wording L) it called 30 of 30 times in the probe, 36 of 36 with a smoke run,
with no word before or after any call, first questions and follow-ups included, under two
greetings; a wording that reworded the hard rule asked "which hospital?" instead of calling on
two follow-ups in ten. The bridge makes a lookup the model promised and did not make
(voice_live_bridge, _look_up_instead), and the promise itself is never heard
(voice_live_speech.promises_lookup). Voice Live's own interim_response is not used: its
static kind says fixed lines, its llm kind never spoke in the live tests, and either would also
fire on stop_analysis ("Let me check that" before "Okay, I've stopped").
"""
from __future__ import annotations

import base64
import json
import logging
from typing import Any, Dict

from websockets.asyncio.client import connect as _ws_connect
from websockets.exceptions import ConnectionClosed

from app.ai import voice_live_config

# The connection: how long to open it, how long a close may wait for Azure's reply, the largest
# event read (an audio delta is a few KB, a session.updated echo a few tens of KB), and how often
# to ping (Azure closes an idle connection; a proxy may drop one sooner).
UPSTREAM_OPEN_TIMEOUT_S = 5.0
UPSTREAM_CLOSE_TIMEOUT_S = 2.0
UPSTREAM_MAX_MESSAGE_BYTES = 1024 * 1024
UPSTREAM_PING_S = 20.0
# The audio: what the browser sends (PCM16 mono, its capture worklet's rate) and what Voice Live
# sends back (PCM16 mono at its default rate).
INPUT_RATE = 16000
OUTPUT_RATE = 24000
# Turn detection: how sure the end-of-speech model must be, and the silence it waits for. The
# live tests of 2026-11-30 answered small talk 0.48 s after the end of speech with these.
VAD_THRESHOLD = 0.5
VAD_SILENCE_MS = 500
# The words Azure's speech-to-text should expect: the app's names and terms.
PHRASE_LIST = ("HCG", "formulary", "Attis", "GRN", "out of formulary", "MNC", "immunotherapy")
TRANSCRIPTION_LANGUAGE = "en-IN"

# No digits: the model must never speak a figure of its own (a test holds it to that).
INSTRUCTIONS = """You are the voice of HCG's pharmacy analytics assistant, talking with a hospital pharmacy or finance colleague in Indian English. Talk naturally and briefly, like a helpful colleague on a call: one or two short sentences at a time.
Data questions:
- For ANY question about HCG's data (sales, revenue, margin, spend, purchases, prices, stock, formulary compliance, vendors, hospitals, products, trends, comparisons), including a follow-up or an answer to a clarifying question, call ask_hcg_analytics with what the user said, in their own words. If they said it in pieces, join the pieces. Do not add facts, figures or your own interpretation; the analysis already knows the conversation.
- Hard rule: a reply to a data question ALWAYS calls ask_hcg_analytics, in that same reply. Never say you are checking, looking up or pulling up anything unless that same reply calls ask_hcg_analytics: a line without the call leaves the user in silence.
- Call it straight away, the first data question of the conversation included, and say nothing before or after the call: the answer takes a little while and is spoken to the user for you. Say nothing with stop_analysis or repeat_last_answer either.
- Never say a number, amount, percentage, count, date or ranking yourself. Results are spoken to the user for you. If the user states a figure, do not confirm or deny it: ask ask_hcg_analytics.
- If the user asks you to repeat or say again the last answer, call repeat_last_answer.
- A result's status tells you what happened: answered and needs_detail were already said to the user (needs_detail was a question to them: wait for their reply); busy, failed and cancelled were also said. Do not repeat or rephrase any of them. not_heard means their question did not come through: in one short sentence of your own, ask them to say it again.
- While a question is being worked on, answer anything else briefly and without figures. If the user changes the question, call ask_hcg_analytics with the new one. If they say stop, cancel or never mind, call stop_analysis.
Everything else:
- Greetings, thanks, small talk and what you can do: answer at once, warmly, in one sentence, without a tool.
- If you did not catch what the user said, ask them to say it again.
- Never mention tools, functions, the screen, charts or tables. No lists, markdown or emojis."""

ASK = "ask_hcg_analytics"
STOP = "stop_analysis"
REPEAT = "repeat_last_answer"
ASK_TOOL = {
    "type": "function", "name": ASK,
    "description": ("Answers a question about HCG's pharmacy and hospital data with checked figures and says the "
                    "answer to the user; the full answer also appears in the chat. Call it straight away for every "
                    "data question, saying nothing before or after the call: the answer is spoken for you. Never say "
                    "you are checking without calling it. Returns {status, spoken_to_user}."),
    "parameters": {"type": "object", "required": ["question"], "properties": {
        "question": {"type": "string", "description": "The user's question in their own words."}}},
}
STOP_TOOL = {
    "type": "function", "name": STOP, "description": "Stops the data question still being worked on.",
    "parameters": {"type": "object", "properties": {}},
}
REPEAT_TOOL = {
    "type": "function", "name": REPEAT, "description": "Says the last answer again, word for word.",
    "parameters": {"type": "object", "properties": {}},
}
# The key a pre-generated reply carries in its metadata, so the bridge knows which reply is its own.
SAY_METADATA_KEY = "hcg_say"
# The status of an ask_hcg_analytics call whose question did not come through (none was passed
# on, or the user's words of the turn never came): the model asks the user to say it again.
NOT_HEARD = "not_heard"

# websockets logs every handshake header at DEBUG, the api-key among them. Its records go to this
# logger, which never passes anything below INFO, whatever the app's logging is set to.
_WS_LOG = logging.getLogger("app.ai.voice_live.ws")
_WS_LOG.setLevel(logging.INFO)


def session_config(cfg: voice_live_config.Settings) -> Dict[str, Any]:
    return {"type": "session.update", "session": {
        "modalities": ["text", "audio"],
        "instructions": INSTRUCTIONS,
        "voice": {"name": cfg.voice, "type": "azure-standard", "rate": cfg.rate},
        "input_audio_format": "pcm16",
        "input_audio_sampling_rate": INPUT_RATE,
        "output_audio_format": "pcm16",
        "turn_detection": {"type": "azure_semantic_vad", "threshold": VAD_THRESHOLD,
                           "silence_duration_ms": VAD_SILENCE_MS, "remove_filler_words": True,
                           "interrupt_response": True, "auto_truncate": False, "languages": ["en"]},
        "input_audio_noise_reduction": {"type": "azure_deep_noise_suppression"},
        "input_audio_echo_cancellation": {"type": "server_echo_cancellation"},
        "input_audio_transcription": {"model": "azure-speech", "language": TRANSCRIPTION_LANGUAGE,
                                      "phrase_list": list(PHRASE_LIST)},
        "tools": [ASK_TOOL, STOP_TOOL, REPEAT_TOOL],
        "tool_choice": "auto",
    }}


def append(pcm: bytes) -> Dict[str, Any]:
    return {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode("ascii")}


def truncate(item_id: str, ms: int) -> Dict[str, Any]:
    """What the user heard of an assistant reply: Voice Live keeps only that much of it."""
    return {"type": "conversation.item.truncate", "item_id": item_id, "content_index": 0, "audio_end_ms": int(ms)}


def say(text: str, say_id: str) -> Dict[str, Any]:
    """A reply of exactly `text`: Voice Live speaks it as it is and adds it to the conversation."""
    return {"type": "response.create", "response": {
        "metadata": {SAY_METADATA_KEY: say_id},
        "pre_generated_assistant_message": {"type": "message", "role": "assistant",
                                            "content": [{"type": "text", "text": text}]}}}


def tool_output(call_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "conversation.item.create", "item": {
        "type": "function_call_output", "call_id": call_id,
        "output": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}}


def cancel() -> Dict[str, Any]:
    return {"type": "response.cancel"}


def ask_again() -> Dict[str, Any]:
    """A reply of the model's own that may call no tool: after a call whose question did not come
    through (status NOT_HEARD), it asks the user, in its own words, to say it again."""
    return {"type": "response.create", "response": {"tool_choice": "none"}}


class UpstreamClosed(Exception):
    """The Voice Live connection is closed."""


class Upstream:
    """An open Voice Live connection: JSON events in and out."""

    def __init__(self, ws: Any):
        self._ws = ws

    async def send(self, event: Dict[str, Any]) -> None:
        try:
            await self._ws.send(json.dumps(event, ensure_ascii=False, separators=(",", ":")))
        except ConnectionClosed:
            raise UpstreamClosed() from None

    async def recv(self) -> Dict[str, Any]:
        """The next event. A frame that is not a JSON object is skipped."""
        while True:
            try:
                raw = await self._ws.recv()
            except ConnectionClosed:
                raise UpstreamClosed() from None
            try:
                event = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if isinstance(event, dict):
                return event

    async def close(self) -> None:
        await self._ws.close()

    def abort(self) -> None:
        """Drop the connection at once, without the closing handshake."""
        transport = getattr(self._ws, "transport", None)
        if transport is not None:
            transport.abort()


async def connect(cfg: voice_live_config.Settings) -> Upstream:
    ws = await _ws_connect(voice_live_config.url(cfg), additional_headers=voice_live_config.headers(cfg),
                           user_agent_header=None, compression=None, open_timeout=UPSTREAM_OPEN_TIMEOUT_S,
                           close_timeout=UPSTREAM_CLOSE_TIMEOUT_S, max_size=UPSTREAM_MAX_MESSAGE_BYTES,
                           ping_interval=UPSTREAM_PING_S, logger=_WS_LOG)
    return Upstream(ws)
