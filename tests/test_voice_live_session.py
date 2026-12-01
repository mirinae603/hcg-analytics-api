# tests/test_voice_live_session.py — what is sent to Azure Voice Live (app/ai/voice_live_session.py):
# the session it is opened with (golden), the instructions and tools (no digit anywhere the model
# reads as its own words), each event builder, and connect() against a local WebSocket server:
# the key only in the api-key header, never in the URL, the open and close timeouts honoured, and
# the key never in the logs even at DEBUG.
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time

import pytest
from websockets.asyncio.server import serve

from app.ai import voice_live_config, voice_live_session as S

KEY = "voice-live-key-0123456789-SECRET"
# The real connect(), taken before conftest's autouse fixture replaces it for every test: here it
# only ever reaches a server on 127.0.0.1.
connect = S.connect
# The local test server's own logger, kept quiet: it would log the headers it receives.
_SERVER_LOG = logging.getLogger("tests.voice_live.server")
_SERVER_LOG.setLevel(logging.WARNING)
CFG = voice_live_config.Settings(KEY, "centralindia.api.cognitive.microsoft.com", "microsoft-realtime-flash-1",
                                 "en-IN-Priya:MAI-Voice-2.1-Flash", "2026-04-10", 120, 900, 4)


def test_the_session_config():
    assert S.session_config(CFG) == {"type": "session.update", "session": {
        "modalities": ["text", "audio"],
        "instructions": S.INSTRUCTIONS,
        "voice": {"name": "en-IN-Priya:MAI-Voice-2.1-Flash", "type": "azure-standard", "rate": "1.15"},
        "input_audio_format": "pcm16",
        "input_audio_sampling_rate": 16000,
        "output_audio_format": "pcm16",
        "turn_detection": {"type": "azure_semantic_vad", "threshold": 0.5, "silence_duration_ms": 500,
                           "remove_filler_words": True, "interrupt_response": True, "auto_truncate": False,
                           "languages": ["en"]},
        "input_audio_noise_reduction": {"type": "azure_deep_noise_suppression"},
        "input_audio_echo_cancellation": {"type": "server_echo_cancellation"},
        "input_audio_transcription": {"model": "azure-speech", "language": "en-IN",
                                      "phrase_list": ["HCG", "formulary", "Attis", "GRN", "out of formulary", "MNC",
                                                      "immunotherapy"]},
        "tools": [S.ASK_TOOL, S.STOP_TOOL, S.REPEAT_TOOL],
        "tool_choice": "auto",
    }}
    assert "interim_response" not in S.session_config(CFG)["session"]
    assert [t["name"] for t in S.session_config(CFG)["session"]["tools"]] == [
        "ask_hcg_analytics", "stop_analysis", "repeat_last_answer"]


def test_the_voice_speaks_at_the_configured_rate_as_a_string(monkeypatch):
    """Voice Live takes the rate as a string ("0.5"-"1.5") in the voice object; the session sends
    the default 1.15 unless AZURE_VOICELIVE_RATE says otherwise."""
    monkeypatch.setenv("AZURE_SPEECH_KEY", KEY)
    monkeypatch.setenv("AZURE_SPEECH_REGION", "centralindia")
    for name in ("VOICE_LIVE", "AZURE_VOICELIVE_ENDPOINT", "AZURE_VOICELIVE_KEY", "AZURE_VOICELIVE_RATE"):
        monkeypatch.delenv(name, raising=False)
    voice = S.session_config(voice_live_config.settings())["session"]["voice"]
    assert voice["rate"] == "1.15" and isinstance(voice["rate"], str)
    monkeypatch.setenv("AZURE_VOICELIVE_RATE", "0.9")
    assert S.session_config(voice_live_config.settings())["session"]["voice"] == {
        "name": "en-IN-Priya:MAI-Voice-2.1-Flash", "type": "azure-standard", "rate": "0.9"}


def test_nothing_the_model_reads_holds_a_digit():
    texts = [S.INSTRUCTIONS] + [t["description"] for t in (S.ASK_TOOL, S.STOP_TOOL, S.REPEAT_TOOL)]
    for text in texts:
        assert not re.search(r"\d", text), text


# Wording L of the round-7 live probe (hcg-work/v7-voice-live/round7): the data-question bullets and
# ask_hcg_analytics' description, exactly.
HARD_RULE = ("- Hard rule: a reply to a data question ALWAYS calls ask_hcg_analytics, in that same reply. Never say "
             "you are checking, looking up or pulling up anything unless that same reply calls ask_hcg_analytics: a "
             "line without the call leaves the user in silence.")
SAY_NOTHING = ("- Call it straight away, the first data question of the conversation included, and say nothing before "
               "or after the call: the answer takes a little while and is spoken to the user for you. Say nothing "
               "with stop_analysis or repeat_last_answer either.")
ASK_DESCRIPTION = ("Answers a question about HCG's pharmacy and hospital data with checked figures and says the answer "
                   "to the user; the full answer also appears in the chat. Call it straight away for every data "
                   "question, saying nothing before or after the call: the answer is spoken for you. Never say you "
                   "are checking without calling it. Returns {status, spoken_to_user}.")


def test_the_call_is_a_hard_rule_made_straight_away_with_nothing_said_before_or_after_it():
    """Asked for a line first (round 4), flash-1 said it and ended its reply with no call in 7 of 9
    live data steps. With the call a hard rule (round 5) it called 10 of 10 times; with a short line
    before every call as well (round 6, wording K) 30 of 30, and the user found the line static.
    Wording L (round 7) keeps K's hard rule word for word and asks for the call straight away with
    nothing said before or after it: 30 of 30 calls in the probe (36 of 36 with a smoke run), no word
    before or after any, under two greetings; the one wording that reworded the hard rule asked
    "which hospital?" instead of calling on two follow-ups in ten. No line is asked for anywhere, and
    no fixed waiting line either: Voice Live's interim_response (fixed lines, or none at all in the
    live tests) is not used."""
    data = S.INSTRUCTIONS.split("Everything else:")[0]
    lines = data.split("\n")
    assert lines[3:5] == [HARD_RULE, SAY_NOTHING]
    assert S.ASK_TOOL["description"] == ASK_DESCRIPTION
    for text in (S.INSTRUCTIONS, ASK_DESCRIPTION):
        for gone in ("short line", "three to six", "Sure, checking that now.", "One moment, let me look.",
                     "Okay, looking into it.", "Vary the line", "optional"):
            assert gone not in text, gone
    assert "interim_response" not in S.session_config(CFG)["session"]


def test_a_question_that_did_not_come_through_is_asked_again_by_the_model():
    """NOT_HEARD: the model asks the user, in its own words, to say it again, in a reply that may
    call no tool (so it cannot pass the same question on again)."""
    assert f"{S.NOT_HEARD} means their question did not come through" in S.INSTRUCTIONS
    assert S.ask_again() == {"type": "response.create", "response": {"tool_choice": "none"}}


def test_the_event_builders():
    assert S.append(b"\x01\x00\x02\x00") == {"type": "input_audio_buffer.append",
                                             "audio": base64.b64encode(b"\x01\x00\x02\x00").decode()}
    assert S.truncate("item_1", 1830.7) == {"type": "conversation.item.truncate", "item_id": "item_1",
                                            "content_index": 0, "audio_end_ms": 1830}
    assert S.say("Hello there.", "abc") == {"type": "response.create", "response": {
        "metadata": {"hcg_say": "abc"},
        "pre_generated_assistant_message": {"type": "message", "role": "assistant",
                                            "content": [{"type": "text", "text": "Hello there."}]}}}
    out = S.tool_output("call_1", {"status": "answered", "spoken_to_user": "₹ words"})
    assert out == {"type": "conversation.item.create", "item": {
        "type": "function_call_output", "call_id": "call_1",
        "output": '{"status":"answered","spoken_to_user":"₹ words"}'}}
    assert S.cancel() == {"type": "response.cancel"}


def test_the_limits_are_named():
    assert (S.UPSTREAM_OPEN_TIMEOUT_S, S.UPSTREAM_CLOSE_TIMEOUT_S, S.UPSTREAM_MAX_MESSAGE_BYTES, S.UPSTREAM_PING_S) == \
        (5.0, 2.0, 1024 * 1024, 20.0)
    assert (S.INPUT_RATE, S.OUTPUT_RATE, S.VAD_THRESHOLD, S.VAD_SILENCE_MS) == (16000, 24000, 0.5, 500)


# ---------- connect() against a local server ----------
def _local(cfg_port: int) -> voice_live_config.Settings:
    return voice_live_config.Settings(KEY, f"127.0.0.1:{cfg_port}", "microsoft-realtime-flash-1",
                                      "en-IN-Priya:MAI-Voice-2.1-Flash", "2026-04-10", 120, 900, 4)


def _ws_url(monkeypatch):
    # The local server speaks plain ws://; Azure is wss://.
    real = voice_live_config.url
    monkeypatch.setattr(voice_live_config, "url", lambda cfg: real(cfg).replace("wss://", "ws://", 1))


def test_connect_sends_the_key_in_a_header_only_and_relays_events(monkeypatch, caplog):
    _ws_url(monkeypatch)
    seen = {}

    async def handler(ws):
        seen["path"] = ws.request.path
        seen["key"] = ws.request.headers.get("api-key")
        await ws.send(json.dumps({"type": "session.created"}))
        await ws.send("not json")
        await ws.send(json.dumps(["not", "an", "object"]))
        await ws.send(json.dumps({"type": "session.updated"}))
        seen["got"] = json.loads(await ws.recv())

    async def main():
        async with serve(handler, "127.0.0.1", 0, logger=_SERVER_LOG) as server:
            port = server.sockets[0].getsockname()[1]
            upstream = await connect(_local(port))
            first = await upstream.recv()
            second = await upstream.recv()
            await upstream.send(S.cancel())
            await asyncio.sleep(0.05)
            await upstream.close()
            return first, second

    with caplog.at_level(logging.DEBUG):
        first, second = asyncio.run(main())
    assert first == {"type": "session.created"} and second == {"type": "session.updated"}
    assert seen["key"] == KEY and KEY not in seen["path"] and "api-version=2026-04-10" in seen["path"]
    assert seen["got"] == {"type": "response.cancel"}
    assert KEY not in caplog.text


def test_a_server_that_never_answers_the_handshake_times_out(monkeypatch):
    _ws_url(monkeypatch)
    monkeypatch.setattr(S, "UPSTREAM_OPEN_TIMEOUT_S", 0.3)

    async def main():
        async def silent(reader, writer):
            await asyncio.sleep(5)

        server = await asyncio.start_server(silent, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        started = time.monotonic()
        try:
            with pytest.raises((TimeoutError, asyncio.TimeoutError)):
                await connect(_local(port))
        finally:
            server.close()
        return time.monotonic() - started

    assert asyncio.run(main()) < 2


def test_a_closed_connection_is_upstream_closed(monkeypatch):
    _ws_url(monkeypatch)

    async def handler(ws):
        await ws.close()

    async def main():
        async with serve(handler, "127.0.0.1", 0, logger=_SERVER_LOG) as server:
            upstream = await connect(_local(server.sockets[0].getsockname()[1]))
            with pytest.raises(S.UpstreamClosed):
                await upstream.recv()
            with pytest.raises(S.UpstreamClosed):
                await upstream.send(S.cancel())

    asyncio.run(main())


def test_the_websockets_logger_never_passes_debug():
    assert S._WS_LOG.level == logging.INFO and not S._WS_LOG.isEnabledFor(logging.DEBUG)


def test_without_the_clamp_websockets_would_log_the_key(monkeypatch, caplog):
    # Why _WS_LOG is held at INFO: at DEBUG the handshake's request headers are logged.
    _ws_url(monkeypatch)
    monkeypatch.setattr(S._WS_LOG, "level", logging.DEBUG)

    async def handler(ws):
        await ws.close()

    async def main():
        async with serve(handler, "127.0.0.1", 0, logger=_SERVER_LOG) as server:
            upstream = await connect(_local(server.sockets[0].getsockname()[1]))
            await upstream.close()

    with caplog.at_level(logging.DEBUG, logger="app.ai.voice_live.ws"):
        asyncio.run(main())
    assert KEY in caplog.text
