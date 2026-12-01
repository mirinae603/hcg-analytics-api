"""Check the AI Analyst's Azure OpenAI settings in a few seconds, without running a question.

    .venv/bin/python -m app.ai.check_connection

Reads the same settings the app reads (.env in the current folder, then the environment) and
makes one tiny call to each deployment: the main model, the mini model, the embeddings
model and, when it is set up, the voice (speech-to-text) model, which is sent one second of
silence. Prints OK or the exact reason it failed (wrong key or endpoint, missing deployment,
unsupported API version). The key is never printed; only its length, because a key pasted
together with the text around it is the commonest mistake (an Azure key is 32 or 84
characters with no spaces).

When spoken replies are set up (AZURE_SPEECH_KEY, app/ai/tts.py) it also checks Azure AI
Speech: that the region offers the voice (a free call), then one tiny synthesis ("OK.").
Like the voice check it runs only once the chat key is there.

When the live conversation is set up (app/ai/voice_live_config.py) it opens one Voice Live
session, sends it the conversation's settings (voice_live_session.session_config) and waits for
Azure to accept them, which proves the model and the voice; nothing is said, so only the seconds
the session is open are billed.
"""
from __future__ import annotations

import asyncio
import io
import os
import sys
import wave


def _reason(e: Exception) -> str:
    status = getattr(e, "status_code", None)
    body = getattr(e, "body", None)
    msg = str((body.get("message") if isinstance(body, dict) else None) or e)
    hint = {401: "the key or the endpoint is wrong",
            403: "the key has no access to this resource",
            404: "no deployment with this name on this resource (or the endpoint is wrong)",
            400: "the request was refused, often an API version this resource does not support",
            429: "rate-limited; the settings themselves are fine"}.get(status, "")
    return f"{type(e).__name__} {status or ''} — {hint + ': ' if hint else ''}{msg[:200]}"


def main() -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.getcwd(), ".env"))
    except ImportError:
        pass
    from openai import AzureOpenAI

    key = os.getenv("AZURE_OPENAI_API_KEY") or ""
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "https://ed-gpt.openai.azure.com")
    version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
    main_d = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    mini_d = (os.getenv("AZURE_OPENAI_MINI_DEPLOYMENT") or os.getenv("AZURE_OPENAI_DEPLOYMENT_MINI")
              or "gpt-4o-mini")
    embed_d = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-large")

    print(f"endpoint    {endpoint}")
    print(f"api version {version}")
    print(f"key         {'set' if key else 'MISSING'}, {len(key)} characters"
          + (" — contains spaces, so more than the key was pasted" if " " in key.strip() else ""))
    if not key:
        return 1

    client = AzureOpenAI(azure_endpoint=endpoint, api_key=key.strip(), api_version=version,
                         timeout=30, max_retries=0)
    ok = True
    for label, dep in (("main model", main_d), ("mini model", mini_d)):
        try:
            r = client.chat.completions.create(model=dep, max_tokens=3, temperature=0,
                                               messages=[{"role": "user", "content": "Reply OK"}])
            print(f"{label:<11} {dep}: OK ({r.model})")
        except Exception as e:  # noqa: BLE001 — every failure is reported, none is fatal
            ok = False
            print(f"{label:<11} {dep}: FAILED — {_reason(e)}")
    try:
        client.embeddings.create(model=embed_d, input=["ok"])
        print(f"embeddings  {embed_d}: OK")
    except Exception as e:  # noqa: BLE001
        # optional: routing falls back to keyword rules without it
        print(f"embeddings  {embed_d}: FAILED (optional, the chat still works) — {_reason(e)}")
    voice_ok = _check_voice()
    speech_ok = _check_speech()
    live_ok = _check_voice_live()
    return 0 if (voice_ok and speech_ok and live_ok and ok) else 1


def _silence_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    """A short silent mono WAV: enough for the transcribe deployment to answer, no speech."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def _check_voice() -> bool:
    """The voice model, read the way POST /ai/transcribe reads it (app/ai/transcribe.py).
    Not set up is not a failure: the chat just shows no mic."""
    from openai import AzureOpenAI
    from app.ai import transcribe
    cfg = transcribe.settings()
    if cfg is None:
        print("voice       not set up (AZURE_OPENAI_TRANSCRIBE_DEPLOYMENT is empty): the chat shows no mic")
        return True
    if cfg.endpoint != os.getenv("AZURE_OPENAI_ENDPOINT", cfg.endpoint):
        print(f"voice       on its own resource {cfg.endpoint}")
    client = AzureOpenAI(azure_endpoint=cfg.endpoint, api_key=cfg.key, api_version=cfg.api_version,
                         timeout=30, max_retries=0)
    try:
        r = client.audio.transcriptions.create(model=cfg.deployment, file=("check.wav", _silence_wav(), "audio/wav"),
                                               response_format="json")
        heard = (getattr(r, "text", "") or "").strip()
        print(f"voice       {cfg.deployment}: OK (api version {cfg.api_version}"
              + (f"; heard {heard!r} in silence" if heard else "") + ")")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"voice       {cfg.deployment}: FAILED — {_reason(e)}")
        return False


# What a refusal from Azure AI Speech most often means, by its HTTP status.
_SPEECH_HINTS = {401: "the key or the region is wrong",
                 403: "the key has no access",
                 400: "the voice name or output format was refused",
                 429: "rate-limited; the settings themselves are fine"}


def _speech_reason(e) -> str:
    hint = _SPEECH_HINTS.get(e.upstream, "")
    return f"{e.cause or e.message}{' — ' + hint if hint else ''}"


def _check_speech() -> bool:
    """Spoken replies, read the way POST /ai/speak reads them (app/ai/tts.py). Not set up is
    not a failure: a voice conversation then shows the reply on screen."""
    from app.ai import tts
    cfg = tts.settings()
    if cfg is None:
        bad = tts.problem()
        if bad:
            print(f"speech      FAILED — {bad} is not valid, so spoken replies are off")
            return False
        print("speech      not set up (AZURE_SPEECH_KEY / AZURE_SPEECH_REGION empty): "
              "conversations show the reply on screen instead")
        return True
    raw_key = os.getenv("AZURE_SPEECH_KEY") or ""
    print(f"speech      region {cfg.region}, voice {cfg.voice}")
    print(f"speech key  set, {len(cfg.key)} characters"
          + (" — contains spaces, so more than the key was pasted" if " " in raw_key.strip() else ""))
    try:
        names = tts.voice_names(cfg)
    except tts.SpeechError as e:
        print(f"speech      voice list: FAILED — {_speech_reason(e)}")
        return False
    # A voice missing from the region's list is still tried: the MAI voices (en-IN-Priya:MAI-...)
    # may not be listed there and still synthesise. Only a failed synthesis is a failure.
    listed = cfg.voice in names
    try:
        audio, _mime = tts.synthesise("OK.", retries=0)
    except tts.SpeechError as e:
        locale = "-".join(cfg.voice.split("-")[:2])
        offered = [n for n in names if n.startswith(locale + "-") and (n.endswith("Neural") or ":" in n)][:5]
        print(f"speech      {cfg.voice}: FAILED — {_speech_reason(e)}"
              + ("" if listed else f"; the voice is not in region {cfg.region}'s voice list"
                 + (f"; {locale} voices there: {', '.join(offered)}" if offered else "")))
        return False
    note = "" if listed else "not in the region's voice list; synthesis works; "
    print(f"speech      {cfg.voice}: OK ({note}{len(audio)} bytes, {cfg.fmt})")
    return True


def _check_voice_live() -> bool:
    """The live conversation, opened the way a conversation opens it (app/ai/voice_live_bridge.py).
    Not set up is not a failure: the chat's Talk then holds the HTTPS conversation."""
    from app.ai import voice_live_config
    cfg = voice_live_config.settings()
    if cfg is None:
        bad = voice_live_config.problem()
        if bad:
            print(f"live voice  FAILED — {bad} is not valid, so live conversations are off")
            return False
        print("live voice  not set up (VOICE_LIVE off, or no Speech key / region): Talk uses the HTTPS conversation")
        return True
    print(f"live voice  {cfg.host}, model {cfg.model}, voice {cfg.voice}, api version {cfg.api_version}")
    try:
        asyncio.run(_open_voice_live(cfg))
    except _LiveRefused as e:
        print(f"live voice  FAILED — Voice Live refused the session: {e.code}")
        return False
    except Exception as e:  # noqa: BLE001 — every failure is reported, none is fatal
        print(f"live voice  FAILED — {type(e).__name__} {getattr(getattr(e, 'response', None), 'status_code', '')}"
              .rstrip())
        return False
    print(f"live voice  {cfg.model} with {cfg.voice}: OK")
    return True


class _LiveRefused(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


async def _open_voice_live(cfg) -> None:
    from app.ai import voice_live_session as session
    upstream = await session.connect(cfg)
    try:
        async def accepted(event_type: str) -> None:
            while True:
                event = await upstream.recv()
                if event.get("type") == "error":
                    error = event.get("error") if isinstance(event.get("error"), dict) else {}
                    raise _LiveRefused(str(error.get("code") or "unknown")[:64])
                if event.get("type") == event_type:
                    return
        await asyncio.wait_for(accepted("session.created"), session.UPSTREAM_OPEN_TIMEOUT_S)
        await upstream.send(session.session_config(cfg))
        await asyncio.wait_for(accepted("session.updated"), session.UPSTREAM_OPEN_TIMEOUT_S)
    finally:
        await upstream.close()


if __name__ == "__main__":
    sys.exit(main())
