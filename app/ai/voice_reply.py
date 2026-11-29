"""The spoken part of a voice-conversation turn: what to say, and the token the browser plays it with.

A question asked in a voice conversation goes through the same streaming chat route as a typed
one (POST /chat/sessions/{id}/messages/stream with "source": "voice"), so the screen shows the
same steps, answer, charts, table and badge, and the same reply is saved. On top of those
events the route sends one more, a `speech` event, built here by SpeechCue:

    {"type": "speech", "text": "...", "audio": true, "token": "v1.<payload>.<signature>"}
    {"type": "speech", "text": "...", "audio": false}      spoken replies off, or no token

`text` is app/ai/speech.py build_speech of the turn's final result, read from the events the
route sends after chat_service.TurnReply (the final `answer`, `clarify` or `error`), never from
the streamed draft (`answer_delta`) and never from anything the browser sent. For a long answer
it is a short spoken summary of the whole answer instead (app/ai/voice_summary.py), written by
the mini model from the question and that same answer with number slots, never numbers: code
fills each slot with the answer's own figure (app/ai/voice_slots.py) and passes the reply before
it is said; when there is none in time, or it fails a check after one corrective retry, the code
reading is said: for a long answer its first statement only, one sentence in natural words
(speech.LONG_ANSWER_SENTENCES). An answer the pipeline could not check is spoken the same way,
its figures included, without the ⚠️ banner the screen shows (without_caveat): every figure said
is still one the answer states. The browser
cannot choose what the server says: POST /ai/speak (app/ai/voice_routes.py) takes only the
token, which is signed here, names the user it was made for and expires after
SPEECH_TOKEN_TTL_S. The only other audio is the fixed PHRASES, chosen by name.

The event is sent to the browser only: TurnReply never sees it, so what is saved is exactly
what a typed question saves.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
from typing import Any, Dict, Optional

from app.ai import orchestrator, speech, tts, voice_summary
from app.core.config import settings

log = logging.getLogger(__name__)

# How long the browser has to fetch a reply's audio. It fetches at once; the margin covers a
# slow network and one retry. A token used again within its life says the same words to the
# same user, which is harmless and lets a dropped request be sent again.
SPEECH_TOKEN_TTL_S = 300
# The longest token read. A spoken reply is at most tts.MAX_TEXT_CHARS characters; 1000
# characters of three UTF-8 bytes each make a token of about 4100 characters, so this leaves
# room (a test holds it to that).
MAX_TOKEN_CHARS = 8192
_VERSION = "v1"
# A label mixed into the signing key, so a speech token can never pass for a sign-in token
# (or the other way round) even though both come from JWT_SECRET_KEY.
_KEY_LABEL = b"hcg-analytics/speech-token/v1"
_B64URL = re.compile(r"^[A-Za-z0-9_-]+$")

# The fixed sentences the browser may ask for by name (GET /ai/speak/phrases/{name}): only a
# short apology, when a question was not heard or a turn failed. Nothing is said while an answer
# is worked out (the browser plays a soft chime of its own). No digits, so the figure check never
# has anything to read in them. The texts match the browser's captions word for word
# (PHRASE_TEXT in src/utils/voice/conversation.ts).
PHRASES: Dict[str, str] = {
    "retry": "Sorry, I didn't catch that. Could you say it again?",
    "error": speech.ERROR,
}

# The `verified` badges whose figures the pipeline checked against the data. Only for the
# summary's `checked=` log field: a checked and an unchecked answer are spoken alike.
CHECKED_BADGES = frozenset({"canonical", "ok", "corrected"})

UNREADABLE = "That spoken reply couldn't be read."
NOT_YOURS = "That spoken reply belongs to another sign-in."
EXPIRED = "That spoken reply has expired."


class SpeechTokenError(Exception):
    """A token that cannot be played. `status` is the HTTP status to answer: 400 unreadable,
    403 not signed by this server or not this user's, 410 expired. Never 401, which sends the
    browser to the sign-in page."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _key() -> bytes:
    # Read at call time, like the JWT code, so a test or a rotated secret takes effect at once.
    return hmac.new(settings.JWT_SECRET_KEY.encode(), _KEY_LABEL, hashlib.sha256).digest()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    if not _B64URL.match(text):
        raise SpeechTokenError(400, UNREADABLE)
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError):
        raise SpeechTokenError(400, UNREADABLE) from None


def _signature(signed_part: str) -> bytes:
    return hmac.new(_key(), signed_part.encode("ascii"), hashlib.sha256).digest()


def sign(text: str, user_id: int, now: Optional[float] = None) -> Optional[str]:
    """The token that lets `user_id` hear `text` for SPEECH_TOKEN_TTL_S, or None when it would
    be longer than MAX_TOKEN_CHARS (the reply is then shown, not spoken)."""
    exp = int((time.time() if now is None else now) + SPEECH_TOKEN_TTL_S)
    payload = json.dumps({"u": user_id, "e": exp, "t": text}, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    signed_part = f"{_VERSION}.{_b64(payload)}"
    token = f"{signed_part}.{_b64(_signature(signed_part))}"
    return token if len(token) <= MAX_TOKEN_CHARS else None


def verify(token: str, user_id: int, now: Optional[float] = None) -> str:
    """The text a token was signed for. SpeechTokenError when it is malformed (400), not signed
    here or not `user_id`'s (403), or expired (410)."""
    if not isinstance(token, str) or not token or len(token) > MAX_TOKEN_CHARS:
        raise SpeechTokenError(400, UNREADABLE)
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != _VERSION:
        raise SpeechTokenError(400, UNREADABLE)
    payload_b64, sig_b64 = parts[1], parts[2]
    payload, sig = _unb64(payload_b64), _unb64(sig_b64)
    if not hmac.compare_digest(sig, _signature(f"{_VERSION}.{payload_b64}")):
        raise SpeechTokenError(403, NOT_YOURS)
    try:
        claims = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise SpeechTokenError(400, UNREADABLE) from None
    if not isinstance(claims, dict):
        raise SpeechTokenError(400, UNREADABLE)
    if claims.get("u") != user_id:
        raise SpeechTokenError(403, NOT_YOURS)
    exp = claims.get("e")
    if not isinstance(exp, int) or isinstance(exp, bool):
        raise SpeechTokenError(400, UNREADABLE)
    if (time.time() if now is None else now) >= exp:
        raise SpeechTokenError(410, EXPIRED)
    text = claims.get("t")
    if not isinstance(text, str) or not text.strip() or len(text) > tts.MAX_TEXT_CHARS:
        raise SpeechTokenError(400, UNREADABLE)
    return text


def without_caveat(text: str) -> str:
    """An answer without the orchestrator's banner for figures it could not verify
    (orchestrator.FLAGGED_CAVEAT), and the blank line after it, when it starts with exactly that
    banner. Any other ⚠️ paragraph is the model's own words and may qualify the answer ("Data
    for October is partial."), so it stays and is spoken."""
    body = text.lstrip()
    if body.startswith(orchestrator.FLAGGED_CAVEAT):
        return body[len(orchestrator.FLAGGED_CAVEAT):].lstrip("\n")
    return text


class SpeechCue:
    """Reads one voice turn's events, as the stream route sends them after TurnReply, and gives
    the turn's one `speech` event at the moment its words are final.

    Every answer, checked or not, is held so that the voice starts once its charts and table are
    out, together with what is on screen. The quick orchestrator sends `visuals_done` once its
    charts and table are out and before it waits up to orchestrator.FOLLOWUP_WAIT_S for the
    follow-up chips, so a held answer fires at the table or at that marker, whichever comes
    first, and is never kept waiting for the chips. An engine that sends no marker still speaks:
    the answer then fires on the next event that is not a chart or progress (followups, done,
    an error, persisted), or at finish(). A clarify fires at once; an error before any answer
    fires the fixed apology.

    With the turn's `question`, an answer also starts its spoken summary (voice_summary.start)
    the moment it arrives, so the call runs while the charts and table go out; the held answer
    then waits for it (at most voice_summary.VOICE_SUMMARY_BUDGET_S from the answer, and no
    longer than its calls take) and says it when it passed its checks, else the code reading
    (a long answer's first statement). Without a question (or with summaries off) no call is
    made and the turn says exactly the code reading.

    `add(ev)` returns the speech event to send after `ev`, or None; `finish()` returns the
    apology when the turn ended with nothing said. Neither ever raises: the route sends these
    events from the same generator that saves the reply, and a failure here must not cost the
    user the saved answer. A failure is logged with a ref and the turn says the fallback.
    """

    _PROGRESS = frozenset({"step", "sql", "answer_delta"})

    def __init__(self, user_id: int, question: str = ""):
        self.user_id = user_id
        self.question = question or ""
        self.fired = False
        self.held = False
        self.answer_seen = False
        self.answer_text = ""
        self.verified: Optional[str] = None
        self.summary: Optional[voice_summary.Pending] = None

    def add(self, ev: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self.fired:
            return None
        try:
            return self._add(ev)
        except Exception:
            return self._fallback()

    def finish(self) -> Optional[Dict[str, Any]]:
        if self.fired:
            return None
        try:
            if self.held:
                return self._say_answer()
            return self._fire(speech.ERROR)
        except Exception:
            return self._fallback()

    # ---- the rules ----
    def _add(self, ev: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        t = ev.get("type") if isinstance(ev, dict) else None
        if t == "answer":
            # The answer TurnReply keeps is the last one; an answer with no words is no answer
            # (TurnReply.finish then sends the closing error, which says the apology).
            text = ev.get("text")
            self.held = False
            self._drop_summary()
            self.answer_seen = text is not None and bool(str(text).strip())
            if not self.answer_seen:
                return None
            self.answer_text, self.verified = without_caveat(str(text)), ev.get("verified")
            self.held = True
            self._start_summary()
            return None
        if t == "clarify":
            options = tuple(str(o) for o in (ev.get("options") or []) if str(o).strip())
            said = speech.build_speech(speech.TurnResult(kind="clarify", text=str(ev.get("text") or ""),
                                                         options=options))
            return self._fire(said, speech.CLARIFY_FALLBACK)
        if self.held:
            # A chart may be followed by more; the table, the marker or any other closing event
            # means the visuals are out.
            if t == "chart" or t in self._PROGRESS:
                return None
            return self._say_answer()
        if t == "error":
            return self._fire(speech.ERROR)
        return None

    def _start_summary(self) -> None:
        """Start the spoken summary of the answer just held. A failure here costs only the
        summary: it is logged and the turn says the code reading."""
        try:
            if self.question.strip():
                self.summary = voice_summary.start(self.question, self.answer_text,
                                                   checked=self.verified in CHECKED_BADGES)
        except Exception as e:
            self.summary = None
            voice_summary.log_failure(e)

    def _drop_summary(self) -> None:
        """Cancel the summary of an earlier answer: only the last answer is said."""
        pending, self.summary = self.summary, None
        if pending is None:
            return
        try:
            voice_summary.cancel(pending)
        except Exception as e:
            voice_summary.log_failure(e)

    def _say_answer(self) -> Dict[str, Any]:
        turn = speech.TurnResult(kind="answer", text=self.answer_text)
        pending, self.summary = self.summary, None
        if pending is None:
            said = speech.build_speech(turn)
        else:
            try:
                summary = voice_summary.wait(pending, self.question, self.answer_text)
                said = speech.build_speech(turn, summary=summary)
            except Exception as e:
                voice_summary.log_failure(e)
                said = speech.build_speech(turn)
        return self._fire(said, speech.CANT_READ)

    def _fire(self, said: str, too_long: str = speech.ERROR) -> Dict[str, Any]:
        """The speech event for `said` (`too_long` in its place when it is over the TTS cap). The
        words go without audio when no token can be made for them."""
        if len(said) > tts.MAX_TEXT_CHARS:
            said = too_long
        self.fired = True
        self.held = False
        if not tts.configured():
            return {"type": "speech", "text": said, "audio": False}
        token = sign(said, self.user_id)
        if token is None:
            return {"type": "speech", "text": said, "audio": False}
        return {"type": "speech", "text": said, "audio": True, "token": token}

    def _fallback(self) -> Dict[str, Any]:
        """What the turn says when the cue itself failed. Logged with a traceback and a ref,
        never with the answer's text. Must not raise either, so the event is built without a
        token when even that fails."""
        ref = secrets.token_hex(4)
        log.exception("voice.cue_failed ref=%s", ref)
        said = speech.CANT_READ if self.answer_seen else speech.ERROR
        try:
            return self._fire(said)
        except Exception:
            log.exception("voice.cue_fallback_failed ref=%s", ref)
            self.fired = True
            return {"type": "speech", "text": said, "audio": False}
