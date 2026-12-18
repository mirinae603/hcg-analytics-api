"""The spoken part of a voice turn: what to say, checked, and the token the browser plays it with.

A question asked out loud goes through the same chat turn as a typed one, so the screen shows
the same steps, answer, charts, table and badge, and the same reply is saved. Two ways in:

  - a live conversation (app/ai/voice_live_bridge.py): the turn runs on chat_service.TurnRunner
    and Voice Live says SpokenTurn's words;
  - the HTTPS conversation, the fallback (POST /chat/sessions/{id}/messages/stream with
    "source": "voice"): the route adds one `speech` event, built by SpeechCue, and the browser
    has the words read out by POST /ai/speak (app/ai/voice_routes.py):

    {"type": "speech", "text": "...", "audio": true, "token": "v1.<payload>.<signature>"}
    {"type": "speech", "text": "...", "audio": false}      spoken replies off, or no token

SpokenTurn reads the turn's events (as chat_service.TurnReply sends them on) and gives its words
once they are final: the final `answer`, `clarify` or `error`, never the streamed draft
(`answer_delta`) and never anything the browser sent. An answer's words are the spoken summary
the analysis model wrote with it (`voice_summary`, or the one written again that `visuals_done`
carries; kept off the browser by for_browser), said only when every figure in it is a figure of
the final answer and it passes the checks of app/ai/voice_summary.from_analysis; else the code reading of the answer (app/ai/speech.py: a
short answer whole, a long one's first statement). The answer's own figures are the ones the
audit checked against the query results (its deterministic scale check and the auditor model,
or the dashboard's own calculation). An answer the audit could not confirm is said after
voice_live_speech.FLAGGED_LEAD, in place of the ⚠️ banner the screen shows.

The browser cannot choose what the server says: POST /ai/speak takes only the token, which is
signed here (app/ai/signed_token.py), names the user it was made for and expires after
SPEECH_TOKEN_TTL_S. The only other audio is the fixed PHRASES, chosen by name. Nothing here is
saved: TurnReply never sees these events.
"""
from __future__ import annotations

import logging
import secrets
from typing import Any, Dict, NamedTuple, Optional

from app.ai import orchestrator, signed_token, speech, tts, voice_summary
from app.ai.voice_live_speech import FLAGGED_LEAD

log = logging.getLogger(__name__)

# How long the browser has to fetch a reply's audio. It fetches at once; the margin covers a
# slow network and one retry. A token used again within its life says the same words to the
# same user, which is harmless and lets a dropped request be sent again.
SPEECH_TOKEN_TTL_S = 300
# The longest token read. A spoken reply is at most tts.MAX_TEXT_CHARS characters; 1000
# characters of three UTF-8 bytes each make a token of about 4100 characters, so this leaves
# room (a test holds it to that).
MAX_TOKEN_CHARS = 8192
# A label mixed into the signing key, so a speech token can never pass for a sign-in token or
# a live-voice ticket (or the other way round) even though all come from JWT_SECRET_KEY.
_KEY_LABEL = b"hcg-analytics/speech-token/v1"

# The fixed sentences the browser may ask for by name (GET /ai/speak/phrases/{name}): only a
# short apology, when a question was not heard or a turn failed. No digits, so the figure check
# never has anything to read in them. The texts match the browser's captions word for word
# (PHRASE_TEXT in src/utils/voice/conversation.ts).
PHRASES: Dict[str, str] = {
    "retry": "Sorry, I didn't catch that. Could you say it again?",
    "error": speech.ERROR,
}

UNREADABLE = "That spoken reply couldn't be read."
NOT_YOURS = "That spoken reply belongs to another sign-in."
EXPIRED = "That spoken reply has expired."

# What a turn's spoken words are (Spoken.status): an answer, a question back to the user, or a
# failure. Voice Live's model is told these by name (voice_live_session.INSTRUCTIONS).
ANSWERED = "answered"
NEEDS_DETAIL = "needs_detail"
FAILED = "failed"
# Where the words come from (Spoken.source, logged): the checked summary, the answer's own
# reading, a fixed line, or a clarifying question.
SUMMARY = "summary"
FIRST_STATEMENT = "first_statement"
FIXED = "fixed"
CLARIFY = "clarify"


class SpeechTokenError(Exception):
    """A token that cannot be played. `status` is the HTTP status to answer: 400 unreadable,
    403 not signed by this server or not this user's, 410 expired. Never 401, which sends the
    browser to the sign-in page."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def sign(text: str, user_id: int, now: Optional[float] = None) -> Optional[str]:
    """The token that lets `user_id` hear `text` for SPEECH_TOKEN_TTL_S, or None when it would
    be longer than MAX_TOKEN_CHARS (the reply is then shown, not spoken)."""
    token = signed_token.sign({"u": user_id, "t": text}, _KEY_LABEL, SPEECH_TOKEN_TTL_S, now)
    return token if len(token) <= MAX_TOKEN_CHARS else None


def verify(token: str, user_id: int, now: Optional[float] = None) -> str:
    """The text a token was signed for. SpeechTokenError when it is malformed (400), not signed
    here or not `user_id`'s (403), or expired (410)."""
    try:
        claims = signed_token.verify(token, _KEY_LABEL, MAX_TOKEN_CHARS, now)
    except signed_token.TokenUnreadable:
        raise SpeechTokenError(400, UNREADABLE) from None
    except signed_token.TokenForged:
        raise SpeechTokenError(403, NOT_YOURS) from None
    except signed_token.TokenExpired:
        raise SpeechTokenError(410, EXPIRED) from None
    if claims.get("u") != user_id:
        raise SpeechTokenError(403, NOT_YOURS)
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


def for_browser(ev: Dict[str, Any]) -> Dict[str, Any]:
    """A voice turn's event as the browser gets it: without the spoken summary the analysis model
    wrote (`voice_summary`, unchecked), which only SpokenTurn reads. Every other event is sent
    on as it is, the very same object."""
    if isinstance(ev, dict) and "voice_summary" in ev:
        return {k: v for k, v in ev.items() if k != "voice_summary"}
    return ev


class Spoken(NamedTuple):
    """A turn's spoken words: what to say, what they are (ANSWERED, NEEDS_DETAIL or FAILED) and
    where they come from (SUMMARY, FIRST_STATEMENT, FIXED or CLARIFY)."""
    words: str
    status: str
    source: str


class SpokenTurn:
    """Reads one voice turn's events, as chat_service.TurnReply sends them on, and gives the
    turn's spoken words at the moment they are final. Pure code: no model call.

    An answer is held so that the voice starts once its charts and table are out, together with
    what is on screen. The quick orchestrator sends `visuals_done` once its charts and table are
    out and before it waits up to orchestrator.FOLLOWUP_WAIT_S for the follow-up chips, so a held
    answer is said at the table or at that marker, whichever comes first, never kept waiting for
    the chips. An answer that carries a spoken summary (`voice_summary`: the quick orchestrator's
    voice turn) is said at the marker, not the table or a chart's error before it, because the
    marker carries the summary written again (orchestrator._VoiceSummaryRetry) when that one
    replaces it. An engine that sends no marker still speaks: the answer is then said at the next
    event that is not a chart or progress (followups, done, an error, persisted), or at finish().
    A clarify is said at once; an error before any answer is the fixed apology. Words longer
    than tts.MAX_TEXT_CHARS are swapped for a short apology (speech.CANT_READ for an answer,
    speech.CLARIFY_FALLBACK for a clarify).

    `add(ev)` returns the Spoken to say after `ev`, or None; `finish()` returns the apology when
    the turn ended with nothing said. Neither ever raises: the caller reads these events from the
    same stream that saves the reply, and a failure here must not cost the user the saved answer.
    A failure is logged with a ref and the turn says the fallback. `answered` is True once an
    answer with words has been seen."""

    _PROGRESS = frozenset({"step", "sql", "answer_delta"})
    # What the quick orchestrator sends after its answer and before its marker, besides charts.
    _BEFORE_MARKER = frozenset({"table", "error"})

    def __init__(self) -> None:
        self.answered = False
        self.result: Optional[Spoken] = None
        self._held: Optional[Spoken] = None
        # The held answer's text and whether the audit flagged it, so a summary on the marker
        # can replace the one it carried.
        self._answer_text = ""
        self._flagged = False
        # The held answer carried a spoken summary, so it is said at the marker.
        self._to_marker = False

    def add(self, ev: Dict[str, Any]) -> Optional[Spoken]:
        if self.result is not None:
            return None
        try:
            return self._add(ev)
        except Exception:
            return self._fallback()

    def finish(self) -> Optional[Spoken]:
        if self.result is not None:
            return None
        try:
            return self._say(self._held or Spoken(speech.ERROR, FAILED, FIXED))
        except Exception:
            return self._fallback()

    # ---- the rules ----
    def _add(self, ev: Dict[str, Any]) -> Optional[Spoken]:
        t = ev.get("type") if isinstance(ev, dict) else None
        if t == "answer":
            # The answer TurnReply keeps is the last one; an answer with no words is no answer
            # (TurnReply.finish then sends the closing error, which says the apology).
            text = ev.get("text")
            self._held = None
            self.answered = text is not None and bool(str(text).strip())
            self._to_marker = "voice_summary" in ev
            if self.answered:
                self._answer_text, self._flagged = str(text), ev.get("verified") == "flagged"
                self._hold(ev.get("voice_summary"))
            return None
        if t == "clarify":
            options = tuple(str(o) for o in (ev.get("options") or []) if str(o).strip())
            said = speech.build_speech(speech.TurnResult(kind="clarify", text=str(ev.get("text") or ""),
                                                         options=options))
            return self._say(Spoken(said, NEEDS_DETAIL, CLARIFY), speech.CLARIFY_FALLBACK)
        if self._held is not None:
            # A chart may be followed by more; the table, the marker or any other closing event
            # means the visuals are out (for an answer with a spoken summary, the marker, which
            # may carry the corrected one).
            if t == "chart" or t in self._PROGRESS or (self._to_marker and t in self._BEFORE_MARKER):
                return None
            if t == "visuals_done" and "voice_summary" in ev:
                self._hold(ev["voice_summary"])
            return self._say(self._held)
        if t == "error":
            return self._say(Spoken(speech.ERROR, FAILED, FIXED))
        return None

    def _hold(self, written: Any) -> None:
        """Hold the words for the answer read last, with the summary `written`. A failure is
        still held, so the apology comes when the answer would have."""
        try:
            self._held = self._answer(without_caveat(self._answer_text), written, self._flagged)
        except Exception:
            self._held = self._failure()

    def _answer(self, answer: str, written: Any, flagged: bool) -> Spoken:
        """The words for an answer: its checked summary, else its reading (speech.build_speech
        checks either against the answer again), after FLAGGED_LEAD when the audit flagged it."""
        checked = voice_summary.from_analysis(written, answer)
        said = speech.build_speech(speech.TurnResult(kind="answer", text=answer), summary=checked)
        if said == speech.CANT_READ:
            return Spoken(said, ANSWERED, FIXED)
        source = SUMMARY if checked is not None and speech.speakable(checked, answer) else FIRST_STATEMENT
        return Spoken(f"{FLAGGED_LEAD} {said}" if flagged else said, ANSWERED, source)

    def _say(self, spoken: Spoken, too_long: str = speech.CANT_READ) -> Spoken:
        if len(spoken.words) > tts.MAX_TEXT_CHARS:
            spoken = Spoken(too_long, spoken.status, FIXED)
        self.result, self._held = spoken, None
        return spoken

    def _failure(self) -> Spoken:
        """What the turn says when reading it failed. Logged with a traceback and a ref, never
        with the answer's text."""
        log.exception("voice.cue_failed ref=%s", secrets.token_hex(4))
        return Spoken(speech.CANT_READ, ANSWERED, FIXED) if self.answered else Spoken(speech.ERROR, FAILED, FIXED)

    def _fallback(self) -> Spoken:
        spoken = self._failure()
        self.result, self._held = spoken, None
        return spoken


class SpeechCue:
    """The HTTPS conversation's `speech` event: SpokenTurn's words with the token that lets
    `user_id` hear them (POST /ai/speak). The words go without audio when spoken replies are not
    set up or no token can be made for them. Never raises (see SpokenTurn)."""

    def __init__(self, user_id: int):
        self.user_id = user_id
        self.turn = SpokenTurn()

    def add(self, ev: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        spoken = self.turn.add(ev)
        return self._fire(spoken.words) if spoken else None

    def finish(self) -> Optional[Dict[str, Any]]:
        spoken = self.turn.finish()
        return self._fire(spoken.words) if spoken else None

    def _fire(self, said: str) -> Dict[str, Any]:
        try:
            token = sign(said, self.user_id) if tts.configured() else None
        except Exception:
            log.exception("voice.cue_sign_failed ref=%s", secrets.token_hex(4))
            token = None
        if token is None:
            return {"type": "speech", "text": said, "audio": False}
        return {"type": "speech", "text": said, "audio": True, "token": token}
