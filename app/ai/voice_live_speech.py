"""What a live conversation may say, and the check on every word Voice Live speaks.

Three kinds of speech reach the user in a live conversation (app/ai/voice_live_bridge.py):

  - results: an answer's checked spoken summary (app/ai/voice_reply.SpokenTurn), a clarifying
    question, and the fixed lines below. The bridge has Voice Live say them as pre-generated
    messages, so the wording is exact by construction; compare() checks Voice Live's own
    transcript of what it said against what it was given.
  - fixed lines (below): no digits and no number words (a test reads each with
    speech.spoken_numbers), so they can never carry a figure.
  - lines the model writes itself: small talk and clarifications. Nothing is said while a
    question is worked on: the model calls ask_hcg_analytics with no words of its own
    (voice_live_session.INSTRUCTIONS), and the next words the user hears are the answer's
    summary; there are no fixed waiting or progress lines either. The instructions forbid
    figures in the model's lines, and SpeechGate makes sure: the audio of a reply is held until
    its transcript, clause by clause, has been checked, and a reply with a clause that says a
    figure the user did not say is never played, none of it (Voice Live's whole transcript of a
    reply arrives 0.3-0.9 s before its first audio, and there is no word timing to cut the audio
    by, so a line goes whole or not at all). A reply that calls ask_hcg_analytics plays no word
    at all (SpeechGate.before_call), and a line that says it is looking the question up or asks
    the user to wait (promises_lookup) in a reply that calls nothing is never played either, when
    the bridge makes the lookup the model promised and did not make (SpeechGate.open's
    lookup_follows; a promise nothing follows plays, rather than leave the user with silence).
    Whether a reply calls ask_hcg_analytics is known when its call is announced, which every
    recording shows before the line's first audio; every line of the model's holds its audio until
    a call can no longer follow (CALL_WAIT_S, or the reply's end), and a reply that calls holds all
    of its audio, so it is muted whole, never cut.

Ledger keeps what the user said in this conversation, turn by turn (each turn is Voice Live's
user item, its transcript coming a little after the turn ends): the figures of every transcript
(allowed in the model's own lines), and which turns' words a question the model passes on may
draw its figures from (question_figures_ok): its own turn's, and those of the turns before it
since the last one a tool call was tied to (a question said in pieces).
"""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

from app.ai import speech

# The fixed lines.
BUSY_LINE = "I'm still finishing the last answer. Ask me again in a moment."
STOPPED_LINE = "Okay, I've stopped that."
MISSING_QUESTION = "Sorry, what would you like me to look up?"
CORRECTION_LEAD = "To correct that:"
NOTHING_TO_REPEAT = "I haven't given an answer yet in this conversation."
SESSION_GONE = "That chat was deleted, so I can't add the answer to it."
# Said before an answer whose figures the audit could not confirm (orchestrator verified
# "flagged"), in place of the ⚠️ banner the screen shows.
FLAGGED_LEAD = "I couldn't fully double-check these figures, so treat them with care."
FIXED_LINES = (BUSY_LINE, STOPPED_LINE, MISSING_QUESTION, CORRECTION_LEAD, NOTHING_TO_REPEAT, SESSION_GONE,
               FLAGGED_LEAD)

# The numbers any line may say: "one" ("one of the hospitals", "the first") says no figure.
HARMLESS_NUMBERS = frozenset({Decimal(1)})
# Words a line the model writes says that read as a number but are none: a moment to wait ("give
# me a second", "one sec", "two seconds", "a minute or two") and "24/7". Read out of the model's
# own lines only; a line of the bridge's is checked against its own text.
_NOT_FIGURES = re.compile(
    r"(?<![A-Za-z])(?:(?:a|one|two|half\s+a)\s+sec(?:ond)?s?"
    r"|(?:a\s+)?(?:sec|second|moment|minute)\s+or\s+two"
    r"|24\s*[/x×]\s*7|twenty[\s-]+four\s+(?:by\s+)?seven)(?![A-Za-z0-9])", re.I)
# Figures said in words that speech.source_numbers does not read (it reads the summaries and the
# fixed lines, which never say them): a scale after "a", "an", "top" or "bottom" ("crossed a
# lakh", "a dozen products", "the top hundred") and a fraction ("half of the hospitals", "a
# quarter of them"; "last quarter", a period, has no "a"). Read in what the user says and in the
# model's own lines (said_figures).
_WORD_FIGURES = re.compile(
    r"(?<![A-Za-z])(?:(?:an?|top|bottom)\s+(?P<scale>hundred|thousand|lakh|crore|million|billion|dozen)|(?P<half>half)"
    r"|a\s+(?P<quarter>quarter))(?![A-Za-z])", re.I)
_SCALES = {"hundred": Decimal(100), "thousand": Decimal(1000), "lakh": Decimal(100000),
           "crore": Decimal(10000000), "million": Decimal(1000000), "billion": Decimal(1000000000),
           "dozen": Decimal(12)}
HALF = Decimal("0.5")
QUARTER = Decimal("0.25")
# How long after a user turn ends its transcript may still come: a clause with a figure not (yet)
# allowed waits for it (the figure may be the user's own), and so does a question that holds a
# figure its turn's words so far do not (voice_live_bridge). Voice Live sends the transcript after
# the turn is committed, sometimes after the reply to it has started and after its tool call:
# 0.07-0.54 s in the 30 recorded turns (2026-11-30 and 2026-12-01; the call came first, by 28 ms,
# in one), so about four times the longest.
USER_TRANSCRIPT_WAIT_S = 2.0
# The most user turns Ledger keeps: a question is read against its own turn and the few before
# it, and a conversation of MAX length has far fewer turns than a long chat.
MAX_USER_TURNS_KEPT = 64
# How long after the last piece of a reply's transcript its call to ask_hcg_analytics may still be
# announced. With flash-1 (round 7, 01-12: 18 replies with a line and a call) the call's item came
# 0.05-0.09 s after its line's last transcript piece and 0.17-0.26 s before its first audio; this
# is twice the longest and a little more. In every recording the call came before its line's first
# audio (the other models of 2026-11-30: 0.03-0.33 s after the last piece, 0.36-0.84 s before the
# audio), and a call announced after this wait but before the line's first audio still mutes it
# whole: none of it has played. Every line of the model's holds its audio this long, or until its
# reply ends, should its first audio come sooner: muted whole if the call comes, or if it promised
# a lookup and none came; played if not. What it costs small talk, replayed through this gate: 29
# recorded flash-1 replies with no call played at their first audio 23 times and 0.01-0.08 s after
# it 6 times (0.13-0.38 s after it with 0.5 s; hcg-work/v7-voice-live/round7/gate_replay7.py).
CALL_WAIT_S = 0.2
# The longest a reply's audio is held, from its first held chunk. Its transcript arrives before
# its audio and is whole by its first audio (finish()), so this never triggers in the recordings;
# past it the reply is cancelled.
GATE_MAX_HOLD_S = 3.0
# A line of the model's that says it is looking the question up now, as the lines of the round-4
# live runs (2026-12-01) that ended their reply with no call did ("Sure, checking HCG KR
# Bangalore's compliance now."), and "Let me pull that up.", "One moment while I look into it.": a
# lookup going on (its verb ending in -ing) at the start of a clause or after "I'm", "just" or
# "now", or one to come after "let me", "I'll", "I will", "I'm going to" or "while I". A lookup is
# checking or fetching anything (not "checking in" or "back"), looking something up or into it,
# looking at it or just looking ("One moment, let me look."), having or taking a look, pulling
# something up, getting or finding a thing to look up ("that for you", "those numbers"; finding
# out), or seeing what there is. A line that only asks the user to wait ("One moment.", "Give me a
# second.", "Bear with me.", "I'm on it.", "Working on it.", "I'll have that for you shortly.")
# promises the same: nothing else would follow it. Not an offer ("I can check sales for any
# hospital"; "Just ask and I'll look it up.", "whenever you are ready": _CONDITION), a verb inside
# a clause ("help with checking compliance"), nor the everyday sense of the same verbs: "I'll see
# you later", "let me get this straight", "let me see what I can do", "I'm getting you loud and
# clear", "I'll get back to you", "looking forward", "finding the right centre".
_ITS = r"(?:it|that|this|those|these|them)"
_DATA = r"(?:figures?|numbers?|data|details|results?|answers?|info(?:rmation)?|reports?|breakdown)"
_A_THING = (r"(?:\s+you)?(?:\s+" + _ITS + r"\s+(?:for\s+you|now|ready)|(?:\s+[\w'’-]+){0,3}?\s+" + _DATA
            + r")(?![A-Za-z])")
# Each lookup verb as said going on and to come, and what must follow it.
_LOOKUPS = (("checking", "check", r"(?!\s+(?:in|back)(?![A-Za-z]))"),
            ("fetching", "fetch", ""),
            ("looking", "look", r"(?:(?:\s+" + _ITS + r")?\s+(?:up|into)|\s+at\s+" + _ITS + r"|\s*(?=[.,;:!—–]|\Z))"
                                r"(?![A-Za-z])"),
            ("having", "have", r"\s+a(?:\s+quick)?\s+look(?![A-Za-z])"),
            ("taking", "take", r"\s+a(?:\s+quick)?\s+look(?![A-Za-z])"),
            ("pulling", "pull", r"(?:\s+[\w'’-]+){0,3}?\s+up(?![A-Za-z])"),
            ("getting", "get", _A_THING),
            ("finding", "find", r"(?:\s+out(?![A-Za-z])|" + _A_THING + ")"),
            (None, "see", r"\s+what(?![A-Za-z])(?!\s+i\s+can\s+do(?![A-Za-z]))"))
_LOOKUP_NOW = "(?:" + "|".join(now + r"(?![A-Za-z])" + then for now, _verb, then in _LOOKUPS if now) + ")"
_LOOKUP_TO_COME = "(?:" + "|".join(verb + r"(?![A-Za-z])" + then for _now, verb, then in _LOOKUPS) + ")"
_WAIT_A_MOMENT = r"(?:moment|minute|sec(?:ond)?s?)(?![A-Za-z])"
_PROMISE = re.compile(
    r"(?:^|[.,;:!—–]\s*|(?<![A-Za-z])(?:i['’]?m|i\s+am|just|now)\s+)" + _LOOKUP_NOW
    + r"|(?<![A-Za-z])(?:let\s+me|i['’]ll|i\s+will|i['’]?m\s+going\s+to|i\s+am\s+going\s+to|while\s+i)\s+"
    r"(?:just\s+|quickly\s+)?" + _LOOKUP_TO_COME
    # a wait asked for: "One moment.", "Just a sec.", "Give me two seconds.", "Bear with me."
    + r"|(?:^|[.,;:!—–]\s*)(?:just\s+|wait\s+)?(?:a|one|two)\s+" + _WAIT_A_MOMENT
    + r"|(?<![A-Za-z])give\s+me\s+(?:just\s+)?(?:a|one|two)\s+" + _WAIT_A_MOMENT
    + r"|(?<![A-Za-z])bear\s+with\s+me(?![A-Za-z])"
    # "On it.", "I'm working on it.", "I'll have that for you shortly."
    + r"|(?:^|[.,;:!—–]\s*|(?<![A-Za-z])(?:i['’]?m|i\s+am)\s+)(?:on\s+it|working\s+on\s+" + _ITS + r")(?![A-Za-z])"
    + r"|(?<![A-Za-z])(?:i['’]ll|i\s+will)\s+have\s+" + _ITS + r"\s+(?:for\s+you|ready)(?![A-Za-z])", re.I)
# A lookup tied to the user's own word or time is an offer, not a promise: "Just ask and I'll look
# it up.", "I'll check whatever you need.", "I'll check it whenever you are ready.", "If you tell me
# the month, I'll check.", "Say it again and I'll check it." (read sentence by sentence: "Let me
# check that. If you need more, just ask." still promises).
_CONDITION = re.compile(
    r"(?<![A-Za-z])(?:if\s+you|when\s+you|whenever|once\s+you|as\s+soon\s+as\s+you|whatever\s+you|any\s*time"
    r"|just\s+ask|ask\s+(?:me|away)|let\s+me\s+know|(?:say|repeat)\s+(?:it|that)(?:\s+again)?\s+and)(?![A-Za-z])",
    re.I)
_SENTENCE_END = re.compile(r"(?<=[.!;])\s+")
# Where a clause ends: a mark of punctuation followed by a space (not "4.56" nor "1,234"), or a
# full stop, question or exclamation mark that ends the transcript so far (a reply's last mark has
# nothing after it), except a full stop after a digit, which may go on as "4.56".
_CLAUSE_END = re.compile(r"[.,;:!?](?=\s)|[!?]\Z|(?<!\d)\.\Z")
_SPACES = re.compile(r"\s+")

# What the gate makes of a reply so far.
CLEARED = "cleared"     # every clause so far is checked: its audio may play
HELD = "held"           # a clause is open, or waits for the user's transcript
FINDING = "finding"     # a clause holds a figure nobody may say: the reply must not play
# Why a reply was found out (logged).
REASON_FIGURE = "figure"
REASON_HOLD = "hold"
REASON_CALL = "call"            # words in a reply that calls ask_hcg_analytics
REASON_PROMISE = "promise"      # a lookup promised in a reply that called nothing


def figures(text: str) -> frozenset[Decimal]:
    """Every number `text` says, in digits or in words, at its full scale (speech.source_numbers)."""
    return frozenset(speech.source_numbers(text or ""))


def said_figures(text: str) -> frozenset[Decimal]:
    """figures(), and the figures said in words it does not read (_WORD_FIGURES: "a lakh" is
    100000, "half" 0.5)."""
    found = set(figures(text))
    for m in _WORD_FIGURES.finditer(text or ""):
        found.add(_SCALES[m.group("scale").lower()] if m.group("scale") else HALF if m.group("half") else QUARTER)
    return frozenset(found)


def model_figures(text: str) -> frozenset[Decimal]:
    """The figures of a line the model writes: said_figures(), less the words that only sound
    like a number (_NOT_FIGURES: "just a second", "half a second", "24/7")."""
    return said_figures(_NOT_FIGURES.sub(" ", text or ""))


def _normalised(text: str) -> str:
    return _SPACES.sub(" ", text or "").strip()


class _UserTurn:
    """One user turn: Voice Live's item id for it (or a key of the ledger's own when an event
    gave none), when it ended (None when only its transcript was seen) and its transcript (None
    until it comes; "" when it came empty or failed)."""
    __slots__ = ("item", "ended_at", "text")

    def __init__(self, item: str, ended_at: Optional[float]):
        self.item, self.ended_at, self.text = item, ended_at, None


class Ledger:
    """What the user said in one conversation, turn by turn, as far as figures go."""

    def __init__(self) -> None:
        self.user_figures: set[Decimal] = set()
        self._turns: List[_UserTurn] = []
        self._asked: set[str] = set()       # the turns a tool call was tied to
        self._unnamed = 0

    def turn_ended(self, now: float, item: Optional[str] = None) -> str:
        """The user stopped speaking (Voice Live committed their turn as `item`): its transcript
        is on its way. Returns the turn's key: `item`, or one of the ledger's own."""
        turn = self._turn(item)
        if turn is None:
            turn = self._add(item, now)
        elif turn.ended_at is None:
            turn.ended_at = now
        return turn.item

    def add_user(self, text: str, item: Optional[str] = None) -> str:
        """A transcript of the user's (an empty one too: nothing more is coming), of `item`; without
        an item, of the oldest turn still waiting for one (they come in order). Returns the
        turn's key."""
        turn = self._turn(item) if item else next((t for t in self._turns if t.text is None), None)
        if turn is None:
            turn = self._add(item, None)
        turn.text = (text or "").strip()
        if turn.text:
            self.user_figures |= said_figures(turn.text)
        return turn.item

    def tool_called(self, item: Optional[str]) -> None:
        """A tool call tied to `item` came in: the turns up to it are the basis of every call of
        the same turn, and the next turn's question starts afresh."""
        turn = self._turn(item)
        if turn is not None:
            self._asked.add(turn.item)

    def latest(self) -> Optional[str]:
        """The key of the user's last turn, or None before they said anything."""
        return self._turns[-1].item if self._turns else None

    def is_turn(self, item: Optional[str]) -> bool:
        return self._turn(item) is not None

    def allowed(self) -> frozenset[Decimal]:
        return HARMLESS_NUMBERS | frozenset(self.user_figures)

    def waiting(self, now: float) -> bool:
        """True while a transcript of the user's may still come (USER_TRANSCRIPT_WAIT_S)."""
        return any(self._pending(turn, now) for turn in self._turns)

    def pending(self, item: Optional[str], now: float) -> bool:
        """True while the transcript of `item` (None: the last turn) may still come."""
        turn = self._turn(item) if item else (self._turns[-1] if self._turns else None)
        return turn is not None and self._pending(turn, now)

    def said(self, item: Optional[str]) -> str:
        """The transcript of `item` (None: the last turn), "" when there is none (yet)."""
        turn = self._turn(item) if item else (self._turns[-1] if self._turns else None)
        return turn.text or "" if turn is not None else ""

    def question_figures_ok(self, question: str, item: Optional[str] = None) -> bool:
        """True when every figure of a question the model passes on, tied to `item` (None: the
        last turn), was said by the user in that turn or in the turns before it since the last
        one a tool call was tied to."""
        said = HARMLESS_NUMBERS | figures(" ".join(self._pieces(item)))
        return figures(question) <= said

    def _pieces(self, item: Optional[str]) -> List[str]:
        turn = self._turn(item) if item else (self._turns[-1] if self._turns else None)
        if turn is None:
            return []
        at = self._turns.index(turn)
        start = at
        while start > 0 and self._turns[start - 1].item not in self._asked:
            start -= 1
        return [t.text for t in self._turns[start:at + 1] if t.text]

    @staticmethod
    def _pending(turn: _UserTurn, now: float) -> bool:
        return turn.text is None and turn.ended_at is not None and now - turn.ended_at < USER_TRANSCRIPT_WAIT_S

    def _turn(self, item: Optional[str]) -> Optional[_UserTurn]:
        if not item:
            return None
        return next((t for t in reversed(self._turns) if t.item == item), None)

    def _add(self, item: Optional[str], ended_at: Optional[float]) -> _UserTurn:
        if not item:
            self._unnamed += 1
            item = f"{_UNNAMED}{self._unnamed}"
        turn = _UserTurn(item, ended_at)
        self._turns.append(turn)
        if len(self._turns) > MAX_USER_TURNS_KEPT:
            self._asked.discard(self._turns.pop(0).item)
        return turn


# The ledger's own key for a turn no event named ("#1", "#2" ...): no Voice Live item id has "#".
_UNNAMED = "#"


def promises_lookup(text: str) -> bool:
    """True when a line of the model's says it is looking the question up, or asks the user to wait
    for it (_PROMISE), in a sentence that ties it to nothing of the user's (_CONDITION), unless it
    asks the user anything anywhere ("Which month do you mean? Let me know and I'll check."): a
    clarifying question waits for their answer."""
    text = (text or "").strip()
    return bool(text) and "?" not in text and any(
        _PROMISE.search(sentence) and not _CONDITION.search(sentence) for sentence in _SENTENCE_END.split(text))


class _Line:
    __slots__ = ("text", "judged", "extra", "said", "done", "found", "unallowed", "verdict", "audio_since",
                 "calls", "text_at", "ended", "lookup_follows", "played")

    def __init__(self, said: Optional[str], now: float, lookup_follows: bool):
        self.text = ""
        self.judged = 0
        self.extra = figures(said) if said else frozenset()
        self.said = _normalised(said) if said else None
        self.done = False
        self.found: Optional[str] = None
        self.unallowed = 0
        self.verdict = CLEARED
        self.audio_since: Optional[float] = None
        self.calls = False          # it calls ask_hcg_analytics: no word of it plays
        self.text_at = now          # when its last transcript piece came
        self.ended = False          # its reply ended: no call can follow
        self.lookup_follows = lookup_follows    # a lookup it promises and does not make is made for it
        self.played = False         # cleared with its audio come: the user hears it


class SpeechGate:
    """The figure check on every reply Voice Live speaks, the bridge's own included.

    open(reply, said, lookup_follows) starts a reply; `said` is the text the bridge gave it, None
    for a reply the model writes, and `lookup_follows` says whether the bridge makes the lookup a
    reply of the model's promises should it call nothing. feed() takes each transcript piece and
    finish() the end of the transcript (its first audio, or the whole transcript); each returns
    CLEARED, HELD or FINDING. A reply of the bridge's is cleared while its transcript so far is the
    start of `said`. Otherwise a clause (up to a punctuation mark and a space, a mark that ends the
    transcript so far, or the end) is judged once it is complete: its figures must be
    HARMLESS_NUMBERS, figures the user said in this conversation (Ledger) or, for the bridge's own
    reply, figures of `said`; a line the model writes is read with model_figures(). An answer's
    figures are never allowed in a line the model writes: a figure restated away from its checked
    summary could be put with the wrong item (the model calls repeat_last_answer instead).
    before_call() mutes a reply of the model's that calls ask_hcg_analytics: any word of it, before
    the call or after (REASON_CALL), its audio held from the call on until its words come, should
    they come after it. Every reply of the model's not yet heard is held for a call that may still
    be announced: CALL_WAIT_S from its last transcript piece (call_wait_left()), or until ended()
    says its reply is over; then one that says it is looking the question up (promises_lookup) is
    muted (REASON_PROMISE) when a lookup follows it. holding() says a reply's audio is being held;
    recheck() and tick() re-judge a held reply (what waits for a user transcript or for a call), and
    tick() also finds a reply whose audio was held past GATE_MAX_HOLD_S. Audio may play only while
    cleared() is True."""

    def __init__(self, ledger: Ledger, clock: Callable[[], float]):
        self._ledger = ledger
        self._clock = clock
        self._lines: Dict[str, _Line] = {}

    def open(self, reply: str, said: Optional[str] = None, lookup_follows: bool = True) -> None:
        self._lines[reply] = _Line(said, self._clock(), lookup_follows)

    def feed(self, reply: str, delta: str) -> str:
        line = self._lines.get(reply)
        if line is None:
            return CLEARED
        if delta:
            line.text += delta
            line.text_at = self._clock()
        return self._judge(line)

    def finish(self, reply: str, transcript: Optional[str] = None) -> str:
        """The transcript is whole: the reply's first audio came (Voice Live sends a reply's whole
        transcript before its audio), or its transcript.done with `transcript`."""
        line = self._lines.get(reply)
        if line is None:
            return CLEARED
        if transcript is not None and transcript.startswith(line.text[:line.judged]):
            line.text = transcript
        line.done = True
        return self._judge(line)

    def before_call(self, reply: str) -> str:
        """The reply calls ask_hcg_analytics: none of its words may play, those said before the call
        or after it (the answer is spoken for the model), and none of its audio until they come.
        Returns the verdict."""
        line = self._lines.get(reply)
        if line is None or line.said is not None:
            return CLEARED
        line.calls = True
        return self._judge(line)

    def call_wait_left(self, reply: str) -> Optional[float]:
        """How long a reply held only for a call that may still be announced (CALL_WAIT_S) waits for it
        yet, or None when it waits for no call."""
        line = self._lines.get(reply)
        if (line is None or line.verdict != HELD or line.text[line.judged:].strip()
                or not self._waits_for_call(line)):
            return None
        return max(0.0, line.text_at + CALL_WAIT_S - self._clock())

    def ended(self, reply: str) -> str:
        """The reply is over: a call it has not announced will not come. Returns the verdict."""
        line = self._lines.get(reply)
        if line is None:
            return CLEARED
        line.ended = True
        return self._judge(line)

    def recheck(self, reply: str) -> str:
        """Judge a held reply again (more of its audio came): its wait may be over."""
        line = self._lines.get(reply)
        if line is None:
            return CLEARED
        return self._judge(line) if line.verdict == HELD else line.verdict

    def holding(self, reply: str) -> None:
        """The reply's audio is being held: the hold cap runs from its first held chunk."""
        line = self._lines.get(reply)
        if line is not None and line.audio_since is None:
            line.audio_since = self._clock()

    def cleared(self, reply: str) -> bool:
        line = self._lines.get(reply)
        return line is None or line.verdict == CLEARED

    def reason(self, reply: str) -> Optional[str]:
        """Why a reply was found out (REASON_FIGURE, REASON_HOLD, REASON_CALL or REASON_PROMISE), or
        None."""
        line = self._lines.get(reply)
        return line.found if line else None

    def unallowed(self, reply: str) -> int:
        """How many figures nobody may say the clause that found a reply out holds."""
        line = self._lines.get(reply)
        return line.unallowed if line else 0

    def tick(self) -> List[Tuple[str, str]]:
        """(reply, verdict) for each held reply whose verdict changed: one that waited for the
        user's transcript, or one whose audio was held too long (FINDING, REASON_HOLD)."""
        out = []
        now = self._clock()
        for reply, line in self._lines.items():
            if line.verdict != HELD:
                continue
            verdict = self._judge(line)
            if verdict == HELD and line.audio_since is not None and now - line.audio_since > GATE_MAX_HOLD_S:
                line.found = REASON_HOLD
                verdict = line.verdict = FINDING
            if verdict != HELD:
                out.append((reply, verdict))
        return out

    def close(self, reply: str) -> None:
        self._lines.pop(reply, None)

    def _judge(self, line: _Line) -> str:
        line.verdict = self._verdict(line)
        if line.verdict == CLEARED:
            line.audio_since = None
            line.played = line.played or line.done
        return line.verdict

    def _verdict(self, line: _Line) -> str:
        if line.found:
            return FINDING
        if line.said is not None and line.said.startswith(_normalised(line.text)):
            return CLEARED
        if line.calls:
            if not line.text.strip():
                return HELD     # its words may come after its call, after audio even: held until then
            line.found = REASON_CALL
            return FINDING
        now = self._clock()
        allowed = self._ledger.allowed() | line.extra
        read = figures if line.said is not None else model_figures
        while line.judged < len(line.text):
            m = _CLAUSE_END.search(line.text, line.judged)
            end = m.end() if m else (len(line.text) if line.done else None)
            if end is None:
                break
            unallowed = read(line.text[line.judged:end]) - allowed
            if unallowed:
                if self._ledger.waiting(now):
                    break
                line.found, line.unallowed = REASON_FIGURE, len(unallowed)
                return FINDING
            line.judged = end
        if line.text[line.judged:].strip():
            return HELD
        if self._waits_for_call(line):
            return HELD     # a call to ask_hcg_analytics may still be announced: the line would be muted
        if line.said is None and line.lookup_follows and not line.played and promises_lookup(line.text):
            line.found = REASON_PROMISE
            return FINDING
        return CLEARED

    def _waits_for_call(self, line: _Line) -> bool:
        """A line of the model's, not yet heard, whose reply may still announce a call to
        ask_hcg_analytics. One heard already is not held again for a call (a piece of its transcript
        after its first audio, never recorded): that would stall it mid-word, and the call could
        only cut it."""
        return (line.said is None and not line.calls and not line.ended and not line.played
                and self._clock() - line.text_at < CALL_WAIT_S)


class Comparison(NamedTuple):
    """compare()'s verdict: EXACT, WORDING (other words, the same figures) or FIGURES (the figures
    differ), with how many different figures each side says and how many the transcript says that
    the text given does not."""
    kind: str
    said_figures: int
    given_figures: int
    extra: int


EXACT = "exact"
WORDING = "wording"
FIGURES = "figures"


def compare(transcript: str, given: str) -> Comparison:
    """What Voice Live said (its transcript) against the text it was given: their figures read in
    digits or in words (figures()), so a transcript that writes "4.56 lakh" for "four point five
    six lakh" says the same figure."""
    said, text = _normalised(transcript), _normalised(given)
    said_numbers, given_numbers = figures(said), figures(text)
    counts = (len(said_numbers), len(given_numbers), len(said_numbers - given_numbers))
    if said == text:
        return Comparison(EXACT, *counts)
    if said_numbers == given_numbers:
        return Comparison(WORDING, *counts)
    return Comparison(FIGURES, *counts)
