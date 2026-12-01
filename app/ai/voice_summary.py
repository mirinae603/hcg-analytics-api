"""The spoken summary of an answer in a voice turn: checked before a word of it is said.

A question asked out loud is answered by the same analysis as a typed one, and the analysis
model also writes what the voice says: one or two sentences that sum up the WHOLE answer, with
its figures (orchestrator.VOICE_SUMMARY_SYSTEM; the `answer` event's `voice_summary`), from the
answer it just wrote and the real results behind it. from_analysis() says it only when it passes
every check below against the final answer (the one the audit accepted, without the ⚠️ banner),
else None, and the code reading is said instead (app/ai/speech.py: the answer's first statement,
in natural words). A checked and an unchecked answer are summarised alike; voice_reply.SpokenTurn
says an unchecked one's summary after a warning that its figures could not be double-checked.

Exact numbers only (the user's decision of 2026-12-01). Every figure of the summary must be a
figure the written answer shows, exactly: voice_slots.slot_text turns each into the answer's slot
of the same kind and value (a figure the answer does not write, or writes otherwise, rounded or
computed, has none: reason not_in_answer), voice_slots.parse holds each slot to its own unit,
scale and kind, and voice_slots.render says each slot from the answer's own figure text. So every
figure said is one the answer states, and the answer's figures are the ones the audit checked
against the query results. What a figure is said WITH (the hospital, the item, the measure) is
not matched against the answer: a reader of the answer's wording rejected correct summaries
("₹10.21 Cr of drugs were formulary-compliant" read as a compliance), and the summary is written
by the model that wrote the answer, from the same results.

The checks (review), in slot form, in order:

  - empty (empty);
  - the slots (voice_slots.parse): a slot that is not the answer's (unknown_slot), one not written
    as a slot (malformed_slot: a bracketed id), a unit, scale, sign or month word beside a slot
    (slot_unit), a slot used as another kind of number (slot_kind), a number that is no figure of
    the answer, in words or a multiple ("doubled") the answer does not write (free_number);
  - plain sentences: no markdown, list, emoji or quotation (format), no greeting, question,
    sign-off or talk of the screen (style); at most MAX_SUMMARY_SENTENCES sentences and
    MAX_SUMMARY_WORDS words once read for the ear (too_long), at most MAX_SUMMARY_FIGURES F slots
    (too_many_figures); a slot that cannot be read aloud (figures);
  - at most MAX_SUMMARY_SPOKEN_WORDS words once spoken (too_long_spoken).

The soft checks (_soft), for a summary that passed every hard check: it must say at least
MIN_SUMMARY_FIGURES F slots when the answer's prose has that many (thin), and not only the
answer's first statement when the rest has at least TOP_LINE_MIN_LATER_FIGURES figures of its
own (top_line). One that fails is still said (outcome=soft): it is checked, only thin.

The first-sentence rescue (_judged). A summary of two sentences that fails a check while its
first sentence alone passes every check has that first sentence said, whole and unedited
(outcome=first_sentence, with the whole summary's reason), when it says at least one F slot and
the dropped sentence says no qualifying word (speech.QUALIFYING_TERMS: "but", "excluding",
"provisional" ...). Never for one that is not plain sentences (format).

The corrected retry, before any of this is said (orchestrator: the summary alone is written once
more, from the final answer, the summary and what was wrong): retry_reason() says whether a
summary is empty or breaks a limit (RETRY_PROBLEMS: the reasons, and what the writer is told), and
better() whether what would be said for the corrected one beats what would be said for the first
(said whole, then its first sentence, then nothing). The rescue and the code reading stay for what
the retry does not mend. In the round-5 live runs (2026-12-01) 5 of 10 summaries failed: 3 said
four figures, 1 was too long, 1 was never written.

Pure code: no model call, no network. One log line per summary said, `voice.summary outcome=
reason= figures= words=`, never its text, a figure or a name.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from typing import NamedTuple, Optional

from app.ai import orchestrator, speech, voice_slots
from app.ai.voice_slots import _W

log = logging.getLogger(__name__)
# As in the orchestrator: the app configures no logging, so the INFO line of a spoken summary
# would go nowhere. A plain stderr handler only when nobody configured one.
if not log.handlers and not logging.getLogger().handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)

# The longest summary read. The longest allowed (MAX_SUMMARY_WORDS words, MAX_SUMMARY_FIGURES
# figures) is about 300 characters; anything past this is no spoken summary, and is not slotted.
MAX_WRITTEN_SUMMARY_CHARS = 600
# What may be said: sentences, words and figures, the limits the analysis model is given
# (orchestrator.VOICE_*), counted once the slots are filled and read for the ear
# (speech.for_the_ear: a product's pack and a hospital's code beside its name are not said). Only
# F slots count as figures: a date, a period or a ranking's size says when or which, not how much.
MAX_SUMMARY_SENTENCES = orchestrator.VOICE_MAX_SENTENCES
MAX_SUMMARY_WORDS = orchestrator.VOICE_MAX_WORDS
MAX_SUMMARY_FIGURES = orchestrator.VOICE_MAX_FIGURES
# The soft checks (_soft): a summary says at least MIN_SUMMARY_FIGURES F slots when the answer's
# prose has them (thin), and one that says only the answer's first statement fails when the rest
# of the answer has at least TOP_LINE_MIN_LATER_FIGURES figures of its own (top_line).
MIN_SUMMARY_FIGURES = 2
TOP_LINE_MIN_LATER_FIGURES = 2
# Once the slots are spelt out: MAX_SUMMARY_WORDS written words, and MAX_SUMMARY_FIGURES figures
# at up to SPOKEN_WORDS_PER_FIGURE more words each ("₹16.39 L", two written words, is "sixteen
# point three nine lakh rupees", six). 50 words is about 25 s at the voice's pace (about two words
# a second in the live run of 2026-11-30) at the cap; a summary at the target (about 25 words,
# three figures) is about 35-40 words spoken, 17-20 s. Its own reason (too_long_spoken): date and
# period slots add spoken words the written limit does not see.
SPOKEN_WORDS_PER_FIGURE = 5
MAX_SUMMARY_SPOKEN_WORDS = MAX_SUMMARY_WORDS + MAX_SUMMARY_FIGURES * SPOKEN_WORDS_PER_FIGURE
# The outcomes logged: the summary said whole; its first sentence alone said (the rescue:
# _judged); said whole although it failed a soft check; or the code reading said instead.
SPOKEN = "spoken"
FIRST_SENTENCE = "first_sentence"
SOFT = "soft"
FALLBACK = "fallback"
# The reasons after which a summary's first sentence is never said alone (_judged): there is
# nothing, or it is not plain sentences.
_NOT_RESCUED = frozenset({"empty", "format"})
# The reasons a summary is written once more, corrected, before it is said (the orchestrator's
# retry of the summary alone): it is empty, or it breaks a limit. Each with what the writer is
# told was wrong, and every limit again: the checks name the first limit a summary breaks, and in
# the offline probe of 2026-12-01 a three-sentence summary told only of its length came back in
# two sentences with four figures (2 of 3 tries). A summary that fails another check (a figure not
# as the answer writes it, its style) is not retried: the rescue and the code reading take it.
_RETRY_LIMITS = (f"Write at most {MAX_SUMMARY_SENTENCES} sentences, about {orchestrator.VOICE_TARGET_WORDS} words "
                 f"(never more than {MAX_SUMMARY_WORDS}) and at most {MAX_SUMMARY_FIGURES} figures: count them.")
RETRY_PROBLEMS = {
    "empty": "No spoken summary was written. " + _RETRY_LIMITS,
    "too_long_written": f"It is far longer than {MAX_SUMMARY_WORDS} words. " + _RETRY_LIMITS,
    "too_long": f"It is longer than {MAX_SUMMARY_WORDS} words or {MAX_SUMMARY_SENTENCES} sentences. " + _RETRY_LIMITS,
    "too_many_figures": (f"It says more than {MAX_SUMMARY_FIGURES} figures (amounts, percentages and counts; a "
                         "month or year is not one). " + _RETRY_LIMITS),
    "too_long_spoken": (f"Said aloud, each figure in full words, it runs past {MAX_SUMMARY_SPOKEN_WORDS} words: "
                        "it needs fewer figures or fewer words. " + _RETRY_LIMITS),
}
# How good what would be said for a summary is (better()): the whole of it, then its first sentence
# alone, then nothing (the code reading).
_RANK = {SPOKEN: 2, SOFT: 2, FIRST_SENTENCE: 1, FALLBACK: 0}


def from_analysis(written: object, answer: str) -> Optional[str]:
    """The words to say for the spoken summary the analysis model `written` for `answer` (the
    final answer, without the ⚠️ banner), or None when there is none to say: not a string, blank
    or longer than MAX_WRITTEN_SUMMARY_CHARS, a figure the answer does not write (not_in_answer),
    or a failed check (review). Logs one line, never the text. The caller says the code reading
    on None, and on an error of the checks themselves (voice_reply.SpokenTurn catches it)."""
    verdict, figures = _analysed(written, answer)
    return _logged(verdict.spoken, verdict.reason, verdict.outcome, figures=figures)


def retry_reason(written: object, answer: str) -> Optional[str]:
    """Why the summary `written` for `answer` is to be written once more, corrected: its reason
    when it is empty or breaks a limit (a key of RETRY_PROBLEMS), whether or not its first sentence
    could be said alone; else None. Pure, logs nothing."""
    reason = _analysed(written, answer)[0].reason
    return reason if reason in RETRY_PROBLEMS else None


def better(retried: object, written: object, answer: str) -> bool:
    """True when what would be said for the corrected summary `retried` beats what would be said
    for the first one, `written` (_RANK): a retry that is no better leaves the first one, its
    rescue and the code reading as they were. Pure, logs nothing."""
    return _RANK[_analysed(retried, answer)[0].outcome] > _RANK[_analysed(written, answer)[0].outcome]


def _analysed(written: object, answer: str) -> tuple[Verdict, int]:
    """from_analysis()'s verdict for `written`, with how many F slots it says (for a figure the
    answer does not write: how many such), without the log line."""
    if not isinstance(written, str) or not written.strip():
        return Verdict(None, "empty", FALLBACK), 0
    if len(written) > MAX_WRITTEN_SUMMARY_CHARS:
        return Verdict(None, "too_long_written", FALLBACK), 0
    slotted_text, missing = voice_slots.slot_text(written, voice_slots.slot_answer(answer))
    if missing:
        return Verdict(None, "not_in_answer", FALLBACK), missing
    figures = len({m.group(0) for m in voice_slots.TOKEN.finditer(slotted_text) if m.group(1) == voice_slots.FIGURE})
    return review(slotted_text, answer), figures


def _logged(spoken: Optional[str], reason: str, outcome: str, figures: int = 0) -> Optional[str]:
    log.info("voice.summary outcome=%s reason=%s figures=%d words=%d", outcome, reason, figures,
             len(spoken.split()) if spoken else 0)
    return spoken


# The format check: markdown, list and quotation marks (braces are slots, read by parse), and a
# leading list item.
_FORMAT_CHARS = re.compile(r"[*#|`_\[\]<>•▪◦~\"“”„]")
_LEADING_ITEM = re.compile(r"^(?:[-+–—]\s|\d{1,2}[.)]\s)")
# The style check: a greeting or filler start, a sign-off, talk of the screen.
# A leading "So" is filler; "So far this year" is a window.
_FILLER_START = re.compile(r"^(?:hi|hello|sure|certainly|of\s+course|great\s+question|okay|ok|so(?!\s+far\b))\b",
                           re.I)
_SIGN_OFF = re.compile(_W + r"(?:let\s+me\s+know|hope\s+this\s+helps|feel\s+free|please)\b", re.I)
_SCREEN = re.compile(_W + r"(?:as\s+you\s+can\s+see|screen|shown\s+(?:below|above|here)|(?:chart|table|graph)s?)\b",
                     re.I)


# ---------------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------------

class Verdict(NamedTuple):
    """What review() makes of a summary: the words to say (None: the code reading is said), the
    reason ("ok", the soft check it failed, or the first hard check it failed; for a rescued
    first sentence, the whole summary's) and the outcome to log (SPOKEN, FIRST_SENTENCE, SOFT or
    FALLBACK)."""
    spoken: Optional[str]
    reason: str
    outcome: str


class _Judged(NamedTuple):
    """review()'s verdict with how many F slots the summary says (a rescued first sentence must
    say one)."""
    verdict: Verdict
    figures: int


def check(content: Optional[str], answer: str) -> tuple[Optional[str], str]:
    """The hard checks of a summary in slot form, on the whole of it: (the words to say or None,
    the reason). A summary that passes every hard check is "ok" here, whatever the soft checks
    say; one that fails is not rescued."""
    verdict = _judge(content, answer, soft=False).verdict
    return verdict.spoken, verdict.reason


def review(content: Optional[str], answer: str, soft: bool = True) -> Verdict:
    """What is said for a summary in slot form: the whole of it (SPOKEN, "ok") when it passes
    every check, its first sentence (FIRST_SENTENCE, the whole's reason) when the rescue allows
    (_judged), the whole (SOFT, the reason) when it passes every hard check but, with `soft`,
    fails a soft one (_soft), else (None, the first failed check's reason, FALLBACK). The words
    said are the summary with each slot filled and said on its own (voice_slots.render). Pure
    code; the answer's slots are cached."""
    return _judged(content, answer, soft).verdict


def _no(reason: str) -> _Judged:
    return _Judged(Verdict(None, reason, FALLBACK), 0)


def _judged(content: Optional[str], answer: str, soft: bool = True) -> _Judged:
    """_judge() with the first-sentence rescue: when the whole summary fails a check (other
    than _NOT_RESCUED) and is two sentences, its first sentence, exactly as written, is said
    (FIRST_SENTENCE, with the whole's reason) when alone it passes every check (soft ones too)
    with at least one F slot, and the second sentence says no qualifying word
    (speech.QUALIFYING_TERMS). A first sentence that passes alone is proven free of the fault:
    the whole failed a limit, or a check of the second sentence."""
    whole = _judge(content, answer, soft)
    if whole.verdict.spoken is not None or whole.verdict.reason in _NOT_RESCUED:
        return whole
    sentences = _two_sentences(content.strip())
    if sentences is None or speech._says_qualifying(sentences[1]):
        return whole
    alone = _judge(sentences[0], answer, soft)
    if alone.verdict.outcome != SPOKEN or not alone.figures:
        return whole
    return _Judged(Verdict(alone.verdict.spoken, whole.verdict.reason, FIRST_SENTENCE), alone.figures)


def _two_sentences(text: str) -> Optional[tuple[str, str]]:
    """A summary of exactly two sentences as (first, second), each exactly as written; else
    None. Split as the filled summary is (speech._split_sentences), each slot token read as a
    figure: masked as digits, so "{F3} of it ..." starts a sentence as "₹4.56 L of it ..." does."""
    masked = voice_slots.TOKEN.sub(lambda m: "0" * len(m.group(0)), text)
    sentences = speech._split_sentences(masked)
    if len(sentences) != 2:
        return None
    second = masked.index(sentences[1], len(sentences[0]))
    return text[:second].strip(), text[second:].strip()


def _judge(content: Optional[str], answer: str, soft: bool = True) -> _Judged:
    """The checks of a summary in slot form, on the whole of it (see the module docstring for
    their order), with the count of F slots said."""
    text = content.strip() if isinstance(content, str) else ""
    if not text:
        return _no("empty")
    slotted = voice_slots.slot_answer(answer)
    reply = voice_slots.parse(text, slotted)
    if reply.fault:
        return _no(reply.fault)
    if _bad_format(reply.neutral):
        return _no("format")
    if _bad_style(reply.neutral):
        return _no("style")
    if len(reply.uses) > voice_slots.MAX_SLOT_USES:
        return _no("too_long")
    rendered = voice_slots.render(reply, slotted, answer)
    if (len(speech._split_sentences(rendered.written)) > MAX_SUMMARY_SENTENCES
            or rendered.ear_words > MAX_SUMMARY_WORDS):
        return _no("too_long")
    figures = {use.id for use in reply.uses if use.id.startswith(voice_slots.FIGURE)}
    if len(figures) > MAX_SUMMARY_FIGURES:
        return _no("too_many_figures")
    if any(not slotted.slot(use.id).readable for use in reply.uses) or not speech.speakable(rendered.spoken, answer):
        return _no("figures")
    if len(rendered.spoken.split()) > MAX_SUMMARY_SPOKEN_WORDS:
        return _no("too_long_spoken")
    weak = _soft(reply, slotted) if soft else None
    if weak:
        return _Judged(Verdict(rendered.spoken, weak, SOFT), len(figures))
    return _Judged(Verdict(rendered.spoken, "ok", SPOKEN), len(figures))


def _bad_format(text: str) -> bool:
    return ("\n" in text or "\r" in text or bool(_FORMAT_CHARS.search(text)) or bool(_LEADING_ITEM.match(text))
            or any(unicodedata.category(ch) == "So" for ch in text))   # emoji; ₹ is Sc, allowed


def _bad_style(text: str) -> bool:
    return ("?" in text or bool(_FILLER_START.match(text)) or bool(_SIGN_OFF.search(text))
            or bool(_SCREEN.search(text)))


# ---- the soft checks ----
def _soft(reply: voice_slots.Reply, slotted: voice_slots.Slotted) -> Optional[str]:
    """The soft check a reply that passed every hard check fails, or None. Pure.

    thin: it says fewer than MIN_SUMMARY_FIGURES F slots while the answer's visible prose (no
    table) has at least that many.
    top_line: every F slot it says is in the answer's first statement, while at least
    TOP_LINE_MIN_LATER_FIGURES visible F slots are in a later statement or a table: the
    screen's top line read out again, not the whole answer."""
    figures = [s for s in slotted.slots if s.kind == voice_slots.FIGURE and not s.hidden]
    used = {use.id for use in reply.uses if use.id.startswith(voice_slots.FIGURE)}
    prose = [s for s in figures if slotted.lines[s.line].kind != voice_slots.TABLE]
    if len(used) < MIN_SUMMARY_FIGURES and len(prose) >= MIN_SUMMARY_FIGURES:
        return "thin"
    later = [s for s in figures if s.statement != 0]
    if used and all(slotted.slot(slot_id).statement == 0 for slot_id in used) \
            and len(later) >= TOP_LINE_MIN_LATER_FIGURES:
        return "top_line"
    return None
