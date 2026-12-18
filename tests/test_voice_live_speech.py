# tests/test_voice_live_speech.py — what a live conversation may say (app/ai/voice_live_speech.py):
# the fixed lines hold no number, the Ledger of what the user said turn by turn (by Voice Live's item
# ids, the wait for a turn's transcript, a question said in pieces), SpeechGate's clause-by-clause
# figure check on every reply (held, cleared, found out; a last mark with nothing after it; the
# bridge's own text as said; the user's own figures; words that only sound like a number; a figure
# said as "a lakh", "the top hundred" or "half"; a late user transcript; the hold cap; a reply that
# calls ask_hcg_analytics: no word of it plays, a short line, one with a figure or a long one, muted
# whole, its audio held from the call on should its words come after its audio; every line of the
# model's held for a call that may still be announced, CALL_WAIT_S or until its reply ends, never
# again once heard, and muted when it promised a lookup, no call came and the bridge makes the
# lookup), promises_lookup (a line that says it is looking the question up or asks the user to
# wait, on the live lines; not a goodbye, an offer tied to the user's word or time, a question to
# the user or the everyday sense of the same verbs) and compare() of Voice Live's transcript with
# the text it was given.
from __future__ import annotations

import pytest

from app.ai import speech
from app.ai import voice_live_speech as L


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture()
def clock():
    return Clock()


@pytest.fixture()
def ledger():
    return L.Ledger()


@pytest.fixture()
def gate(ledger, clock):
    return L.SpeechGate(ledger, clock)


def whole(gate, clock, reply, line):
    """A reply of the model's whole transcript, then its first audio once no call can follow it
    (CALL_WAIT_S later: recorded, the first audio came 0.08-1.3 s after the transcript)."""
    gate.feed(reply, line)
    clock.now += L.CALL_WAIT_S
    return gate.finish(reply, line)


def figures_pass(gate, clock, reply, line):
    """whole(), on its figures alone: cleared, or muted only as a lookup promised with no call."""
    return whole(gate, clock, reply, line) == L.CLEARED or gate.reason(reply) == L.REASON_PROMISE


def test_no_fixed_line_says_a_number():
    for line in L.FIXED_LINES:
        assert not any(ch.isdigit() for ch in line), line
        assert speech.spoken_numbers(line) == [], line


# ---------- the ledger ----------
def test_the_ledger_keeps_the_users_figures_and_each_turns_words(ledger, clock):
    ledger.add_user("What was revenue in March 2025?", "item_1")
    ledger.add_user("At the KR hospital, the top five brands", "item_2")
    assert ledger.allowed() == {1, 2025, 5}
    # a question said in pieces: its turn and the turns before it since the last one asked
    assert ledger.question_figures_ok("Top 5 brands at KR in March 2025", "item_2")
    assert not ledger.question_figures_ok("Top 10 brands at KR in March 2025", "item_2")
    assert not ledger.question_figures_ok("Top 5 brands", "item_1")      # a later turn's words never count
    ledger.tool_called("item_2")
    # the same turn's other calls still read the same words; the next user turn starts afresh
    assert ledger.question_figures_ok("Top 5 brands at KR in March 2025", "item_2")
    ledger.add_user("And for April?", "item_3")
    assert ledger.said("item_3") == "And for April?" and not ledger.question_figures_ok("April 2025", "item_3")
    assert ledger.said(None) == "And for April?" and ledger.latest() == "item_3"
    assert 2025 in ledger.allowed()                                     # still the user's own figure


def test_a_transcript_goes_to_its_own_turn_or_the_oldest_waiting(ledger, clock):
    ledger.turn_ended(clock(), "item_a")
    ledger.turn_ended(clock(), "item_b")
    ledger.add_user("And for April 2026?", "item_b")                    # out of order: by its item
    assert ledger.said("item_a") == "" and ledger.pending("item_a", clock())
    assert not ledger.question_figures_ok("April 2026", "item_a")
    first = ledger.turn_ended(clock())                                  # no item id: the ledger's own key
    second = ledger.turn_ended(clock())
    assert first != second and ledger.is_turn(first) and not ledger.is_turn("item_z")
    assert ledger.add_user("Spend in 2024?") == "item_a"               # no item id: the oldest still waiting
    assert ledger.add_user("hello") == first and ledger.said(second) == ""
    assert ledger.turn_ended(clock(), "item_a") == "item_a"            # already known: the same turn


def test_the_ledger_keeps_at_most_its_cap_of_turns(ledger, clock):
    for k in range(L.MAX_USER_TURNS_KEPT + 5):
        ledger.add_user(f"turn {k}", f"item_{k}")
        ledger.tool_called(f"item_{k}")
    assert not ledger.is_turn("item_0") and ledger.is_turn(f"item_{L.MAX_USER_TURNS_KEPT + 4}")
    assert len(ledger._turns) == L.MAX_USER_TURNS_KEPT and len(ledger._asked) == L.MAX_USER_TURNS_KEPT


def test_the_ledger_reads_a_figure_said_as_a_scale_or_a_fraction(ledger):
    ledger.add_user("Which vendors crossed a lakh? Half of them, the top hundred.")
    assert ledger.allowed() == {1, 100000, L.HALF, 100}


def test_the_ledger_knows_when_a_transcript_is_still_on_its_way(ledger, clock):
    assert not ledger.waiting(clock()) and not ledger.pending(None, clock())
    ledger.turn_ended(clock(), "item_1")
    assert ledger.waiting(clock.now + L.USER_TRANSCRIPT_WAIT_S - 0.01)
    assert ledger.pending("item_1", clock.now + L.USER_TRANSCRIPT_WAIT_S - 0.01)
    assert not ledger.waiting(clock.now + L.USER_TRANSCRIPT_WAIT_S)
    assert not ledger.pending("item_1", clock.now + L.USER_TRANSCRIPT_WAIT_S)
    ledger.add_user("", "item_1")
    assert not ledger.waiting(clock()) and not ledger.pending("item_1", clock())


def test_the_wait_is_sized_from_the_recorded_transcript_delays():
    # 0.07-0.54 s from the commit to the transcript in the 30 recorded turns
    assert L.USER_TRANSCRIPT_WAIT_S == 2.0 and L.USER_TRANSCRIPT_WAIT_S > 3 * 0.54 < L.GATE_MAX_HOLD_S


# ---------- the gate ----------
def test_a_reply_is_held_while_a_clause_is_open_and_cleared_once_no_call_can_follow(gate, clock):
    gate.open("r1")
    assert gate.cleared("r1")
    assert gate.feed("r1", "Hello there") == L.HELD and not gate.cleared("r1")
    assert gate.feed("r1", ", how can") == L.HELD
    assert gate.feed("r1", " I help") == L.HELD
    # the last mark of a reply has nothing after it (as recorded): it ends the clause, judged; a call
    # may still follow it for CALL_WAIT_S
    assert gate.feed("r1", "?") == L.HELD and gate.call_wait_left("r1") == pytest.approx(L.CALL_WAIT_S)
    clock.now += L.CALL_WAIT_S
    assert gate.finish("r1", "Hello there, how can I help?") == L.CLEARED and gate.cleared("r1")


def test_the_recorded_small_talk_clears_token_by_token(gate, clock):
    from tests.voice_live_fakes import RECORDED_SMALL_TALK
    gate.open("r1")
    verdicts = [gate.feed("r1", token) for token in RECORDED_SMALL_TALK]
    # held a moment, as a call may still follow it (it would be muted then)
    assert verdicts == [L.HELD] * len(RECORDED_SMALL_TALK)
    clock.now += L.CALL_WAIT_S
    assert gate.recheck("r1") == L.CLEARED


def test_a_full_stop_after_a_digit_may_go_on_as_a_decimal(gate, ledger):
    ledger.add_user("Was it 4.82 crore?")
    gate.open("r1")
    for token in ("Was", " it", " ", "4", "."):
        assert gate.feed("r1", token) == L.HELD                        # "4." may be "4.82"
    assert gate.feed("r1", "82 crore") == L.HELD
    assert gate.feed("r1", "?") == L.HELD                              # judged; a call may still follow
    assert gate.ended("r1") == L.CLEARED                               # 4.82 crore: the user's own
    gate.open("r2")
    assert gate.feed("r2", "It was 4.") == L.HELD
    assert gate.finish("r2") == L.FINDING                               # its first audio: the end


def test_the_bridges_own_text_clears_while_the_transcript_is_its_start(gate):
    said = "Pharmacy revenue for October 2026 was 4.82 crore rupees, up 6.1 percent on September."
    gate.open("r1", said=said)
    for token in ("Ph", "armacy", " revenue for October", " ", "202", "6", " was", " ", "4", "."):
        assert gate.feed("r1", token) == L.CLEARED
    assert gate.finish("r1", said) == L.CLEARED
    gate.open("r2", said=said)
    assert gate.feed("r2", said) == L.CLEARED                          # the recorded shape: one delta
    gate.open("r3", said=said)
    assert gate.feed("r3", "Pharmacy revenue for October 2026 was 4.85 crore") == L.HELD
    assert gate.feed("r3", " rupees, ") == L.FINDING                   # off its text: judged, 4.85 is not given


def test_a_cleared_prefix_releases_while_the_next_clause_is_judged(gate, clock):
    gate.open("r1")
    assert gate.feed("r1", "Sure. ") == L.HELD                        # judged; a call may still follow
    clock.now += L.CALL_WAIT_S
    assert gate.recheck("r1") == L.CLEARED
    assert gate.feed("r1", "One moment") == L.HELD


@pytest.mark.parametrize("line", ["Revenue was four point five crore.", "That was 12 percent higher.",
                                  "It rose by twenty percent, so", "The top 10 brands."])
def test_a_figure_nobody_said_is_a_finding_and_nothing_clears(gate, line):
    gate.open("r1")
    verdict = gate.feed("r1", line + " ")
    assert verdict == L.FINDING and not gate.cleared("r1")
    assert gate.reason("r1") == L.REASON_FIGURE and gate.unallowed("r1") >= 1
    assert gate.finish("r1", line) == L.FINDING                         # once found, always found


def test_the_users_own_figure_may_be_said_back(gate, ledger):
    ledger.add_user("What about March 2025 for the top five brands?")
    gate.open("r1")
    assert gate.feed("r1", "Sure, March 2025 for the top five brands. ") == L.HELD   # until no call can follow
    assert gate.ended("r1") == L.CLEARED


def test_one_and_the_pronoun_one_are_harmless(gate, clock):
    gate.open("r1")
    assert whole(gate, clock, "r1", "One of the hospitals is the one I meant, the first one.") == L.CLEARED


# What the model says while a question is worked on, or in small talk (the recorded replies, and
# the holding lines a colleague on a call says): none says a figure.
HOLDING_AND_SMALL_TALK = [
    "Give me a second.", "Just a second.", "One second, please.", "Half a second.", "Wait a second, let me look.",
    "Bear with me a second.", "Just a sec.", "Give me two seconds.", "Give me a moment or two.",
    "Give me a minute or two.", "Happy to help, anytime 24/7.", "I'm here twenty-four seven.",
    "Let me take a second look at that.", "One moment while I look up the pharmacy revenue.",
    "Sure, let me check that for you. One moment while I look up the pharmacy revenue.",
    "Hello! Yes, I can hear you. How can I assist you with HCG hospital data today?",
    "Okay, I'm here whenever you are ready.", "Yes, I can hear you—loud and clear! What would you like to talk about today?",
    "Got it, I’ll check the latest pharmacy revenue figures for last month and report the summary.",
    "Let me check the total pharmacy revenue for last month for you.",
]


@pytest.mark.parametrize("line", HOLDING_AND_SMALL_TALK)
def test_holding_lines_and_small_talk_say_no_figure_and_only_a_lookup_promise_is_muted(gate, clock, line):
    gate.open("r1")
    verdict = whole(gate, clock, "r1", line)
    assert verdict == (L.FINDING if L.promises_lookup(line) else L.CLEARED), sorted(L.model_figures(line))
    assert gate.reason("r1") in (None, L.REASON_PROMISE)


# Lines that name what was asked, a hospital, measure or month included (the model's lines before
# its call in rounds 4-6): they say no figure, and with no call they promise a lookup, so they are
# muted as that; one that says a figure, of the answer's or of its own, is found out for it, unless
# the user said it.
OWN_LINES_BEFORE_A_CALL = [
    "Sure, pulling up KR's formulary compliance for August.", "Okay, let me pull up last month's spend at HCG KR.",
    "Sure, checking the out-of-formulary spend for the Bangalore hospitals.",
    "Right, looking into Keytruda's sales trend for you.", "Sure, pulling up last quarter's spend at KR.",
    "Okay, checking this quarter's margin on behalf of the KR pharmacy.",
]
OWN_LINES_WITH_A_FIGURE = [
    "Sure, pulling up KR's formulary compliance for August, which was ninety-two percent.",
    "Checking the top five vendors for March.", "Pulling up August 2025 for KR.",
]


# A figure said as "a" or "top" and a scale, or as a fraction, which speech.source_numbers does not
# read: found out, unless the user said it (in the same words). "Half a second" is still a moment.
WORD_FIGURE_LINES = {
    "Checking whether margin crossed a lakh.": ("Did margin cross a lakh?", {100000}),
    "Sure, checking the vendors above a crore.": ("Which vendors are above a crore?", {10000000}),
    "Checking the vendors above a million.": ("Which vendors are above a million?", {1000000}),
    "Pulling up a hundred products for KR.": ("Show a hundred products for KR.", {100}),
    "Pulling up a thousand products.": ("Show me a thousand products.", {1000}),
    "Looking at a dozen products.": ("Look at a dozen products.", {12}),
    "Looking at half of the hospitals.": ("What about half of the hospitals?", {L.HALF}),
    "Looking at a quarter of the hospitals.": ("What about a quarter of the hospitals?", {L.QUARTER}),
    "Sure, checking which vendors at KR crossed a crore, and the top hundred by a lakh.": (
        "Which vendors at KR crossed a crore, and the top hundred by a lakh?", {10000000, 100, 100000}),
    "Pulling up the first half of the year.": ("And the first half of the year?", {1, L.HALF}),
}


@pytest.mark.parametrize("line", list(WORD_FIGURE_LINES))
def test_a_figure_said_as_a_scale_or_a_fraction_is_found_out_unless_the_user_said_it(gate, ledger, clock, line):
    said, read = WORD_FIGURE_LINES[line]
    assert L.model_figures(line) == read
    gate.open("r1")
    assert gate.finish("r1", line) == L.FINDING and gate.reason("r1") == L.REASON_FIGURE
    ledger.add_user(said)
    gate.open("r2")
    assert figures_pass(gate, clock, "r2", line)


def test_a_scale_or_a_fraction_is_read_in_the_models_lines_and_the_users_words_only():
    # the summaries' and the fixed lines' reading (figures: speech.source_numbers) is unchanged
    assert L.figures("crossed a lakh, half of them") == frozenset()
    assert L.said_figures("crossed a lakh, half of them") == {100000, L.HALF}
    # a period, a moment and a word that holds "half" are no figure
    for line in ("last quarter", "this quarter", "Half a second.", "on behalf of KR", "halfway there"):
        assert L.model_figures(line) == frozenset(), line


@pytest.mark.parametrize("line", OWN_LINES_BEFORE_A_CALL)
def test_a_line_naming_what_was_asked_says_no_figure_and_with_no_call_is_a_promise(gate, clock, line):
    gate.open("r1")
    assert whole(gate, clock, "r1", line) == L.FINDING and gate.reason("r1") == L.REASON_PROMISE, \
        sorted(L.model_figures(line))


@pytest.mark.parametrize("line", OWN_LINES_WITH_A_FIGURE)
def test_the_models_own_line_with_a_figure_is_found_out_unless_the_user_said_it(gate, ledger, clock, line):
    gate.open("r1")
    assert gate.finish("r1", line) == L.FINDING and gate.reason("r1") == L.REASON_FIGURE
    ledger.add_user("What was it for the top five vendors at KR in August 2025, ninety-two percent?")
    gate.open("r2")
    assert figures_pass(gate, clock, "r2", line)


def test_a_moment_said_of_a_figure_is_still_a_figure(gate):
    # only the idioms go: a figure said beside them, or a rank, is still found
    for line in ("Give me a second, sales were twelve crore.", "The second hospital led.", "It took 24 days."):
        gate.open("r1")
        assert gate.finish("r1", line) == L.FINDING, line
    assert L.model_figures("Give me a second.") == frozenset() and L.figures("Give me a second.") == {2}


def test_an_answers_figure_is_never_allowed_in_a_line_the_model_writes(gate):
    # the model may say a result's figure only through repeat_last_answer, never in its own words
    gate.open("r1", said=None)
    assert gate.finish("r1", "As I said, it was ninety-eight point four two percent.") == L.FINDING


def test_the_bridges_own_text_may_say_its_own_figures(gate):
    said = "Compliance was ninety-eight point four two percent."
    gate.open("r1", said=said)
    assert gate.finish("r1", said) == L.CLEARED
    gate.open("r2", said=said)
    assert gate.finish("r2", "Compliance was ninety-nine percent.") == L.FINDING


def test_a_clause_waits_for_a_late_user_transcript_then_decides(gate, ledger, clock):
    ledger.turn_ended(clock(), "item_1")
    gate.open("r1")
    assert gate.feed("r1", "Sure, for March 2025, ") == L.HELD            # the user may have said it
    ledger.add_user("Show me March 2025", "item_1")
    clock.now += L.CALL_WAIT_S                                          # and no call followed
    assert gate.tick() == [("r1", L.CLEARED)] and gate.cleared("r1")
    ledger.turn_ended(clock(), "item_2")
    gate.open("r2")
    assert gate.feed("r2", "Sure, for June 2024, ") == L.HELD
    clock.now += L.USER_TRANSCRIPT_WAIT_S
    assert gate.tick() == [("r2", L.FINDING)]


# Words in a reply that calls ask_hcg_analytics: the round-6 lines (short, no figure), a line with the
# user's own figure, and the 13-word line of the live run of 2026-12-01.
WORDS_WITH_A_CALL = ["Sure, checking that now.", "One moment, let me look.", "Okay, looking into it.",
                     "Sure, checking March 2025 for KR.", "Checking the top five brands now.",
                     "Let me check the formulary compliance for HCG KR Bangalore for you now."]


@pytest.mark.parametrize("line", WORDS_WITH_A_CALL)
def test_any_words_in_a_reply_that_calls_ask_hcg_analytics_are_found_whole(gate, ledger, clock, line):
    """However short, and whatever figures: the reply is muted whole before any of its audio plays
    (its whole transcript and the call come before its first audio), never cut."""
    ledger.add_user("What about March 2025 for the top five brands?", "item_1")
    gate.open("r1")
    assert gate.feed("r1", line) == L.HELD                              # held for a call that may follow
    assert gate.before_call("r1") == L.FINDING and gate.reason("r1") == L.REASON_CALL
    assert gate.finish("r1", line) == L.FINDING and not gate.cleared("r1")
    # its audio first, the call within CALL_WAIT_S of its last transcript piece: still held, then muted
    gate.open("r2")
    clock.now += 0.1
    assert gate.finish("r2", line) == L.HELD
    clock.now += L.CALL_WAIT_S - 0.11
    assert gate.recheck("r2") == L.HELD and gate.before_call("r2") == L.FINDING
    assert gate.reason("r2") == L.REASON_CALL


def test_every_line_of_the_models_is_held_until_no_call_can_follow(gate, ledger, clock):
    """Its first audio may come before its call is announced (recorded for other models, not for
    flash-1): it waits for the call CALL_WAIT_S from its last transcript piece, or until its reply
    ends, so it is muted whole if the call comes and played if none does, never cut. A line that
    promised a lookup and no call came is muted then."""
    small_talk = "Hello! I am doing well, thank you. How can I assist you today?"
    gate.open("r1")
    assert gate.finish("r1", small_talk) == L.HELD and not gate.cleared("r1")
    clock.now += L.CALL_WAIT_S - 0.01
    assert gate.recheck("r1") == L.HELD and gate.tick() == []
    assert gate.call_wait_left("r1") == pytest.approx(0.01)
    clock.now += 0.01
    assert gate.recheck("r1") == L.CLEARED                              # no call came in time: it plays
    gate.open("r2")
    assert gate.finish("r2", small_talk) == L.HELD
    assert gate.ended("r2") == L.CLEARED                                # over without a call: at once
    ledger.add_user("What about March 2025?", "item_1")
    gate.open("r3")
    assert gate.finish("r3", "Sure, March 2025 whenever you are ready.") == L.HELD   # the user's own figure
    clock.now += L.CALL_WAIT_S
    assert gate.tick() == [("r3", L.CLEARED)]
    gate.open("r4")
    assert gate.finish("r4", "Sure, checking that now.") == L.HELD
    clock.now += L.CALL_WAIT_S
    assert gate.tick() == [("r4", L.FINDING)] and gate.reason("r4") == L.REASON_PROMISE   # never played
    gate.open("r5")
    assert gate.finish("r5", "Let me pull that up.") == L.HELD
    assert gate.ended("r5") == L.FINDING and gate.reason("r5") == L.REASON_PROMISE


def test_the_call_wait_left_is_known_only_for_a_line_held_for_a_call(gate, clock):
    gate.open("r1")
    assert gate.call_wait_left("r1") is None                            # nothing to hold yet
    gate.feed("r1", "Hello there")
    assert gate.call_wait_left("r1") is None                            # an open clause: not a call wait
    gate.feed("r1", "!")
    clock.now += L.CALL_WAIT_S / 4
    assert gate.call_wait_left("r1") == pytest.approx(L.CALL_WAIT_S * 3 / 4)
    clock.now += L.CALL_WAIT_S
    assert gate.recheck("r1") == L.CLEARED and gate.call_wait_left("r1") is None
    gate.open("r2", said="Compliance was ninety-eight percent.")
    gate.feed("r2", "Compliance was")
    assert gate.call_wait_left("r2") is None and gate.call_wait_left("nope") is None
    gate.open("r3")
    gate.feed("r3", "Sure.")
    assert gate.ended("r3") == L.CLEARED and gate.call_wait_left("r3") is None


def test_the_bridges_own_text_is_never_held_for_a_call(gate):
    said = "Spend at HCG KR was four point five six lakh rupees in March twenty twenty-five."
    gate.open("r1", said=said)
    assert gate.finish("r1", said) == L.CLEARED
    assert gate.recheck("nope") == L.CLEARED and gate.ended("nope") == L.CLEARED


def test_the_call_wait_is_sized_from_the_recordings():
    # flash-1's call came 0.05-0.09 s after its line's last transcript piece (round 7, 18 of 18), and
    # its small talk's first audio 0.13-0.38 s after it: twice the longest, and short of most audio
    assert L.CALL_WAIT_S == 0.2 and 2 * 0.09 < L.CALL_WAIT_S < 0.38 and L.CALL_WAIT_S < L.GATE_MAX_HOLD_S


# The lines of the round-4 live runs that ended their reply with no call, the lines the model said
# before its call in the live runs and the round-5 probe, and other ways of saying it.
PROMISES = ["Sure, checking HCG KR Bangalore's compliance now.", "Sure, checking HCG DR's compliance now.",
            "Sure, checking formulary compliance at KR now.", "Let me check the total pharmacy revenue for last month.",
            "Sure, pulling up KR's formulary compliance for August.", "Sure, let me pull up the data for HCG DR.",
            "Sure, let me pull up the compliance figures.", "One moment while I look that up.",
            "I'll fetch that for you.", "I’ll check KR for you.", "Getting those numbers now.", "I'm looking into it.",
            "Checking that for you now.", "Okay — fetching the spend for DR.",
            "Just a moment, I'm getting that for you.", "I'm checking that now, it will be ready shortly.",
            "It's on its way, I'm fetching it now.", "Give me a second, I'm looking into it.",
            "Let me see what I can find.", "Let me find that for you.", "I'll find out.",
            "I'm getting you the figures now.",
            # short lookup lines (the round-6 lines before a call among them), and the like
            "Sure, checking that now.", "One moment, let me look.", "Okay, looking into it.",
            "Let me take a quick look.", "I'm having a look now.", "Let me look at that.",
            # a wait asked for, with no lookup verb: nothing else would follow it either
            "Give me a second.", "On it, one moment.", "Working on it.", "Got it, give me a second.",
            "No problem, I'll have that for you shortly.", "Just a sec.", "Give me two seconds.", "Bear with me.",
            "I'm on it.", "One second, please.", "I'll have it ready for you.",
            # a promise beside an offer in another sentence
            "Let me check that. If you need more, just ask."]
# Small talk as the live runs heard it, offers, a clarifying question anywhere in the reply, and the
# everyday sense of the lookup verbs (goodbyes, "get this straight", "getting you loud and clear"):
# no promise.
NOT_PROMISES = ["Hello! I am doing well, thank you. How can I assist you today?",
                "I can help you with data on sales, revenue, margins, spend, purchases, prices, stock, formulary "
                "compliance, vendors, hospitals, products, and trends. How can I assist you further?",
                "You're welcome! Feel free to reach out anytime if you need more assistance.",
                "Looking forward to helping you.", "I can check sales, spend and compliance for any hospital.",
                "I can help with checking compliance.", "Happy to help with getting started.",
                "Sure, let me check: which month do you mean?", "Okay, I've stopped that.", "", "  ",
                "You're welcome! I'll see you next time.", "Goodbye! I'll see you later.",
                "Let me get this straight: you want KR's figures.",
                "Which month do you mean? Let me know and I'll check.",
                "Yes, I'm here. I'm getting you loud and clear.", "I'll get back to you on that.",
                "Getting started is easy: just ask me a question about compliance.",
                "Finding the right centre can be tricky, so please tell me which one.",
                "Let me see if I understand. You want KR.", "I'm getting a lot of questions today.",
                "Just checking in to see how you are.", "I'll check back later.",
                "I'll look forward to it.", "Take a look at the screen for the details.",
                "Let me look at the bigger picture with you: what matters most?",
                # a lookup tied to the user's own word or time is an offer
                "You're welcome! Just ask and I'll look it up.", "Happy to help anytime, I'll check whatever you need.",
                "No problem, I'll check it whenever you are ready.", "Let me see what I can do for you.",
                "If you tell me the month, I'll check.", "Let me know the month and I'll check it.",
                "Sorry, I didn't catch that. Please say it again and I'll check it.",
                "I'll look into it once you pick a hospital.", "When you're ready, I'll pull it up.",
                # the waiting words in another sense
                "Based on it, sales rose.", "It only takes one minute to set up.", "The second hospital led."]


@pytest.mark.parametrize("line", PROMISES)
def test_a_line_that_says_it_is_looking_the_question_up_promises_a_lookup(line):
    assert L.promises_lookup(line)


@pytest.mark.parametrize("line", NOT_PROMISES)
def test_small_talk_an_offer_or_a_clarifying_question_promises_no_lookup(line):
    assert not L.promises_lookup(line)


def test_before_call_leaves_the_bridges_own_reply_and_an_unknown_one_alone(gate):
    gate.open("r1", said="Compliance was ninety-eight percent.")
    assert gate.before_call("r1") == L.CLEARED and gate.before_call("nope") == L.CLEARED


def test_a_reply_that_calls_says_nothing_or_is_found_out_at_its_first_word(gate, clock):
    """A reply that calls is never cleared: one with no words has no audio to hold, and words or
    audio after its call (never recorded) are held until its words come, then muted whole."""
    gate.open("r1")
    assert gate.before_call("r1") == L.HELD and gate.reason("r1") is None   # nothing said: nothing to mute
    assert gate.ended("r1") == L.HELD and gate.tick() == []
    gate.open("r2")
    assert gate.before_call("r2") == L.HELD
    assert gate.feed("r2", "Okay") == L.FINDING and gate.reason("r2") == L.REASON_CALL   # words after the call too
    # the call, then audio before its transcript: held, never cleared, then muted as the words come
    gate.open("r3")
    gate.before_call("r3")
    assert gate.finish("r3") == L.HELD and not gate.cleared("r3")
    gate.holding("r3")
    clock.now += L.CALL_WAIT_S * 2
    assert gate.recheck("r3") == L.HELD and not gate.cleared("r3")
    assert gate.feed("r3", "Sure, checking that now.") == L.FINDING and gate.reason("r3") == L.REASON_CALL
    # and its words never coming: muted at the hold cap, none of it played
    gate.open("r4")
    gate.before_call("r4")
    gate.finish("r4")
    gate.holding("r4")
    clock.now += L.GATE_MAX_HOLD_S + 0.1
    assert gate.tick() == [("r4", L.FINDING)] and not gate.cleared("r4")


def test_a_clause_that_never_closes_is_found_out_after_the_hold_cap(gate, clock):
    gate.open("r1")
    assert gate.feed("r1", "Let me think about") == L.HELD
    clock.now += L.GATE_MAX_HOLD_S + 1
    assert gate.tick() == []                                            # no audio held yet: nothing to cap
    gate.holding("r1")                                                  # its first audio is held
    clock.now += L.GATE_MAX_HOLD_S - 0.1
    gate.holding("r1")                                                  # a later chunk does not restart it
    assert gate.tick() == []
    clock.now += 0.2
    assert gate.tick() == [("r1", L.FINDING)] and gate.reason("r1") == L.REASON_HOLD
    assert L.GATE_MAX_HOLD_S == 3.0


def test_a_line_already_heard_is_not_held_again_for_a_call(gate, clock):
    """A piece of a line's transcript after its first audio (never recorded: 0 of 29 flash-1
    replies) does not re-hold it for a call: that would stall it mid-word, and a call could only cut
    it. Nor is a promise in it muted then: the user has heard the line."""
    gate.open("r1")
    gate.feed("r1", "Sure, I can help with that. ")
    clock.now += L.CALL_WAIT_S
    assert gate.finish("r1") == L.CLEARED                               # its first audio plays
    clock.now += 0.1
    assert gate.feed("r1", "It covers sales and spend. ") == L.CLEARED  # not held again
    assert gate.call_wait_left("r1") is None
    assert gate.feed("r1", "Let me check that now.") == L.CLEARED       # heard: not muted as a promise now
    gate.open("r2")
    gate.feed("r2", "Hello there!")
    clock.now += L.CALL_WAIT_S
    assert gate.recheck("r2") == L.CLEARED                              # cleared before any audio: not heard yet
    assert gate.feed("r2", " Checking that now.") == L.HELD             # held for a call while no audio came


def test_a_promise_is_muted_only_when_a_lookup_follows_it(gate, clock):
    """The bridge makes the lookup a muted promise leaves (SpeechGate.open's lookup_follows): a
    promise nothing follows plays (the model asking the user to say a question again, a side
    remark while an analysis runs), rather than leave the user with nothing."""
    line = "Sorry, I missed that. Checking it again now."
    assert L.promises_lookup(line)
    gate.open("r1", lookup_follows=False)
    assert whole(gate, clock, "r1", line) == L.CLEARED and gate.reason("r1") is None
    gate.open("r2")
    assert whole(gate, clock, "r2", line) == L.FINDING and gate.reason("r2") == L.REASON_PROMISE
    gate.open("r3", lookup_follows=False)                               # a call still mutes it
    gate.feed("r3", line)
    assert gate.before_call("r3") == L.FINDING and gate.reason("r3") == L.REASON_CALL


def test_the_hold_cap_starts_again_after_the_reply_cleared(gate, clock):
    gate.open("r1")
    gate.feed("r1", "Sure")
    gate.holding("r1")
    clock.now += L.GATE_MAX_HOLD_S - 0.5
    assert gate.feed("r1", ".") == L.HELD                               # judged; a call may still follow
    clock.now += L.CALL_WAIT_S
    assert gate.recheck("r1") == L.CLEARED                              # its held audio is released
    assert gate.feed("r1", " Let me") == L.HELD
    gate.holding("r1")
    clock.now += 1.0
    assert gate.tick() == []                                            # 1 s since this clause's first held chunk


def test_an_unknown_or_closed_reply_is_never_held(gate):
    assert gate.feed("nope", "twelve ") == L.CLEARED and gate.cleared("nope")
    gate.open("r1")
    gate.close("r1")
    assert gate.cleared("r1") and gate.reason("r1") is None


# ---------- compare ----------
def test_compare_tells_exact_wording_and_figures_apart():
    given = "Spend was four point five six lakh rupees in March twenty twenty-five."
    assert L.compare(given + "  ", given).kind == L.EXACT
    wording = L.compare("Spending was four point five six lakh rupees in March twenty twenty-five.", given)
    assert wording.kind == L.WORDING
    digits = L.compare("Spend was 4.56 lakh rupees in March 2025.", given)
    assert digits.kind == L.WORDING                                     # the same figures, written in digits
    wrong = L.compare("Spend was four point six lakh rupees in March twenty twenty-five.", given)
    assert wrong == L.Comparison(L.FIGURES, 2, 2, 1)
