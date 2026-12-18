# tests/test_voice_summary.py — the spoken summary of an answer in a voice turn
# (app/ai/voice_summary.py): the analysis model writes it with figures, and from_analysis says it
# only when every figure is one the answer shows, exactly (voice_slots.slot_text and parse), within
# the limits, in plain sentences; the reason each failure gives, which summaries are written once
# more (empty or over a limit) and when the corrected one is better, the first-sentence rescue, the live
# answer shapes of 2026-11-28 and 2026-11-29, the live summaries of 2026-12-01 (each said; what a
# figure is said with is not matched: the user's decision), and that the log never holds the
# summary, the answer, a slot id, a figure or a name. Pure code: no model, no network. Names and
# figures are made up, except the live summaries of 2026-12-01, which are hospital aggregates; real
# hospital names (HCG KR Bangalore is HC05, HCG DR HC06) appear with made-up figures otherwise.
from __future__ import annotations

import logging
import re
import time

import pytest

from app.ai import orchestrator
from app.ai import speech as S
from app.ai import voice_slots as V
from app.ai import voice_summary as VS

# The read of the largest answer here (slots and reading, from cold) must stay under this: a
# generous bound that catches accidental quadratic work, not a benchmark.
READ_TEST_LIMIT_S = 0.5

Q = "What was formulary compliance at HCG KR in August?"
# A long checked answer (a table), so the code reading would cut it. Its slots: P1 Aug-26, F1
# 98.42%, F2 ₹300.21 Cr, F3 1.2 pp, F4 ₹43.69 L, F5 3 (hospitals), F6 98.42% (table), F7 97.10%.
MAIN = ("Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.42%, with ₹300.21 Cr spent on "
        "formulary drugs. Out-of-formulary spend rose 1.2 pp to ₹43.69 L across 3 hospitals.\n\n"
        "| Hospital | Compliance |\n|---|---|\n| KR | 98.42% |\n| HC06 | 97.10% |")
# The whole answer in three figures (orchestrator.VOICE_MAX_FIGURES): it passes every check, the
# soft ones too.
WHOLE = "Out-of-formulary spend rose {F3} to {F4}, and formulary compliance at HCG KR, Bangalore in {P1} was {F1}."

WHOLE_SAID = ("Out-of-formulary spend rose one point two percentage points to forty-three point six nine lakh "
              "rupees, and formulary compliance at H C G K R, Bangalore in August "
              "twenty twenty-six was ninety-eight point four two percent.")
# Only the answer's opening statement: it passes every hard check, and the soft one says it is the
# top line again (top_line).
TOP = "Formulary compliance at HCG KR, Bangalore in {P1} was {F1}, with {F2} spent on formulary drugs."

TOP_SAID = ("Formulary compliance at H C G K R, Bangalore in August twenty twenty-six was ninety-eight point four "
            "two percent, with three hundred point two one crore rupees spent on formulary drugs.")

# Text that must never reach a log line.
SECRETS = ("formulary compliance", "HCG KR", "Bangalore", "98.42", "ninety-eight", "300.21", "43.69",
           "What was", "{F", "{P", "rupees")


def assert_clean(text):
    for secret in SECRETS:
        assert secret not in text, secret
    assert not re.search(r"\b[FPN]\d+\b", text), "a slot id"


def check(reply, answer=MAIN):
    return VS.check(reply, answer)


# The limits the live shapes of 2026-11-28 and 2026-11-29 (below) were written to: up to four
# figures in up to fifty words. The checks those tests exercise (the slots, the rescue) do not
# depend on the limits, so they run under these; the spoken summary's own limits
# (orchestrator.VOICE_*) are tested under the real ones, the live shapes included
# (test_each_live_shape_under_the_spoken_limits).
WIDE_LIMITS = {"MAX_SUMMARY_WORDS": 50, "MAX_SUMMARY_FIGURES": 4, "MAX_SUMMARY_SPOKEN_WORDS": 70}


@pytest.fixture()
def wide_limits(monkeypatch):
    for name, value in WIDE_LIMITS.items():
        monkeypatch.setattr(VS, name, value)


# =============================================================================================
# from_analysis: the summary the analysis model wrote, in figures
# =============================================================================================
# WHOLE as the analysis model writes it: the answer's own figure text.
WRITTEN = ("Out-of-formulary spend rose 1.2 pp to ₹43.69 L, and formulary compliance at HCG KR, Bangalore in "
           "Aug-26 was 98.42%.")


def test_a_written_summary_with_the_answers_own_figures_is_said_from_the_answers_text():
    assert VS.from_analysis(WRITTEN, MAIN) == WHOLE_SAID


def test_each_figure_becomes_the_answers_slot_and_a_figure_it_does_not_write_is_counted():
    slotted = V.slot_answer(MAIN)
    assert V.slot_text(WRITTEN, slotted) == (WHOLE, 0)
    assert V.slot_text("Compliance was 98.4% in Aug-26.", slotted) == ("Compliance was 98.4% in {P1}.", 1)
    # a written slot id is no slot: its braces become brackets
    assert V.slot_text("Compliance was {F1}.", slotted) == ("Compliance was (F1).", 0)


@pytest.mark.parametrize("written, reason", [
    ("Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.4%.", "not_in_answer"),      # rounded
    ("Formulary compliance at HCG KR, Bangalore in Aug-26 was 99.42%.", "not_in_answer"),     # not the answer's
    ("Out-of-formulary spend was ₹4.37 Cr across 3 hospitals.", "not_in_answer"),             # another scale
    ("Formulary compliance at HCG KR, Bangalore in Aug-26 was {F1}.", "malformed_slot"),       # a slot of its own
    (None, "empty"), ("   ", "empty"), (42, "empty"),
    ("x" * (VS.MAX_WRITTEN_SUMMARY_CHARS + 1), "too_long_written"),
])
def test_a_summary_with_a_figure_the_answer_does_not_write_is_never_said(written, reason, caplog):
    with caplog.at_level(logging.INFO, logger=VS.__name__):
        assert VS.from_analysis(written, MAIN) is None
    assert f"outcome=fallback reason={reason} " in caplog.text


@pytest.mark.parametrize("written, reason", [
    ("Out-of-formulary spend rose 1.2 pp to ₹43.69 L across 3 hospitals, and formulary compliance at HCG KR, "
     "Bangalore in Aug-26 was 98.42%, with ₹300.21 Cr on formulary drugs and 97.10% at HC06.", "too_many_figures"),
    (" ".join(["Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.42%"] * 6) + ".", "too_long"),
    ("Formulary compliance at HCG KR, Bangalore was 98.42% in Aug-26, as you can see on the screen.", "style"),
    ("Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.42%, nearly doubled.", "free_number"),
])
def test_a_summary_failing_a_check_is_never_said(written, reason, caplog):
    with caplog.at_level(logging.INFO, logger=VS.__name__):
        assert VS.from_analysis(written, MAIN) is None
    assert f"reason={reason} " in caplog.text


# The spoken summary's limits as the analysis model meets them: about VOICE_TARGET_WORDS words and
# at most VOICE_MAX_FIGURES figures. A fourth figure is never said: the summary falls back to the
# code reading, or, when it is in a second sentence, its first sentence is said alone.
@pytest.mark.parametrize("written, said, reason", [
    (WRITTEN, WHOLE_SAID, "ok"),                                                     # three figures, 19 words
    (WRITTEN[:-1] + ", with ₹300.21 Cr spent on formulary drugs.", None, "too_many_figures"),
    (WRITTEN + " Formulary drugs took ₹300.21 Cr.", WHOLE_SAID, "too_many_figures"),  # said: its first sentence
    ("Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.42%, with ₹300.21 Cr spent on formulary drugs, "
     "and out-of-formulary spend rose 1.2 pp to ₹43.69 L.", None, "too_many_figures"),
])
def test_a_summary_of_three_figures_is_said_and_a_fourth_figure_never_is(written, said, reason, caplog):
    with caplog.at_level(logging.INFO, logger=VS.__name__):
        assert VS.from_analysis(written, MAIN) == said
    assert f"reason={reason} " in caplog.text
    assert len(WRITTEN.split()) <= orchestrator.VOICE_TARGET_WORDS


def test_a_two_sentence_summary_with_a_bad_second_sentence_says_its_first():
    written = WRITTEN + " HC06 had formulary compliance of 98.42%."
    assert VS.from_analysis(written, MAIN) == WHOLE_SAID


def test_two_slots_of_one_value_are_said_in_the_order_written():
    answer = "In Aug-26, HCG Jaipur spent ₹5.20 L and HCG Indore spent ₹5.20 L on out-of-formulary drugs."
    slotted = V.slot_answer(answer)
    written = "In Aug-26, HCG Jaipur spent ₹5.20 L and HCG Indore spent ₹5.20 L on out-of-formulary drugs."
    assert V.slot_text(written, slotted)[0] == ("In {P1}, HCG Jaipur spent {F1} and HCG Indore spent {F2} on "
                                                "out-of-formulary drugs.")
    assert VS.from_analysis(written, answer) is not None


def test_the_log_holds_no_summary_answer_figure_or_name(caplog):
    with caplog.at_level(logging.DEBUG):
        VS.from_analysis(WRITTEN, MAIN)
        VS.from_analysis("Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.4%.", MAIN)
        VS.from_analysis(WRITTEN + " HC06 had formulary compliance of 98.42%.", MAIN)
    assert "voice.summary outcome=spoken reason=ok figures=3 words=" in caplog.text
    assert "outcome=fallback reason=not_in_answer figures=1 words=0" in caplog.text
    assert "outcome=first_sentence reason=" in caplog.text
    assert_clean(caplog.text)


# ---------- the corrected retry (orchestrator._voice_summary) ----------
# Each breaks a limit or is empty: written once more. The rescue does not stop it (its first
# sentence could be said alone).
FOUR_FIGURES = WRITTEN[:-1] + ", with ₹300.21 Cr spent on formulary drugs."
RESCUABLE = WRITTEN + " Formulary drugs took ₹300.21 Cr."


@pytest.mark.parametrize("written, reason", [
    (None, "empty"), ("  ", "empty"), (42, "empty"),
    ("x" * (VS.MAX_WRITTEN_SUMMARY_CHARS + 1), "too_long_written"),
    (" ".join(["Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.42%"] * 6) + ".", "too_long"),
    (FOUR_FIGURES, "too_many_figures"),
    (RESCUABLE, "too_many_figures"),
])
def test_an_empty_summary_or_one_over_a_limit_is_written_again(written, reason, caplog):
    with caplog.at_level(logging.DEBUG):
        assert VS.retry_reason(written, MAIN) == reason
    assert reason in VS.RETRY_PROBLEMS and "voice.summary" not in caplog.text      # no log: nothing said yet


@pytest.mark.parametrize("written", [
    WRITTEN,                                                                            # said whole
    TOP.replace("{P1}", "Aug-26").replace("{F1}", "98.42%").replace("{F2}", "₹300.21 Cr"),   # soft: said whole
    "Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.4%.",                  # not_in_answer
    "Formulary compliance at HCG KR, Bangalore was 98.42% in Aug-26, as you can see on the screen.",   # style
])
def test_a_summary_that_is_said_or_fails_another_check_is_not_written_again(written):
    assert VS.retry_reason(written, MAIN) is None


def test_the_too_long_spoken_limit_is_written_again(monkeypatch):
    monkeypatch.setattr(VS, "MAX_SUMMARY_SPOKEN_WORDS", 20)
    assert VS.retry_reason(WRITTEN, MAIN) == "too_long_spoken" and "too_long_spoken" in VS.RETRY_PROBLEMS


def test_what_the_writer_is_told_names_the_limit_and_every_limit_again():
    assert set(VS.RETRY_PROBLEMS) == {"empty", "too_long_written", "too_long", "too_many_figures", "too_long_spoken"}
    assert "more than 3 figures" in VS.RETRY_PROBLEMS["too_many_figures"]
    assert "longer than 35 words or 2 sentences" in VS.RETRY_PROBLEMS["too_long"]
    assert "past 50 words" in VS.RETRY_PROBLEMS["too_long_spoken"]
    every = "Write at most 2 sentences, about 25 words (never more than 35) and at most 3 figures: count them."
    assert all(problem.endswith(" " + every) for problem in VS.RETRY_PROBLEMS.values())


@pytest.mark.parametrize("retried, written, better", [
    (WRITTEN, FOUR_FIGURES, True),             # said whole beats nothing
    (WRITTEN, RESCUABLE, True),                # said whole beats its first sentence
    (WRITTEN, None, True),
    (RESCUABLE, FOUR_FIGURES, True),           # its first sentence beats nothing
    (RESCUABLE, RESCUABLE, False),             # no better: the first stays
    (FOUR_FIGURES, RESCUABLE, False),          # worse
    (None, FOUR_FIGURES, False),
    ("Formulary compliance at HCG KR, Bangalore in Aug-26 was 98.4%.", None, False),   # a rounded figure is nothing
])
def test_the_corrected_summary_is_taken_only_when_what_is_said_for_it_is_better(retried, written, better):
    assert VS.better(retried, written, MAIN) is better


def test_the_limits_are_the_analysis_models():
    assert (VS.MAX_SUMMARY_SENTENCES, VS.MAX_SUMMARY_WORDS, VS.MAX_SUMMARY_FIGURES) == \
        (orchestrator.VOICE_MAX_SENTENCES, orchestrator.VOICE_MAX_WORDS, orchestrator.VOICE_MAX_FIGURES) == (2, 35, 3)
    assert orchestrator.VOICE_TARGET_WORDS == 25 < VS.MAX_SUMMARY_WORDS
    assert VS.MAX_SUMMARY_SPOKEN_WORDS == 50 == VS.MAX_SUMMARY_WORDS + VS.MAX_SUMMARY_FIGURES * VS.SPOKEN_WORDS_PER_FIGURE


# =============================================================================================
# The checks
# =============================================================================================
def test_a_whole_reply_is_said_with_each_slot_in_the_answers_figure_words():
    said, reason = check("  " + WHOLE[:-1] + "  ")
    assert reason == "ok" and said == WHOLE_SAID
    assert not S._UNSPEAKABLE.search(said) and said.endswith(".")
    slotted = V.slot_answer(MAIN)
    for slot_id in ("F3", "F4", "P1", "F1"):
        assert slotted.slot(slot_id).said in said


# ---------- C. limits, format and style ----------
@pytest.mark.parametrize("reply, reason", [
    ("Compliance was {F1}.\nSpend rose {F3}.", "format"),
    ("- Compliance was {F1}.", "format"),
    ("Compliance was {F1}, **high**.", "format"),
    ('Compliance was "high" at {F1}.', "format"),
    ("Compliance was **{F1}**.", "malformed_slot"),             # what touches a slot is read first
    ("Compliance was {F1} ✅.", "format"),
    ("Sure, compliance was {F1}.", "style"),
    ("Compliance was {F1}. Want more?", "style"),
    ("Compliance was {F1}, as you can see in the table.", "style"),
    ("Compliance was {F1}. Let me know if you need more.", "style"),
    ("Compliance was {F1}. Spend rose {F3}. It was {F4}.", "too_long"),
])
def test_a_reply_that_is_not_two_plain_sentences_is_not_said(reply, reason):
    assert check(reply) == (None, reason)


SO_FAR = ("So far this financial year (Apr–Aug 2026), out-of-formulary spend at HCG KR Bangalore was ₹71.20 L. The "
          "highest month was Aug 2026 at ₹16.39 L and the lowest was Apr 2026 at ₹12.10 L.")


def test_a_leading_so_is_filler_but_so_far_is_a_window():
    reply = ("So far this financial year ({P1}), out-of-formulary spend at HCG KR Bangalore was {F1}, with {P2} the "
             "highest month at {F2}.")
    assert check(reply, SO_FAR)[1] == "ok"
    assert check("So, compliance was {F1}.") == (None, "style")


def test_the_written_word_cap_passes_and_one_word_more_is_too_long():
    assert check(" ".join(["compliance"] * VS.MAX_SUMMARY_WORDS))[1] == "ok"
    assert check(" ".join(["compliance"] * (VS.MAX_SUMMARY_WORDS + 1))) == (None, "too_long")
    # the words are counted as said for the ear: a slot of two words counts two
    assert check("the " * (VS.MAX_SUMMARY_WORDS - 2) + "{F4}")[1] == "ok"
    assert check("the " * (VS.MAX_SUMMARY_WORDS - 1) + "{F4}") == (None, "too_long")


def test_at_most_three_f_slots_and_p_and_n_slots_do_not_count():
    three = "Compliance in {P1} was {F1}, spend {F2}, a change of {F3}."
    assert check(three)[1] != "too_many_figures"
    assert check("Compliance in {P1} was {F1}, spend {F2}, a change of {F3} to {F4}.") == (None, "too_many_figures")
    # one slot said twice is one figure
    assert VS._judge("Compliance was {F1}, and {F1} in {P1}.", MAIN).figures == 1


def test_a_reply_too_long_to_say_is_too_long_spoken():
    answer = ("Spend was ₹1,23,45,678.91 in Aug-26, ₹2,34,56,789.12 in Sep-26, ₹3,45,67,891.23 in Oct-26 and "
              "₹4,56,78,912.34 in Nov-26.\n\n| a | b |\n|---|---|\n| x | y |")
    reply = "Spend was {F1} in {P1}, {F2} in {P2} and {F3} in {P3}."
    rendered = V.render(V.parse(reply, V.slot_answer(answer)), V.slot_answer(answer), answer)
    assert rendered.ear_words <= VS.MAX_SUMMARY_WORDS < VS.MAX_SUMMARY_SPOKEN_WORDS < len(rendered.spoken.split())
    assert check(reply, answer) == (None, "too_long_spoken")


def test_a_slot_that_cannot_be_read_aloud_is_never_said():
    answer = "Support runs 24/7, and spend was ₹5 L in Aug-26.\n\n| a | b |\n|---|---|\n| x | y |"
    assert check("Support runs {F1}.", answer) == (None, "figures")


# ---------- G. a multiple is a number ----------
def test_a_multiple_is_a_number_unless_the_answer_writes_that_word():
    answer = ("In Aug-26, out-of-formulary spend at HCG KR, Bangalore doubled to ₹43.69 L.\n\n"
              "| a | b |\n|---|---|\n| x | y |")
    assert check("In {P1}, out-of-formulary spend at HCG KR, Bangalore doubled to {F1}.", answer)[1] == "ok"
    assert check("In {P1}, compliance at HCG KR, Bangalore was {F1}, twice as high.", MAIN) == \
        (None, "free_number")


# ---------- the soft checks ----------
def test_a_reply_that_only_says_the_top_line_or_too_few_figures_is_soft():
    assert VS.review(TOP, MAIN) == (TOP_SAID, "top_line", VS.SOFT)
    assert VS.review("Formulary compliance at HCG KR, Bangalore in {P1} was {F1}.", MAIN)[1:] == \
        ("thin", VS.SOFT)
    assert check(TOP) == (TOP_SAID, "ok")                         # check() reads the hard checks only
    assert VS.review(WHOLE, MAIN)[1:] == ("ok", VS.SPOKEN)
    assert (VS.MIN_SUMMARY_FIGURES, VS.TOP_LINE_MIN_LATER_FIGURES) == (2, 2)


# ---------- the first-sentence rescue ----------
# WHOLE passes every check, the soft ones too; each tail below is a second sentence.
SECOND_TOO_MANY = " Formulary drugs took {F2}."                    # a fourth F slot: too_many_figures


@pytest.mark.parametrize("tail, reason", [(SECOND_TOO_MANY, "too_many_figures"),
                                          (" Want the breakdown?", "style"),
                                          (" It was 98.4% in all.", "free_number")])
def test_a_two_sentence_reply_failing_only_in_its_second_sentence_says_its_first(tail, reason):
    reply = WHOLE + tail
    assert VS.review(reply, MAIN) == (WHOLE_SAID, reason, VS.FIRST_SENTENCE)
    assert VS._judged(reply, MAIN).figures == 3
    assert check(reply) == (None, reason)                          # check() judges the whole only


@pytest.mark.parametrize("reply, reason", [
    (WHOLE + " However, formulary drugs took {F2}.", "too_many_figures"),     # the dropped sentence qualifies
    (WHOLE + " Formulary drugs took {F2}, excluding returns.", "too_many_figures"),
    ("Formulary compliance at HCG KR, Bangalore was reported for {P1}. It was {F1}, with {F2}, {F3}, {F4} and {F5} "
     "hospitals.", "too_many_figures"),                                       # no F slot in the first sentence
    ("HC06 had formulary compliance of {F1} in {P1}, five points up. Spend rose {F3} to {F4}.",
     "free_number"),                                                          # the first sentence is at fault
    (TOP + " Spend rose {F3} to {F4} across {F5} hospitals.", "too_many_figures"),   # alone it is the top line
    (WHOLE + "\nFormulary drugs took {F2}.", "format"),                       # not plain sentences
    (WHOLE + " Formulary drugs took {F2}. Spend was {F7}.", "too_long"),      # three sentences
])
def test_the_first_sentence_is_not_said_alone_unless_every_condition_holds(reply, reason):
    assert VS.review(reply, MAIN) == (None, reason, VS.FALLBACK)


def test_two_sentences_are_split_as_the_filled_reply_is_and_kept_as_written():
    assert VS._two_sentences("Spend was {F1}. {F2} of it was oncology.") == ("Spend was {F1}.",
                                                                             "{F2} of it was oncology.")
    assert VS._two_sentences("Spend was {F1}.  It rose {F2}!") == ("Spend was {F1}.", "It rose {F2}!")
    assert VS._two_sentences("Spend was {F1} vs. {F2} in {P1}.") is None
    assert VS._two_sentences("One. Two. Three.") is None


# ---------- reading the answer: once for every check, and quickly ----------
def test_the_answer_is_slotted_once_for_every_review():
    V.slot_answer.cache_clear()
    VS.review(WHOLE, MAIN)
    VS.review(TOP, MAIN)
    assert V.slot_answer.cache_info().misses == 1 and V.slot_answer.cache_info().hits >= 1


def test_the_slots_of_the_largest_answer_are_quick():
    largest = max(ALL_ANSWERS, key=len)
    V.slot_answer.cache_clear()
    started = time.perf_counter()
    V.slot_answer(largest)
    assert time.perf_counter() - started < READ_TEST_LIMIT_S


# =============================================================================================
# L. The live answer shapes (rebuilt with made-up figures and products)
# =============================================================================================
# 2026-11-29 (samples5): (a) one value with its costs and an offer; (b) a top-5 list with the
# hospital's total and an offer; (c) a three-month trend with a total and an average; (d) the same
# for another hospital; (e) the lowest hospital, "This hospital also had ..."; (f) one value with
# its share of the total drug cost.
L3_A_Q = "What was formulary compliance at HCG KR Bangalore in August 2026?"

L3_A = ("Formulary compliance at HCG KR, Bangalore in Aug-26 was **97.35%**, calculated using HCG's pooled method.\n\n"
        "This means that 97.35% of the drug cost was spent on formulary items. The out-of-formulary drug cost was "
        "₹14.20 L, out of a total drug cost of ₹5.36 Cr.\n\n"
        "| Metric | Value |\n|---|---|\n| Compliance | 97.35% |\n| Out-of-formulary cost | ₹14.20 L |"
        "\n\nWould you like to see the breakdown by brand, or see the trend over Jun–Aug 2026?")

L3_B_Q = "Top 5 out-of-formulary brands by margin missed in Aug-26"

L3_B = ("In Aug-26, the top 5 out-of-formulary brands by margin missed at HCG KR, Bangalore were:\n\n"
        "1. **ZAVIEDGE 2GM/0.5MG INJ VIAL**: ₹4.87 L margin missed, 61.20% of potential margin, suggested alternative: "
        "XAVITAZ 2GM INJ VIAL.\n"
        "2. **BETAREL 80MG INJ VIAL**: ₹2.41 L margin missed, 52.30% of potential margin, suggested alternative: "
        "DELTAREL 80MG INJ VIAL.\n"
        "3. **CORTEXIN 400MG INJ VIAL**: ₹2.12 L margin missed, 47.75% of potential margin, suggested alternative: "
        "EPSICORT 400MG INJ VIAL.\n"
        "4. **DURAFEN 100MG TAB**: ₹1.33 L margin missed, 39.00% of potential margin, suggested alternative: "
        "FENOGEN 100MG TAB.\n"
        "5. **LIPOCORE 40MG TAB**: ₹0.98 L margin missed, 35.10% of potential margin, suggested alternative: "
        "LIPOGEN 40MG TAB.\n\n"
        "Overall, the total margin missed at HCG KR, Bangalore was ₹28.64 L, which represents 29.85% of the "
        "potential margin.\n\n"
        "Would you like to explore this further by vendor, or see the trend over Jun–Aug 2026?")

L3_C_Q = "How has out-of-formulary spend trended over the last six months?"

L3_C = ("Over the last three months (Jun–Aug 2026), out-of-formulary spend at HCG KR, Bangalore has shown an "
        "increasing trend:\n\n"
        "- **Jun 2026**: ₹10.35 L (compliance: 98.01%)\n"
        "- **Jul 2026**: ₹9.69 L (compliance: 98.12%)\n"
        "- **Aug 2026**: ₹16.39 L (compliance: 97.35%)\n\n"
        "The total out-of-formulary spend over this period was ₹36.43 L, averaging ₹12.14 L a month.\n\n"
        "| Month | Spend |\n|---|---|\n| Jun 2026 | ₹10.35 L |\n| Jul 2026 | ₹9.69 L |\n| Aug 2026 | ₹16.39 L |")

L3_D_Q = "And for HCG DR?"

L3_D = ("At HCG DR, Bangalore, out-of-formulary spend has trended as follows over the last three months "
        "(Jun–Aug 2026):\n\n"
        "- **Jun 2026**: ₹1.64 L (compliance: 98.61%)\n"
        "- **Jul 2026**: ₹1.92 L (compliance: 98.40%)\n"
        "- **Aug 2026**: ₹2.25 L (compliance: 98.15%)\n\n"
        "The total out-of-formulary spend over this period was ₹5.81 L.\n\n"
        "| Month | Spend |\n|---|---|\n| Jun 2026 | ₹1.64 L |\n| Jul 2026 | ₹1.92 L |\n| Aug 2026 | ₹2.25 L |")

L3_E_Q = "Which hospital had the lowest formulary compliance in August 2026?"

L3_E = ("In Aug-26, the hospital with the lowest formulary compliance was HCG Hospitals, Bhavnagar (hospital code "
        "HC22), with a compliance rate of 77.00%.\n\n"
        "This hospital also had an out-of-formulary drug cost of ₹19.06 L.\n\n"
        "| Hospital | Compliance | Out-of-formulary cost |\n|---|---|---|\n"
        "| HCG Hospitals, Bhavnagar | 77.00% | ₹19.06 L |\n| HCG Ranchi | 81.30% | ₹12.74 L |\n"
        "| HCG Indore | 83.45% | ₹7.10 L |\n\n"
        "Would you like to explore the reasons behind the low compliance?")

L3_F_Q = "What was the out-of-formulary spend at HCG KR Bangalore in August 2026?"

L3_F = ("In Aug-26, HCG KR, Bangalore had an out-of-formulary drug cost of ₹16.39 L, which accounted for 1.58% of its "
        "total drug cost of ₹10.61 Cr.\n\nFormulary compliance was 98.42% in the same month.\n\n"
        "| Metric | Value |\n|---|---|\n| Out-of-formulary cost | ₹16.39 L |\n| Total drug cost | ₹10.61 Cr |")
# What the model would write, in slot form: the whole answer in about 35 words.
L3 = {
    "a": ("In {P1}, formulary compliance at HCG KR, Bangalore was {F1}, with an out-of-formulary drug cost of {F3} "
          "out of a total drug cost of {F4}.", L3_A_Q, L3_A),
    "b": ("In {P1}, the top {N1} out-of-formulary brands by margin missed at HCG KR, Bangalore were led by "
          "ZAVIEDGE 2GM/0.5MG INJ VIAL at {F1}, followed by BETAREL 80MG INJ VIAL at {F3}. Overall, the total margin "
          "missed was {F11}.", L3_B_Q, L3_B),
    "c": ("Over the last {P1} months ({P2}), out-of-formulary spend at HCG KR, Bangalore increased from {F1} in {P3} "
          "to {F5} in {P5}, with a total of {F7}.", L3_C_Q, L3_C),
    "d": ("At HCG DR, Bangalore, out-of-formulary spend rose from {F1} in {P3} to {F5} in {P5} over the last {P1} "
          "months, with a total of {F7}, while compliance was {F6} in {P5}.", L3_D_Q, L3_D),
    "e": ("In {P1}, HCG Hospitals, Bhavnagar had the lowest formulary compliance at {F1}, and this hospital also "
          "had an out-of-formulary drug cost of {F2}.", L3_E_Q, L3_E),
    "f": ("In {P1}, HCG KR, Bangalore had an out-of-formulary drug cost of {F1}, which was {F2} of its total drug "
          "cost of {F3}, with formulary compliance of {F4}.", L3_F_Q, L3_F),
}

# 2026-11-28 (samples4), as rebuilt then with other hospitals.
LIVE2_A_Q = "What was formulary compliance at HCG Ongole in July 2026?"

LIVE2_A = ("In Jul-26, formulary compliance at HCG Ongole was **96.84%**.\n\n"
           "This means that 96.84% of the drug cost was spent on formulary items, with only ₹7.42 L spent on "
           "out-of-formulary drugs out of a total drug cost of ₹2.35 Cr.\n\n"
           "Oncology compliance was even higher at **98.10%**, while non-oncology compliance stood at **93.60%**.")

LIVE2_B_Q = "Top 5 out-of-formulary brands by margin missed in Jul-26"

LIVE2_B = ("In Jul-26, the top 5 out-of-formulary brands by margin missed were:\n\n"
           "1. **ALPHAMAB 2GM/0.5MG INJ VIAL**: ₹4.87 L missed (61.20% of potential margin), suggested alternative: "
           "GAMMAZOL 1GM INJ VIAL.\n"
           "2. **BETAREL 80MG INJ VIAL**: ₹2.41 L missed (52.30%), suggested alternative: DELTAREL 80MG INJ VIAL.\n"
           "3. **CORTEXIN 400MG INJ VIAL**: ₹2.12 L missed (47.75%), suggested alternative: EPSICORT 400MG INJ VIAL.\n"
           "4. **DURAFEN 100MG TAB**: ₹1.33 L missed (39.00%), suggested alternative: FENOGEN 100MG TAB.\n"
           "5. **LIPOCORE 40MG TAB**: ₹0.98 L missed (35.10%), suggested alternative: LIPOGEN 40MG TAB.\n\n"
           "Across all hospitals, the total margin missed was ₹28.64 L, which represents 29.85% of the potential "
           "margin.\n\nWould you like to explore this further by hospital or vendor?")

LIVE2_C_Q = "How has out-of-formulary spend trended over the last six months?"

LIVE2_C = ("Over the last three months (May–Jul 2026), out-of-formulary spend has shown a slight upward trend:\n\n"
           "- **May 2026**: ₹64.20 L (compliance: 97.40%)\n"
           "- **Jun 2026**: ₹71.85 L (compliance: 97.15%)\n"
           "- **Jul 2026**: ₹80.31 L (compliance: 96.92%)\n\n"
           "While formulary compliance remains high, the out-of-formulary spend has increased by 25.1% from May to "
           "July, reaching ₹80.31 L in July.\n\nThis suggests a growing reliance on non-formulary items.")

LIVE2_D_Q = "And for HCG Vizag?"

LIVE2_D = ("At HCG Vizag, formulary compliance has remained consistently high over the last three months "
           "(May–Jul 2026):\n\n"
           "- **May 2026**: 97.84% compliance, ₹2.15 L spent on out-of-formulary drugs.\n"
           "- **Jun 2026**: 98.06% compliance, ₹1.92 L spent on out-of-formulary drugs.\n"
           "- **Jul 2026**: 98.47% compliance, ₹1.48 L spent on out-of-formulary drugs.\n\n"
           "The compliance percentage has improved slightly over the months, with July showing the highest "
           "compliance rate.")

LIVE2_E_Q = "Which hospital had the lowest formulary compliance in July 2026?"

LIVE2_E = ("In Jul-26, the hospital with the lowest formulary compliance was HCG Ranchi (HC17), with a compliance rate "
           "of 81.30% and an out-of-formulary drug cost of ₹12.74 L.\n\n"
           "This indicates significant room for improvement in adhering to the formulary guidelines at this site.\n\n"
           "Other hospitals with similarly low compliance include HCG Indore (83.45%) and HCG Jaipur (84.10%).\n\n"
           "Would you like to explore the reasons behind the low compliance?")

LIVE2 = {
    "a": ("In {P1}, formulary compliance at HCG Ongole was {F1}, with an out-of-formulary drug cost of {F3}.",
          LIVE2_A_Q, LIVE2_A),
    "a-second": ("In {P1}, formulary compliance at HCG Ongole was {F1}, with {F3} spent on out-of-formulary drugs "
                 "out of a total drug cost of {F4}.", LIVE2_A_Q, LIVE2_A),
    "b": ("In {P1}, the top {N1} out-of-formulary brands by margin missed were ALPHAMAB 2GM/0.5MG INJ VIAL at {F1}, "
          "with GAMMAZOL 1GM INJ VIAL as the suggested alternative, and BETAREL 80MG INJ VIAL at {F3}, with DELTAREL "
          "80MG INJ VIAL as the suggested alternative. Across all hospitals, the total margin missed was {F11}.",
          LIVE2_B_Q, LIVE2_B),
    "c": ("Over the last {P1} months ({P2}), out-of-formulary spend increased from {F1} in {P3} to {F5} in {P5}, with "
          "an increase of {F7}, while compliance was {F6} in July.", LIVE2_C_Q, LIVE2_C),
    "d": ("At HCG Vizag, formulary compliance was {F1} in {P3} and {F5} in {P5}, while out-of-formulary drug spending "
          "was {F2} in {P3} and {F6} in {P5}.", LIVE2_D_Q, LIVE2_D),
    "e": ("In {P1}, the hospital with the lowest formulary compliance was HCG Ranchi (HC17), with a compliance rate "
          "of {F1} and an out-of-formulary drug cost of {F2}. Other hospitals with low compliance include HCG Indore "
          "at {F3} and HCG Jaipur at {F4}.", LIVE2_E_Q, LIVE2_E),
}

SHAPES = {**{f"29-{k}": v for k, v in L3.items()}, **{f"28-{k}": v for k, v in LIVE2.items()}}

ALL_ANSWERS = sorted({answer for _reply, _question, answer in SHAPES.values()} | {MAIN, SO_FAR})


@pytest.mark.usefixtures("wide_limits")
@pytest.mark.parametrize("name", list(SHAPES))
def test_each_live_shape_is_spoken_whole_with_the_answers_own_figure_words(name):
    reply, _question, answer = SHAPES[name]
    assert S.needs_summary(answer)
    slotted = V.slot_answer(answer)
    spoken = V.render(V.parse(reply, slotted), slotted, answer).spoken
    assert VS.review(reply, answer) == (spoken, "ok", VS.SPOKEN)
    for use in V.parse(reply, slotted).uses:
        assert slotted.slot(use.id).said in spoken
    assert S.speakable(spoken, answer)
    assert len(spoken.split()) <= VS.MAX_SUMMARY_SPOKEN_WORDS


# Under the spoken summary's own limits: each live shape (written to the earlier four figures and
# fifty words) is said whole only within three figures, MAX_SUMMARY_WORDS words for the ear and
# MAX_SUMMARY_SPOKEN_WORDS spoken; a longer one is said as its first sentence when that alone
# passes (the rescue), else not at all (the answer's first statement is said instead).
LIVE_SHAPES_UNDER_THE_LIMITS = {
    "29-a": ("ok", VS.SPOKEN), "29-b": ("too_long_spoken", VS.FIRST_SENTENCE), "29-c": ("too_long_spoken", VS.FALLBACK),
    "29-d": ("too_long", VS.FALLBACK), "29-e": ("ok", VS.SPOKEN), "29-f": ("too_many_figures", VS.FALLBACK),
    "28-a": ("ok", VS.SPOKEN), "28-a-second": ("ok", VS.SPOKEN), "28-b": ("too_long", VS.FIRST_SENTENCE),
    "28-c": ("too_many_figures", VS.FALLBACK), "28-d": ("too_many_figures", VS.FALLBACK),
    "28-e": ("too_long", VS.FALLBACK),
}


@pytest.mark.parametrize("name", list(SHAPES))
def test_each_live_shape_under_the_spoken_limits(name):
    reply, _question, answer = SHAPES[name]
    verdict = VS.review(reply, answer)
    assert (verdict.reason, verdict.outcome) == LIVE_SHAPES_UNDER_THE_LIMITS[name]
    if verdict.spoken is not None:
        assert len(verdict.spoken.split()) <= VS.MAX_SUMMARY_SPOKEN_WORDS
        used = {u.id for u in V.parse(verdict.spoken, V.slot_answer(answer)).uses}
        assert len({i for i in used if i.startswith(V.FIGURE)}) <= VS.MAX_SUMMARY_FIGURES


@pytest.mark.parametrize("answer", ALL_ANSWERS)
def test_the_slot_invariants_hold_for_every_live_shape(answer):
    from tests.test_voice_slots import assert_invariants
    assert_invariants(answer)


# =============================================================================================
# Exact numbers only (the user's decision of 2026-12-01)
# =============================================================================================
# What a figure is said with (the hospital, the item, the measure) is not matched against the
# answer: a summary is said when every figure in it is one the answer shows, exactly.
@pytest.mark.usefixtures("wide_limits")
def test_a_figure_of_the_answer_is_said_whatever_it_is_said_with():
    reply, _question, answer = SHAPES["29-a"]
    swapped = reply.replace("{F3}", "\0").replace("{F4}", "{F3}").replace("\0", "{F4}")
    assert VS.review(swapped, answer)[1:] == ("ok", VS.SPOKEN)


# The live run of 2026-12-01: the answers as saved, and the summaries the analysis model wrote for
# them. The first two were rejected before this decision, each because the answer words its spend
# figures otherwise ("₹10.21 Cr of drugs were formulary-compliant" was read as a compliance,
# "formulary drugs accounted for ₹1.25 Cr" as out-of-formulary spend). Run 1's DR answer is not
# saved: it is rebuilt with its figures in the wording the run's notes quote ("Out-of-formulary
# drug costs were ₹99.0 K, while formulary drugs accounted for ₹1.25 Cr").
DEC01_KR = ("In August 2026, formulary compliance at HCG KR Bangalore was 98.42%. This means ₹10.21 Cr of drugs were "
            "formulary-compliant, while ₹16.39 L were out of formulary. Onco drugs had a higher compliance rate of "
            "99.02%, compared to 94.24% for non-onco drugs.\n\nWould you like to explore compliance trends over the "
            "months or see a breakdown by inpatient vs outpatient?")
DEC01_DR = ("In August 2026, formulary compliance at HCG DR, Bangalore was 99.21%. Formulary drugs accounted for ₹1.25 "
            "Cr of the total ₹1.29 Cr drug cost, while out-of-formulary drugs cost ₹99.0 K. Onco drugs had a slightly "
            "higher compliance rate of 99.27%, compared to 98.53% for non-onco drugs.\n\nWould you like to explore "
            "compliance trends over the months or see a breakdown by inpatient vs outpatient?")
DEC01_DR_RUN1 = ("In August 2026, formulary compliance at HCG DR, Bangalore was 99.21%. Out-of-formulary drug costs were "
                 "₹99.0 K, while formulary drugs accounted for ₹1.25 Cr of the total ₹1.29 Cr drug cost. Onco drugs had "
                 "a slightly higher compliance rate of 99.27%, compared to 98.53% for non-onco drugs.")
DEC01_KR_SUMMARY = ("Formulary compliance at HCG KR Bangalore in August 2026 was 98.42%, with ₹10.21 Cr spent on "
                    "formulary drugs and ₹16.39 L on out-of-formulary drugs.")
DEC01_DR_SUMMARY = ("Formulary compliance at HCG DR Bangalore in August 2026 was 99.21%, with ₹1.25 Cr spent on "
                    "formulary drugs and ₹99.0 K on out-of-formulary drugs.")
DEC01_DR_RUN1_SUMMARY = ("Formulary compliance at HCG DR in August 2026 was 99.21%, with ₹1.25 Cr spent on formulary "
                         "drugs and ₹99.0 K on out-of-formulary ones.")
# What Voice Live said for the summary it accepted (run 2, DR), word for word.
DEC01_DR_SAID = ("Formulary compliance at H C G D R Bangalore in August twenty twenty-six was ninety-nine point two one "
                 "percent, with one point two five crore rupees spent on formulary drugs and ninety-nine thousand rupees "
                 "on out-of-formulary drugs.")
DEC01 = {
    "run1-dr": (DEC01_DR_RUN1_SUMMARY, DEC01_DR_RUN1),
    "run1-dr-saved-wording": (DEC01_DR_RUN1_SUMMARY, DEC01_DR),
    "run2-kr": (DEC01_KR_SUMMARY, DEC01_KR),
    "run2-dr": (DEC01_DR_SUMMARY, DEC01_DR),
}


@pytest.mark.parametrize("name", list(DEC01))
def test_each_live_summary_of_2026_12_01_is_said_whole(name, caplog):
    written, answer = DEC01[name]
    with caplog.at_level(logging.INFO, logger=VS.__name__):
        said = VS.from_analysis(written, answer)
    assert said is not None and "voice.summary outcome=spoken reason=ok figures=3 " in caplog.text
    assert len(written.split()) <= orchestrator.VOICE_TARGET_WORDS
    assert len(said.split()) <= VS.MAX_SUMMARY_SPOKEN_WORDS and S.speakable(said, answer)
    assert_clean(caplog.text)


def test_the_accepted_live_summary_is_said_as_voice_live_said_it():
    assert VS.from_analysis(DEC01_DR_SUMMARY, DEC01_DR) == DEC01_DR_SAID


@pytest.mark.parametrize("written", [
    DEC01_KR_SUMMARY.replace("98.42%", "98.4%"),                   # rounded
    DEC01_KR_SUMMARY.replace("₹16.39 L", "₹16.39 Cr"),             # another scale
    DEC01_KR_SUMMARY.replace("₹16.39 L", "₹16.40 L"),              # another value
    DEC01_KR_SUMMARY.replace("98.42%", "98.42 pp"),                # another kind
    DEC01_KR_SUMMARY.replace("₹10.21 Cr", "₹10.37 Cr"),            # computed: the two costs added up
])
def test_a_live_summary_with_one_figure_not_exactly_the_answers_is_never_said(written):
    assert VS.from_analysis(written, DEC01_KR) is None
