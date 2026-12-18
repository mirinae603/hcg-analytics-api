# tests/test_speech.py — the spoken summary of a chat turn (app/ai/speech.py). Pure functions,
# no Azure: the golden cases are real _fmt outputs and real answers from a live run, and the
# property test drives _fmt itself so the voice is checked against the formats the screen uses.
# Nothing said points at the screen, and a checked and an unchecked answer are spoken alike.
from __future__ import annotations

import random
import re
from decimal import Decimal

import pytest

from app.ai import speech as S
from app.ai.orchestrator import _fmt

UNSPEAKABLE = re.compile(r"[\d₹%]")

# Real answers from the live end-to-end run (map_live.md, 2026-11-12), as the chat showed them.
TREND = ("The monthly formulary compliance trend for all hospitals (Jun–Aug 2026) shows consistently "
         "high compliance percentages:\n\n- **Jun-2026**: 98.01% compliance, with ₹43.69 Cr spent on "
         "formulary drugs, ₹88.70 L on out-of-formulary drugs, and ₹1.91 Cr on non-formulary drugs.\n"
         "- **Jul-2026**: 97.89% compliance.")
TOP_OOF = ("In August 2026, the top out-of-formulary brands by margin missed include high-cost drugs like "
           "ZAVIEDGE 2GM/0.5MG INJ VIAL (₹5.99 L), PLASMAGLOB 10% INJ 100ML BOTTLE (₹3.75 L), and "
           "ALBUREL-OS 20% INJ 100ML BOTTLE (₹3.31 L). These items represent significant out-of-formulary "
           "spend, with ZAVIEDGE alone accounting for 5.63% of the out-of-formulary drug cost. \n\nThe total "
           "out-of-formulary drug cost for August 2026 was ₹1.06 Cr, contributing to a compliance rate of "
           "97.55%. \n\nWould you like to explore compliance trends across months or hospitals?")
BANGALORE = ("In August 2026, formulary compliance across the four HCG hospitals in Bangalore was 98.51%. "
             "The total drug cost was ₹12.36 Cr, with ₹11.90 Cr spent on formulary drugs and ₹17.98 L on "
             "out-of-formulary drugs. Non-formulary drugs accounted for ₹28.41 L.\n\nHere’s the breakdown "
             "by hospital:\n- **HCG KR, Bangalore**: Compliance was 98.42%, with ₹10.21 Cr spent on "
             "formulary drugs and ₹16.39 L on out-of-formulary drugs.\n- **HCG DR, Bangalore**: Compliance "
             "was 99.21%, with ₹1.25 Cr spent on formulary drugs and ₹99,000 on out-of-formulary drugs.\n"
             "- **HCG Corporate, Bangalore**: No drug costs recorded for this month.\n\nWould you like to "
             "explore compliance trends across months or dive deeper into specific hospitals?")
KR = ("Formulary compliance at HCG KR, Bangalore (hospital HC05) in August 2026 was 98.42%. The hospital "
      "spent ₹10.21 Cr on formulary drugs, ₹16.39 L on out-of-formulary drugs, and ₹23.65 L on "
      "non-formulary drugs. Across all four Bangalore hospitals pooled together, compliance was slightly "
      "higher at 98.51%, with a total formulary drug cost of ₹11.90 Cr and out-of-formulary cost of "
      "₹17.98 L. \n\nWould you like to explore compliance trends over the months or compare compliance "
      "across hospitals?")

# From the Phase 0 live run (e2e_phase0, 2026-11-13). TOP_OOF_LIST and KR_BREAKDOWN as saved; the
# list is cut to its first three items. TREND_AS_FOLLOWS is the answer's opening, its first item
# cut after the out-of-formulary figure.
TOP_OOF_LIST = (
    "In August 2026, the top 10 out-of-formulary brands by margin missed are:\n\n"
    "1. **ZAVIEDGE 2GM/0.5MG INJ VIAL**: ₹5.39 L missed (64.28% of potential margin), suggested "
    "alternative: XAVITAZ 2GM/0.5MG INJ VIAL.\n"
    "2. **FIRMAGON 80MG INJ VIAL**: ₹2.94 L missed (91.01%), suggested alternative: DEGRELAX 120MG INJ VIAL.\n"
    "3. **TARGOCID 400MG INJ VIAL**: ₹2.65 L missed (84.61%), suggested alternative: TEICOTAS 400MG INJ VIAL.\n\n"
    "These brands collectively account for ₹32.43 L in margin missed, which is 31.48% of the potential "
    "margin value of ₹1.03 Cr. The total purchase value for these brands was ₹63.95 L.\n\n"
    "Would you like to explore the margin missed by hospitals or vendors?")
KR_BREAKDOWN = (
    "In August 2026, formulary compliance at HCG KR Bangalore was **98.42%**, based on the pooled "
    "method (HCG's current approach). Here's the breakdown:\n\n"
    "- **Formulary drug cost**: ₹10.21 Cr\n- **Out-of-formulary drug cost**: ₹16.39 L\n"
    "- **Non-formulary drug cost**: ₹23.65 L\n- **Total drug cost**: ₹10.61 Cr\n\n"
    "Onco drugs had a higher compliance rate of **99.02%**, while non-onco drugs were at **94.24%**. "
    "Inpatient compliance was **98.40%**, and outpatient compliance was slightly higher at **98.67%**.\n\n"
    "Would you like to explore compliance trends over the Jun–Aug 2026 period or dive into specific "
    "categories?")
TREND_AS_FOLLOWS = (
    "The monthly formulary compliance trend for all hospitals (Jun–Aug 2026) is as follows:\n\n"
    "- **June 2026**: 98.01% compliance, ₹43.69 Cr spent on formulary drugs, ₹88.70 L on "
    "out-of-formulary drugs.")


def answer(text, verified="canonical", chart=None, table=None):
    return {"kind": "answer", "text": text, "verified": verified, "options": [], "chart": chart,
            "table": table}


# ---------------------------------------------------------------------------------------------
# Figures in words
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("written, spoken", [
    # money, exactly as _fmt writes it, and the spacing variants the model writes
    ("₹174.02 Cr", "one hundred seventy-four point zero two crore rupees"),
    ("₹88.70 L", "eighty-eight point seven lakh rupees"),
    ("₹12.3 K", "twelve point three thousand rupees"),
    ("₹-1.20 Cr", "minus one point two crore rupees"),
    ("-₹1.2 Cr", "minus one point two crore rupees"),
    ("₹ 43.69 Cr", "forty-three point six nine crore rupees"),
    ("₹43.69Cr", "forty-three point six nine crore rupees"),
    ("₹0.45", "zero point four five rupees"),
    ("₹1", "one rupee"),
    ("₹0", "zero rupees"),
    ("₹999", "nine hundred ninety-nine rupees"),
    ("₹2000.00 Cr", "two thousand crore rupees"),
    # trailing zeros are dropped, the way people say a figure (the same value); a zero inside
    # the digits after the point stays ("₹174.02 Cr" above)
    ("77.00%", "seventy-seven percent"),
    ("98.40%", "ninety-eight point four percent"),
    ("₹62.0 K", "sixty-two thousand rupees"),
    ("0.50", "zero point five"),
    ("₹1.00", "one rupee"),
    ("1.0 d", "one day"),
    # a number written with decimals is never a year
    ("2026.00", "two thousand twenty-six"),
    ("Rs. 5 lakh", "five lakh rupees"),
    ("1.2 crore", "one point two crore"),
    # Indian and Western grouping
    ("₹99,000", "ninety-nine thousand rupees"),
    ("₹5,30,000", "five lakh thirty thousand rupees"),
    ("12,34,567", "twelve lakh thirty-four thousand five hundred sixty-seven"),
    ("1,234,567", "one million two hundred thirty-four thousand five hundred sixty-seven"),
    ("1,234.56", "one thousand two hundred thirty-four point five six"),
    # percent, days, multiples, decimals, negatives
    ("98.42%", "ninety-eight point four two percent"),
    ("-5.3%", "minus five point three percent"),
    ("+2.1 pp", "plus two point one percentage points"),
    ("16 d", "sixteen days"),
    ("1 d", "one day"),
    ("1,234 d", "one thousand two hundred thirty-four days"),
    ("~60x", "about sixty times"),
    ("0.75", "zero point seven five"),
    # ranges
    ("₹1–2 lakh", "one lakh to two lakh rupees"),
    ("₹1.2 Cr–₹2.5 Cr", "one point two crore rupees to two point five crore rupees"),
    ("10–20%", "ten to twenty percent"),
    ("10-20%", "ten to twenty percent"),
    ("2025–2026", "twenty twenty-five to twenty twenty-six"),
    # years and months
    ("Aug 2026", "August twenty twenty-six"),
    ("Aug-26", "August twenty twenty-six"),
    ("Jun-2026", "June twenty twenty-six"),
    ("Jun–Aug 2026", "June to August twenty twenty-six"),
    ("Dec 2025–May 2026", "December twenty twenty-five to May twenty twenty-six"),
    ("Dec–May", "December to May"),
    ("FY 2026-27", "financial year twenty twenty-six to twenty twenty-seven"),
    ("FY26", "financial year twenty twenty-six"),
    ("2025-26", "twenty twenty-five to twenty twenty-six"),
    ("2026-08", "August twenty twenty-six"),
    ("2026-08-31", "thirty-first August twenty twenty-six"),
    ("31-Aug-2026", "thirty-first August twenty twenty-six"),
    ("in 2026", "in twenty twenty-six"),
    ("2005", "two thousand five"),
    ("Q1", "quarter one"),
    ("1st", "first"),
    # codes, strengths and symbols
    ("HC05", "H C zero five"),
    ("1000234", "one zero zero zero two three four"),
    ("2GM/0.5MG INJ VIAL", "two grams and zero point five milligrams injection VIAL"),
    ("100ML", "one hundred millilitres"),
    ("₹2,269/unit", "two thousand two hundred sixty-nine rupees per unit"),
    # abbreviations
    ("OOF spend", "out of formulary spend"),
    ("IP/OP", "in-patient or out-patient"),
    ("MNCs and TPAs", "multinational companies and T P As"),
    ("HCG KR", "H C G K R"),
    ("2.5x vs. last month", "two point five times versus last month"),
])
def test_figures_in_words(written, spoken):
    said = S.speak(written)
    assert said == spoken
    assert not UNSPEAKABLE.search(said)
    assert S.check_figures(said, written)


@pytest.mark.parametrize("written, spoken", [
    # two figures side by side get a pause, or "quarter three one thousand…" is one number
    ("Q3 1,234 units", "quarter three, one thousand two hundred thirty-four units"),
    ("0.5 to 1 ₹1.2 Cr", "zero point five to one, one point two crore rupees"),
    # a month is not a year-holder for a number that only starts with two digits
    ("May - 98.42%", "May, ninety-eight point four two percent"),
    ("FY 98.42%", "financial year ninety-eight point four two percent"),
    ("FY 12,34,567", "financial year twelve lakh thirty-four thousand five hundred sixty-seven"),
    ("- 007", "seven"),
    # a "₹" on the second end only: the first number is a count, not crores, and no range
    ("HC05: 4 – ₹1.2 Cr.", "H C zero five: four, one point two crore rupees."),
    ("KR rose from rank 3 to ₹3.4 Cr in spend.",
     "K R rose from rank three to three point four crore rupees in spend."),
    # a fraction or a score is "out of"; "and" is only for a strength (2GM/0.5MG)
    ("Only 3/4 hospitals met the 95% target.",
     "Only three out of four hospitals met the ninety-five percent target."),
    ("A score of 4.5/5.", "A score of four point five out of five."),
    # a decimal with no leading zero is not ten times larger
    ("Compliance was .5% higher.", "Compliance was zero point five percent higher."),
    ("₹.5 Cr", "zero point five crore rupees"),
])
def test_figures_are_never_run_together_or_misread(written, spoken):
    said = S.speak(written)
    assert said == spoken
    assert S.check_figures(said, written)


def test_a_range_shares_its_scale_only_when_both_ends_are_written_alike():
    # the figure check reads the source the same strict way, so "four crore" can never pass
    assert S.source_numbers("HC05: 4 – ₹1.2 Cr.") >= {Decimal(4), Decimal(12000000)}
    assert Decimal(40000000) not in S.source_numbers("HC05: 4 – ₹1.2 Cr.")
    assert not S.check_figures("four crore to one point two crore", "HC05: 4 – ₹1.2 Cr.")
    assert not S.check_figures("three crore", "from rank 3 to ₹3.4 Cr")
    # both ends alike still share it
    assert S.source_numbers("₹1–₹2 Cr") == {Decimal(10000000), Decimal(20000000)}
    assert S.source_numbers("1.2–1.5 Cr") == {Decimal(12000000), Decimal(15000000)}


@pytest.mark.parametrize("text", ["The ward runs 24/7.", "Sales on 26/08 were the highest.",
                                  "Stock on 05/08 was low.", "Give 4/5 mg twice a day."])
def test_a_slash_that_is_no_fraction_and_no_strength_is_not_spoken(text):
    # "and" turned 24/7 into "twenty-four and seven"; no reading is safe, so none is spoken
    assert "/" in S.speak(text)
    assert S.build_speech(answer(text)) == S.CANT_READ


def test_a_leading_point_decimal_is_read_by_both_sides():
    assert S.source_numbers("Compliance was .5% higher.") == {Decimal("0.5")}
    assert not S.check_figures("five percent", "Compliance was .5% higher.")
    assert S.build_speech(answer("Compliance was .5% higher.")) == "Compliance was zero point five percent higher."


def test_every_abbreviation_is_expanded():
    for short, long in S.ABBREVIATIONS.items():
        said = S.speak(f"The {short} figure")
        assert long in said, short


# ---------------------------------------------------------------------------------------------
# Checked answers
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, spoken", [
    # a long answer, said without its summary: its first statement only (2026-11-29), never the
    # top of its list as a second sentence
    (TREND, "The monthly formulary compliance trend for all hospitals, June to August twenty twenty-six, "
            "shows consistently high compliance percentages."),
    # "ZAVIEDGE alone ..." later on: the brand word alone is not only that product, so its full
    # name is said
    (TOP_OOF, "In August twenty twenty-six, the top out-of-formulary brands by margin missed include "
              "high-cost drugs like Zaviedge two grams and zero point five milligrams injection VIAL, five "
              "point nine nine lakh rupees, Plasmaglob ten percent injection one hundred millilitres Bottle, "
              "three point seven five lakh rupees."),
    (BANGALORE, "In August twenty twenty-six, formulary compliance across the four H C G hospitals in "
                "Bangalore was ninety-eight point five one percent."),
    # the hospital's code beside its own name is not said
    (KR, "Formulary compliance at H C G K R, Bangalore in August twenty twenty-six was ninety-eight point "
         "four two percent."),
])
def test_real_answers_golden(text, spoken):
    assert S.build_speech(answer(text, chart={"data": []})) == spoken


@pytest.mark.parametrize("text, spoken", [
    # was "... by margin missed are. Zaviedge ...": the lead-in now runs into its first item. Each
    # brand word names one product in the answer, so its pack is not said, and the words saved
    # leave room for the item's suggested alternative
    (TOP_OOF_LIST, "In August twenty twenty-six, the top ten out-of-formulary brands by margin missed "
                   "are: Zaviedge: five point three nine lakh rupees missed, sixty-four point two eight "
                   "percent of potential margin, suggested alternative: Xavitaz."),
    # was "... H C G's current approach. Here's the breakdown. The details are on screen.", then
    # "... approach. Formulary drug cost: ten point two one crore rupees."; now its first statement
    (KR_BREAKDOWN, "In August twenty twenty-six, formulary compliance at H C G K R Bangalore was "
                   "ninety-eight point four two percent, based on the pooled method, H C G's current "
                   "approach."),
    # was "... June to August twenty twenty-six, is as follows. June twenty twenty-six: ..."
    (TREND_AS_FOLLOWS, "The monthly formulary compliance trend for all hospitals, June to August twenty "
                       "twenty-six, is as follows: June twenty twenty-six: ninety-eight point zero one "
                       "percent compliance, forty-three point six nine crore rupees spent on formulary drugs, "
                       "eighty-eight point seven lakh rupees on out-of-formulary drugs."),
])
def test_phase0_answers_golden(text, spoken):
    assert S.build_speech(answer(text, table={"rows": []})) == spoken


@pytest.mark.parametrize("filler", ["Here's the breakdown.", "Here is the breakdown:", "Here’s a summary:",
                                    "Here are the details.", "Breakdown:"])
def test_a_filler_sentence_is_not_spoken(filler):
    said = S.build_speech(answer(f"Compliance was 98.42%. {filler}\n- Spend: ₹1.06 Cr"))
    assert said == ("Compliance was ninety-eight point four two percent. "
                    "Spend: one point zero six crore rupees.")
    assert S.build_speech(answer(filler)) == S.CANT_READ


def test_a_sentence_that_names_what_follows_is_no_filler():
    said = S.build_speech(answer("Here are the top 3 brands by margin missed in Aug-26:\n\n"
                                 "| brand | missed |\n|---|---|\n| ZAVIEDGE | ₹5.39 L |"))
    assert said == "Here are the top three brands by margin missed in August twenty twenty-six."


def test_an_unfinished_lead_in_with_a_table_after_it_is_left_out():
    # nothing straight after it to join: "... are." is never said
    text = ("In August 2026, the top 10 brands by margin missed are:\n\n| brand | missed |\n|---|---|\n"
            "| ZAVIEDGE | ₹5.39 L |\n\nThese brands account for ₹32.43 L.")
    assert S.build_speech(answer(text)) == "These brands account for thirty-two point four three lakh rupees."


def test_a_long_answer_without_its_summary_says_its_first_statement_only():
    # 2026-11-29 (user's decision): one natural sentence, never the top of a list after it. Before,
    # this said "... the highest of the quarter. The hospitals furthest from target were: H C G K
    # R: ninety-four point two percent."
    text = ("Compliance across the network was 98.01% in August 2026, the highest of the quarter. "
            "The hospitals furthest from target were:\n- HCG KR: 94.2%, with ₹16.39 L on "
            "out-of-formulary drugs and ₹23.65 L on non-formulary drugs, mostly in oncology.")
    assert S.needs_summary(text) and S.LONG_ANSWER_SENTENCES == 1
    said = S.build_speech(answer(text))
    assert said == ("Compliance across the network was ninety-eight point zero one percent in August "
                    "twenty twenty-six, the highest of the quarter.")
    assert len(S.sentences(said)) == 1
    # with a table, or one statement too many, alike; an answer the reading says whole keeps both
    for long in ("Compliance was 98.4%. Spend was ₹1 Cr.\n\n| a | b |\n|---|---|\n| 1 | 2 |",
                 "Compliance was 98.4%. Spend was ₹1 Cr. Stock was ₹2 Cr."):
        assert S.build_speech(answer(long)) == "Compliance was ninety-eight point four percent."
    assert S.build_speech(answer("Compliance was 98.4%. Spend was ₹1 Cr.")) == (
        "Compliance was ninety-eight point four percent. Spend was one crore rupees.")


@pytest.mark.parametrize("text, spoken", [
    ("Missed = 1.2 − 0.5 = 0.7 Cr.", "Missed equals one point two minus zero point five equals zero "
                                     "point seven crore."),
    ("Spend fell by 98 − 95 = 3 points.", "Spend fell by ninety-eight minus ninety-five equals three points."),
    ("Spend was ₹1.2 Cr−₹0.5 Cr.", "Spend was one point two crore rupees minus zero point five crore rupees."),
    ("Margin moved from 2.1% to −0.5%.", "Margin moved from two point one percent to minus zero point five "
                                         "percent."),
])
def test_a_unicode_minus_is_spoken_minus_and_still_checked(text, spoken):
    assert S.build_speech(answer(text)) == spoken


def test_a_minus_after_a_figure_is_a_subtraction_on_both_sides():
    assert S.spoken_numbers("one point two minus zero point five") == [Decimal("1.2"), Decimal("0.5")]
    assert S.spoken_numbers("two crore rupees, minus one crore rupees") == [Decimal(2 * 10 ** 7), Decimal(10 ** 7)]
    crore = Decimal(10 ** 7)
    assert {Decimal("1.2") * crore, Decimal("0.5") * crore} <= S.source_numbers("₹1.2 Cr − ₹0.5 Cr")
    assert Decimal("-0.5") * crore not in S.source_numbers("₹1.2 Cr − ₹0.5 Cr")
    # a sign not spaced like an operator is the number's own, whichever minus it is
    assert Decimal("-0.5") in S.source_numbers("1.2 −0.5")
    assert Decimal(-3) in S.source_numbers("Compliance at HC05 was 92% -3% versus May.")
    # a minus with no figure before it is still the number's sign, on both sides
    assert S.spoken_numbers("it moved minus two percent") == [Decimal(-2)]
    assert Decimal(-2) in S.source_numbers("Margin moved to −2%.")
    assert not S.check_figures("it moved minus two percent", "Margin moved to 2%.")
    assert not S.check_figures("it moved two percent", "Margin moved to −2%.")
    # and a wrong figure after the operator is still caught
    assert not S.check_figures("one point two minus zero point six", "1.2 − 0.5")


@pytest.mark.parametrize("text", [
    "Compliance at HC05 was 92% -3% versus May.",
    "HC05 compliance: 98.2% -1.5% month on month.",
    "Stock cover fell from 16 d -2 d.",
    "1.2 −0.5",
])
def test_a_negative_figure_after_a_figure_is_never_spoken_as_positive(text):
    # the screen shows a negative figure; a voice saying "to three percent" or dropping the sign
    # must fail the check, so only the apology is spoken
    assert S.build_speech(answer(text)) == S.CANT_READ


def test_a_spaced_list_dash_is_a_separator_not_a_minus():
    # "Name - ₹3.12 Cr": a sign touches its number (or its rupee sign); this dash touches neither
    crore = Decimal(10 ** 7)
    assert S.speak("KR - ₹3.12 Cr") == "K R, three point one two crore rupees"
    assert S.source_numbers("KR - ₹3.12 Cr") == {Decimal("3.12") * crore}
    assert not S.check_figures("minus three point one two crore rupees", "KR - ₹3.12 Cr")
    assert S.speak("North Bangalore - ₹0.40 Cr") == "North Bangalore, zero point four crore rupees"
    # a sign that touches is still the number's, on both sides
    assert S.speak("Change: -₹1.2 Cr") == "Change: minus one point two crore rupees"
    assert Decimal("-1.2") * crore in S.source_numbers("Change: -₹1.2 Cr")
    assert not S.check_figures("one point two crore rupees", "Change: -₹1.2 Cr")


@pytest.mark.parametrize("text, spoken, value", [
    # after a word that leads into an amount, "(", ":" or "=", a spaced dash is the figure's sign
    ("At HCG KR, the net margin in Aug-26 was - ₹1.20 L.",
     "At H C G K R, the net margin in August twenty twenty-six was minus one point two lakh rupees.",
     Decimal("-1.20") * 10 ** 5),
    ("Compliance saw a change of - 2.30 pp.",
     "Compliance saw a change of minus two point three percentage points.", Decimal("-2.30")),
    ("Compliance fell (- 1.10 pp).", "Compliance fell, minus one point one percentage points.",
     Decimal("-1.10")),
    ("Net margin: - ₹1.2 L.", "Net margin: minus one point two lakh rupees.", Decimal("-1.2") * 10 ** 5),
    ("The change was − 2.30 pp.", "The change was minus two point three percentage points.",
     Decimal("-2.30")),
])
def test_a_spaced_sign_after_a_lead_in_word_is_a_minus_on_both_sides(text, spoken, value):
    # Before, "was - ₹1.20 L" was said "was, one point two zero lakh rupees" and passed: both
    # sides read the dash as a pause, so a negative figure was heard as a positive one.
    assert S.speak(text) == spoken
    assert value in S.source_numbers(text) and -value not in S.source_numbers(text)
    assert S.build_speech(answer(text)) == spoken
    assert not S.check_figures(spoken.replace("minus ", ""), text)


@pytest.mark.parametrize("text", [
    "Compliance change - 3.2 pp vs Jul-26.",      # a change's label: "minus" or a pause?
    "Variance - 5% in Aug-26.",
    "The spend for the month - ₹3.12 Cr.",         # a phrase, not a list item's name
])
def test_a_spaced_sign_nobody_can_place_is_not_spoken(text):
    assert S.UNREAD in S.speak(text) and not S.speakable(S.speak(text), text)
    assert S.build_speech(answer(text)) == S.CANT_READ


@pytest.mark.parametrize("text, spoken", [
    ("Top brands: ZAVIEDGE 2GM INJ VIAL - ₹5.39 L.",
     "Top brands: Zaviedge two grams injection VIAL, five point three nine lakh rupees."),
    ("Milann - HSR - ₹1.10 L.", "Milann, H S R, one point one lakh rupees."),
    ("Jun-26 - ₹51.2 K.", "June twenty twenty-six, fifty-one point two thousand rupees."),
    ("Compliance moved 92% - 3%.", "Compliance moved ninety-two percent to three percent."),
])
def test_a_list_dash_or_a_dash_after_a_figure_is_read_as_before(text, spoken):
    assert S.speak(text) == spoken and S.speakable(spoken, text)


def test_a_bullet_before_a_figure_is_not_a_sign():
    text = "Items reviewed:\n\n- 12 items in Aug-26\n- 3 hospitals"
    assert {Decimal(12), Decimal(3)} <= S.source_numbers(text)
    assert Decimal(-12) not in S.source_numbers(text)


def test_a_sentence_ending_in_a_scale_letter_ends_there():
    assert S.sentences("Loss was ₹62.0 K. The total was ₹1.90 L. Dr. A. Rao signed it.") == [
        "Loss was ₹62.0 K.", "The total was ₹1.90 L.", "Dr. A. Rao signed it."]


def test_a_list_of_spaced_dash_items_is_read_without_a_minus():
    # Before, the first item was read "K R minus three point one two crore rupees", and passed:
    # the check read the same dash as the same minus.
    # (A list of one item, so the reading says it whole: a longer list is said as its first line.)
    text = "Margin missed by hospital in Aug-26:\n\n- KR - ₹3.12 Cr"
    assert S.build_speech(answer(text)) == ("Margin missed by hospital in August twenty twenty-six. K R, three "
                                            "point one two crore rupees.")


@pytest.mark.parametrize("verified", ["canonical", "ok", "corrected", "flagged", None, "something-new"])
def test_an_answer_is_spoken_with_its_figures_whatever_its_badge(verified):
    # An unchecked answer reaches build_speech without its ⚠️ banner (voice_reply.without_caveat)
    # and is said like a checked one: its figures, and no warning sentence.
    said = S.build_speech(answer("Compliance was 98.42% on ₹43.69 Cr.", verified))
    assert said == "Compliance was ninety-eight point four two percent on forty-three point six nine crore rupees."


def test_short_answer_without_chart_has_no_tail():
    said = S.build_speech(answer("Compliance was 98.42%. Spend was ₹1.06 Cr."))
    assert said == ("Compliance was ninety-eight point four two percent. "
                    "Spend was one point zero six crore rupees.")


def test_a_chart_or_table_adds_nothing_to_what_is_said():
    for extra in ({"chart": {"data": []}}, {"table": {"rows": []}}):
        said = S.build_speech({**answer("Compliance was 98.42%."), **extra})
        assert said == "Compliance was ninety-eight point four two percent."


def test_an_answer_past_two_sentences_is_said_as_its_first():
    said = S.build_speech(answer("Compliance was 98.4%. Spend was ₹1 Cr. Stock was ₹2 Cr."))
    assert said == "Compliance was ninety-eight point four percent."


def test_word_limit_keeps_the_second_sentence_out():
    first = "Compliance across the four hospitals in Bangalore was 98.51% in August 2026."
    second = ("The total drug cost was ₹12.36 Cr, with ₹11.90 Cr spent on formulary drugs and ₹17.98 L "
              "on out-of-formulary drugs.")
    said = S.build_speech(answer(f"{first} {second}"))
    assert "twelve point three six" not in said
    assert len(said.split()) <= S.MAX_WORDS


def test_a_long_first_sentence_is_cut_at_a_comma_inside_the_limit():
    said = S.build_speech(answer(TOP_OOF))
    assert len(said.split()) <= S.MAX_WORDS
    assert said.endswith("three point seven five lakh rupees.")


def test_a_long_clause_is_never_cut_inside_a_figure():
    words = " ".join(["word"] * 40)
    said = S._shorten(S.speak(f"{words} at ₹43.69 Cr and more"), 45)
    assert said == f"{words} at."


def test_markdown_is_removed():
    text = ("### Summary\n**Compliance** was _98.4%_ in [Aug 2026](https://example.test/x).\n\n"
            "| month | pct |\n|---|---|\n| Aug-26 | 98.4% |\n\n```sql\nSELECT 1\n```")
    said = S.build_speech(answer(text))
    assert said == "Compliance was ninety-eight point four percent in August twenty twenty-six."
    assert not re.search(r"[#*_|`\[\]()]", said)


def test_bullets_become_sentences():
    assert S.sentences("Two hospitals:\n- **KR**: 98.42%\n* DR: 99.21%") == \
        ["Two hospitals:", "KR: 98.42%", "DR: 99.21%"]


def test_sentences_do_not_split_inside_figures_or_abbreviations():
    assert S.sentences("Spend was ₹1.06 Cr vs. ₹0.98 Cr, e.g. at KR. Then 98.4% held.") == \
        ["Spend was ₹1.06 Cr vs. ₹0.98 Cr, e.g. at KR.", "Then 98.4% held."]


def test_trailing_question_is_not_spoken():
    said = S.build_speech(answer("Compliance was 98.42%. Would you like to explore trends?"))
    assert said == "Compliance was ninety-eight point four two percent."


def test_an_answer_with_nothing_to_read_says_the_apology():
    assert S.build_speech(answer("", "ok", chart={"data": []})) == S.CANT_READ
    assert S.build_speech(answer("| a | b |\n|---|---|\n| 1 | 2 |")) == S.CANT_READ


# ---------------------------------------------------------------------------------------------
# Clarify, error, and the fixed sentences
# ---------------------------------------------------------------------------------------------

def test_the_old_screen_sentences_are_gone():
    for name in ("ON_SCREEN", "UNCHECKED", "SPEAKABLE"):
        assert not hasattr(S, name), name


def test_clarify_speaks_the_question_and_three_options():
    said = S.build_speech({"kind": "clarify", "text": "Which month do you mean — Jun-2026 or Aug 2026?",
                           "options": ["Jun 2026", "Jul 2026", "Aug 2026", "All of them"]})
    assert said == ("Which month do you mean, June twenty twenty-six or August twenty twenty-six? "
                    "The choices are June twenty twenty-six, July twenty twenty-six, or August twenty "
                    "twenty-six.")


def test_clarify_with_two_or_no_options():
    two = S.build_speech({"kind": "clarify", "text": "Which hospital?", "options": ["HCG KR", "HCG DR"]})
    assert two == "Which hospital? The choices are H C G K R or H C G D R."
    none = S.build_speech({"kind": "clarify", "text": "Could you clarify what you'd like?", "options": []})
    assert none == "Could you clarify what you'd like?"


def test_error_is_a_fixed_apology_never_the_error_text():
    said = S.build_speech({"kind": "error", "verified": "canonical",
                           "text": "The AI Analyst hit an error answering that: cannot use 'list' as a "
                                   "set element (unhashable type: 'list')"})
    assert said == S.ERROR


def test_fixed_sentences_carry_no_figures():
    # said in place of a turn's own words: no number word at all
    for fixed in (S.CANT_READ, S.CLARIFY_FALLBACK):
        assert S.spoken_numbers(fixed) == [] and not UNSPEAKABLE.search(fixed)
    # the apology's "that one" is a word; it has no digit and passes the check on its own words
    assert not UNSPEAKABLE.search(S.ERROR) and S.speakable(S.ERROR, S.ERROR)


def test_no_canned_line_speaks_of_the_screen_or_of_checking():
    # The user heard "Checking that now.", "The details are on screen." and "The answer is on
    # screen ..." as filler. Every fixed sentence the voice can say now stands on its own.
    from app.ai import voice_reply
    fixed = [S.ERROR, S.CANT_READ, S.CLARIFY_FALLBACK, *voice_reply.PHRASES.values()]
    for sentence in fixed:
        assert "screen" not in sentence.lower() and "checking" not in sentence.lower(), sentence


def test_turn_result_from_the_saved_reply():
    reply = {"text": "Compliance was 98.42%.", "verified": "canonical", "options": ["a", " "],
             "chart": None, "table": {"rows": []}, "queries": [], "kind": "answer", "scope": "x"}
    turn = S.TurnResult.from_reply(reply)
    assert turn == S.TurnResult(kind="answer", text="Compliance was 98.42%.", options=("a",))
    assert S.build_speech(turn) == S.build_speech(reply)


# ---------------------------------------------------------------------------------------------
# The round-trip check
# ---------------------------------------------------------------------------------------------

def test_check_figures_reads_numbers_back_at_their_scale():
    assert S.check_figures("three hundred point two one crore rupees", "₹300.21 Cr")
    # the scale mismatch the check exists for: 300.21 crore is not 30.02 crore
    assert not S.check_figures("thirty point zero two crore rupees", "₹300.21 Cr")
    assert not S.check_figures("three hundred point two one lakh rupees", "₹300.21 Cr")
    assert not S.check_figures("ninety-eight point two four percent", "98.42%")
    assert not S.check_figures("one point two zero crore rupees", "₹-1.20 Cr")     # lost minus
    assert not S.check_figures("five", "The four hospitals")
    assert S.check_figures("the four hospitals", "The four hospitals")              # words count
    assert S.check_figures("The details are on screen.", "₹1 Cr")                    # nothing to check


def test_spoken_numbers_reads_every_form_the_speaker_writes():
    said = ("minus one point two zero crore rupees, twenty twenty-six, thirty-first August, "
            "H C zero five, five lakh thirty thousand, nineteen oh five, two thousand crore")
    assert S.spoken_numbers(said) == [Decimal("-12000000"), Decimal(2026), Decimal(31), Decimal(5),
                                      Decimal(530000), Decimal(1905), Decimal("20000000000")]


def test_source_numbers_apply_scale_and_years():
    assert S.source_numbers("₹1–2 lakh") == {Decimal(100000), Decimal(200000)}
    assert Decimal(2026) in S.source_numbers("Aug-26")
    assert Decimal(2027) in S.source_numbers("FY 2026-27")
    assert S.source_numbers("5 L bottle") == {Decimal(5)}                # L is lakh only beside ₹


def test_a_failed_check_falls_back_to_the_apology(monkeypatch):
    # a speaker slip (here forced) that drops a digit of scale must never be voiced
    monkeypatch.setattr(S, "speak", lambda text: "Spend was thirty point zero two crore rupees")
    assert S.build_speech(answer("Spend was ₹300.21 Cr.")) == S.CANT_READ
    monkeypatch.setattr(S, "speak", lambda text: "Spend was 30 crore")      # a digit left over
    assert S.build_speech(answer("Spend was ₹300.21 Cr.")) == S.CANT_READ
    monkeypatch.setattr(S, "speak", lambda text: "Pick one hundred")
    assert S.build_speech({"kind": "clarify", "text": "Pick one", "options": []}) == S.CLARIFY_FALLBACK


# ---------------------------------------------------------------------------------------------
# Property: over many _fmt values, the voice says exactly the figure on screen
# ---------------------------------------------------------------------------------------------

_SCALES = {"Cr": Decimal(10) ** 7, "L": Decimal(10) ** 5, "K": Decimal(10) ** 3}


def screen_value(shown: str) -> Decimal:
    """The value a _fmt string shows, read by this test alone (not by speech.py)."""
    m = re.fullmatch(r"(₹)?(-?[\d,]+(?:\.\d+)?)(?: (Cr|L|K)|%| d)?", shown)
    assert m, shown
    return Decimal(m.group(2).replace(",", "")) * _SCALES.get(m.group(3), Decimal(1))


def fmt_values(count: int = 600) -> list[str]:
    rng = random.Random(20261113)
    out = []
    for _ in range(count):
        kind = rng.choice(["inr", "inr", "pct", "days", "num", "year"])
        magnitude = 10 ** rng.uniform(-3, 11)
        value = magnitude * rng.choice([1, 1, 1, -1])
        if kind == "year":
            value = rng.randint(1990, 2099)
        elif kind in ("days", "num") and rng.random() < 0.5:
            value = round(value)
        out.append(_fmt(value, kind, pct_dp=rng.choice([1, 2])))
    return out


def test_property_every_fmt_value_is_spoken_as_shown():
    for shown in fmt_values():
        text = f"The figure was {shown}."
        said = S.build_speech(answer(text))
        assert said != S.CANT_READ, shown
        assert not UNSPEAKABLE.search(said), (shown, said)
        expected = screen_value(shown)
        assert S.spoken_numbers(said) == [expected], (shown, said)


def test_property_mixed_sentences_never_speak_a_missing_number():
    values = fmt_values(400)
    rng = random.Random(7)
    for i in range(0, len(values) - 3, 4):
        a, b, c, d = values[i:i + 4]
        month = rng.choice(["Jun-2026", "Aug 2026", "Jun–Aug 2026", "FY 2026-27", "Aug-26"])
        text = (f"In {month}, **HC05** spent {a} against {b} at OOF hospitals.\n"
                f"- Compliance moved {c}, with {d} on IP and OP.")
        said = S.build_speech(answer(text, chart={"data": []}))
        assert not UNSPEAKABLE.search(said), (text, said)
        if said == S.CANT_READ:
            continue
        on_screen = {screen_value(v) for v in (a, b, c, d)} | {Decimal(5), Decimal(2026), Decimal(2027)}
        assert set(S.spoken_numbers(said)) <= on_screen, (text, said)


def test_property_a_wrong_scale_is_always_caught():
    for shown in fmt_values():
        said = S.speak(f"The figure was {shown}.")
        for right, wrong in (("crore", "lakh"), ("lakh", "thousand"), ("thousand", "crore")):
            if f" {right} " in f" {said} ":
                assert not S.check_figures(said.replace(right, wrong), shown), (shown, said)


def test_any_text_gives_speech_without_digits_and_never_raises():
    # token soup, far rougher than any answer: the guarantees hold even here
    pool = ["₹", "Cr", "L", "K", "%", "-", "–", "/", "(", ")", "1", "05", "2026", "26", "Aug", "Jun",
            "FY", "HC05", "x", "d", "mg", ",", ".", "1,234", "12,34,567", "0.5", "₹1.2 Cr", "98.42%",
            "16 d", "to", "OOF", "Q3", "1st", "2026-08-31", "e.g.", "~", "₹ -3", "lakh", "crore",
            "9999999", "007", "2026-27", "May", "**", "|", "\n- ", "?", "0.51st"]
    rng = random.Random(11)
    for _ in range(3000):
        text = " ".join(rng.choice(pool) for _ in range(rng.randint(1, 12)))
        for kind in ("answer", "clarify"):
            said = S.build_speech({"kind": kind, "text": text, "verified": "ok", "options": [text[:12]]})
            assert not UNSPEAKABLE.search(said), (text, said)
            source = text if kind == "answer" else f"{text}\n{text[:12]}"
            assert S.check_figures(said, source), (text, said)


# ---------------------------------------------------------------------------------------------
# A spoken summary in place of the reading (app/ai/voice_summary.py writes and checks it)
# ---------------------------------------------------------------------------------------------

SUMMARY = "Compliance at H C G K R was ninety-eight point four two percent"


def test_a_summary_is_said_as_it_is_with_nothing_after_it():
    assert S.build_speech(answer(KR), summary=SUMMARY) == f"{SUMMARY}."
    assert S.build_speech(S.TurnResult(text=KR), summary=f"  {SUMMARY}.  ") == f"{SUMMARY}."


@pytest.mark.parametrize("verified", ["flagged", None, "maybe"])
def test_a_summary_is_said_for_an_unchecked_answer_too(verified):
    assert S.build_speech(answer(KR, verified), summary=SUMMARY) == f"{SUMMARY}."


def test_a_summary_is_ignored_for_a_clarify_or_an_error():
    clarify = {"kind": "clarify", "text": "Which month?", "options": ["June", "July"]}
    assert S.build_speech(clarify, summary=SUMMARY) == S.build_speech(clarify)
    assert S.build_speech({"kind": "error", "text": "x"}, summary=SUMMARY) == S.ERROR


@pytest.mark.parametrize("summary", [
    "", "   ", None,
    "Compliance was ninety-eight point four percent",       # a figure the answer does not state
    "Compliance was 98.42%",                                 # digits left
    "Spend was thirty point zero two crore rupees",
])
def test_a_summary_that_fails_the_figure_check_gives_the_reading(summary):
    assert S.build_speech(answer(KR), summary=summary) == S.build_speech(answer(KR))


def test_needs_summary_is_the_reading_being_cut():
    assert not S.needs_summary("Compliance was 98.42%.")
    assert not S.needs_summary("Compliance was 98.42%. Spend was ₹1.06 Cr.")
    assert not S.needs_summary("Compliance was 98.42%. Would you like to explore trends?")
    assert S.needs_summary("Compliance by month:\n\n| month | pct |\n|---|---|\n| Aug-26 | 98.4% |")
    assert S.needs_summary(TOP_OOF_LIST) and S.needs_summary(BANGALORE) and S.needs_summary(KR)
    assert S.needs_summary("Compliance was 98.4%. Spend was ₹1 Cr. Stock was ₹2 Cr.")
    assert not S.needs_summary("")


def test_the_reading_is_unchanged_by_the_split():
    # _speak_answer is _reading said as it is, its first statement only when cut; the golden cases
    # above hold its exact output
    for text in (KR, BANGALORE, TOP_OOF, TREND, "Compliance was 98.42%.", "Compliance was 98.42%. Spend was ₹1 Cr.",
                 ""):
        spoken, cut = S._reading(text)
        assert S._speak_answer(text) == (" ".join(spoken[:1] if cut else spoken) or S.CANT_READ)
        statements = S._said_statements(text)
        assert len(statements) < 2 or not S._qualifies(statements[0], statements[1])


# ---------------------------------------------------------------------------------------------
# For number slots (app/ai/voice_slots.py): the figures speak() reads, number words, one slot said
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, rule", [
    ("₹43.69 L", S._say_money), ("43.69 crore", S._say_bare_scaled), ("98.42%", S._say_quantity),
    ("₹1–2 lakh", S._say_money_range), ("95–98%", S._say_quantity_range), ("3–5", S._say_number_range),
    ("3/4", S._say_fraction), ("3rd", S._say_ordinal), ("HC05", S._say_code), ("Q3", S._say_quarter),
    ("Aug-26", S._say_month_year), ("Jun–Aug 2026", S._say_month_range), ("FY 2026-27", S._say_fy),
    ("2026-27", S._say_year_pair), ("2026-08", S._say_year_month), ("2026-08-31", S._say_iso_date),
    ("31-08-2026", S._say_numeric_date), ("31 Aug 2026", S._say_day_month), ("Aug 31, 2026", S._say_month_day_year),
    ("12", S._say_number),
])
def test_figure_matches_name_the_rule_that_reads_each_figure(text, rule):
    (match,) = S.figure_matches(text)
    assert (match.start, match.end, match.family_rule) == (0, len(text), rule)
    assert match.match.group(0) == text


def test_figure_matches_find_what_speak_reads_in_order():
    text = "In Aug-26 KR spent ₹43.69 L, 98.42% of it, on 12 items; Q3 is next."
    assert [text[m.start:m.end] for m in S.figure_matches(text)] == ["Aug-26", "₹43.69 L", "98.42%", "12", "Q3"]
    assert S.speak("Q3") == "quarter three"


@pytest.mark.parametrize("text", [
    "twenty-six brands, one hundred and five items, sixteen point three nine lakh rupees",
    "the second-highest, minus five, twenty twenty-six", KR, TOP_OOF_LIST,
])
def test_number_word_spans_read_the_numbers_spoken_numbers_reads(text):
    said = S.speak(text)
    spans = S.number_word_spans(said)
    assert [value for _s, _e, value in spans] == S.spoken_numbers(said)
    for start, end, value in spans:
        assert S.spoken_numbers(said[start:end]) == [value]


def test_number_word_spans_leave_out_words_that_say_no_number():
    assert S.number_word_spans("one of the hospitals, the first month, the last one, the other one") == []
    assert S.number_word_spans("one hospital and the first two") == [(0, 3, 1), (27, 30, 2)]


@pytest.mark.parametrize("text, family, said", [
    ("₹16.39 L", "rupees", "sixteen point three nine lakh rupees"),
    ("1950", "count:invoice", "one thousand nine hundred fifty"),       # a count is never a year
    ("1950", "year", "nineteen fifty"),
    ("1", "ordinal", "first"),
    ("Aug-26", "month", "August twenty twenty-six"),
    ("three", "length:month", "three"),
])
def test_say_slot_says_one_figure_on_its_own(text, family, said):
    assert S.say_slot(text, family) == said


def test_a_number_character_is_never_speakable():
    for char in ("½", "²", "Ⅻ", "２"):
        assert not S.speakable(f"it was {char}", "it was 2")
    assert S.speakable("it was two", "it was 2")


def test_place_signs_and_product_names_are_public_and_unchanged():
    assert S.place_signs("The change was - ₹1.20 L.") == "The change was -₹1.20 L."
    assert S.place_signs("KR - ₹3.12 Cr") == "KR - ₹3.12 Cr"
    assert S.UNREAD in S.place_signs("Variance - 5%")
    names = S.product_names("ZAVIEDGE 2GM/0.5MG INJ VIAL and KEYTRUDA 100 MG INJ and ALBUMIN 20% 100ML INJ")
    assert [(p.stem, p.pack) for p in names] == [("ZAVIEDGE", "2GM/0.5MGINJVIAL")]
    names = S.product_names("ZAVIEDGE 2GM/0.5MG INJ VIAL and KEYTRUDA 100 MG INJ and ALBUMIN 20% 100ML INJ",
                            for_slots=True)
    assert [(p.stem, p.pack) for p in names] == [("ZAVIEDGE", "2GM/0.5MGINJVIAL"), ("KEYTRUDA", "100MGINJ"),
                                                 ("ALBUMIN", "20%100MLINJ")]
    # a percent with no pack after it is no product, for slots too
    assert S.product_names("HCG 98.42% and MNC 25% of spend", for_slots=True) == []


# ---------------------------------------------------------------------------------------------
# For the ear: a hospital's own code and a product's pack are left out
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, heard", [
    # every form a code takes beside its own hospital's name, with real names of the map
    ("HCG KR Bangalore (hospital code HC05) had 98.42%.", "HCG KR Bangalore had 98.42%."),
    ("HCG Hospitals, Bhavnagar (hospital code HC22) had 77.00%.", "HCG Hospitals, Bhavnagar had 77.00%."),
    ("HCG KR Bangalore (HC05) had 98.42%.", "HCG KR Bangalore had 98.42%."),
    ("HCG KR Bangalore (code HC05) had 98.42%.", "HCG KR Bangalore had 98.42%."),
    ("HCG KR Bangalore (plant HC05) had 98.42%.", "HCG KR Bangalore had 98.42%."),
    ("HCG KR Bangalore (code: HC05) had 98.42%.", "HCG KR Bangalore had 98.42%."),
    # the comma after the code goes with it
    ("HCG Hospitals, Bhavnagar, hospital code HC22, had the lowest compliance at 77.00%.",
     "HCG Hospitals, Bhavnagar had the lowest compliance at 77.00%."),
    ("HCG KR Bangalore - HC05 had 98.42%.", "HCG KR Bangalore had 98.42%."),
    ("HCG KR Bangalore – HC05 had 98.42%.", "HCG KR Bangalore had 98.42%."),
    ("HC05 (HCG KR Bangalore) had 98.42%.", "HCG KR Bangalore had 98.42%."),
    # kept: a code with no name beside it, beside another hospital, beside a city of several
    ("HC05 had 98.42%.", "HC05 had 98.42%."),
    ("HCG KR Bangalore (HC06) had 98.42%.", "HCG KR Bangalore (HC06) had 98.42%."),
    ("Bangalore (HC05) had 98.42%.", "Bangalore (HC05) had 98.42%."),
])
def test_a_hospitals_own_code_beside_its_name_is_left_out(text, heard):
    assert S.for_the_ear(text, text) == heard


def test_the_reading_says_the_hospital_without_its_code():
    text = ("In August 2026, HCG Hospitals, Bhavnagar (hospital code HC22) had the lowest formulary "
            "compliance at 77.00%, with an out-of-formulary drug cost of ₹19.06 L.\n\n| a | b |\n|---|---|\n| 1 | 2 |")
    assert S.build_speech(answer(text)) == (
        "In August twenty twenty-six, H C G Hospitals, Bhavnagar had the lowest formulary compliance at "
        "seventy-seven percent, with an out-of-formulary drug cost of nineteen point zero six lakh rupees.")


BRANDS = ("In Aug-26 the top brands were:\n1. **ZAVIEDGE 2GM/0.5MG INJ VIAL**: ₹5.39 L\n"
          "2. **DURAFEN 100MG TAB**: ₹2.75 L\n3. **LIPOCORE 40MG TAB**: ₹1.90 L\n4. **LIPOCORE 10MG TAB**: ₹0.90 L\n"
          "5. **KEYTRUDA 100MG INJ**: ₹0.50 L, and KEYTRUDA (PEMBROLIZUMAB) INJ: ₹0.40 L")


def test_products_and_their_packs():
    assert S.products(BRANDS) == {"ZAVIEDGE": {"2GM/0.5MGINJVIAL"}, "DURAFEN": {"100MGTAB"},
                                  "LIPOCORE": {"40MGTAB", "10MGTAB"}, "KEYTRUDA": {"100MGINJ"}}
    # two packs, or the brand word written without its pack, is more than one product
    assert S._brands(BRANDS)[1] == {"LIPOCORE", "KEYTRUDA"}


@pytest.mark.parametrize("text, heard", [
    # one product by that brand word: its pack is not said
    ("ZAVIEDGE 2GM/0.5MG INJ VIAL: ₹5.39 L", "ZAVIEDGE: ₹5.39 L"),
    ("The top brand was DURAFEN 100MG TAB.", "The top brand was DURAFEN."),
    # two packs of one brand, or a brand also written without its pack: the full name
    ("LIPOCORE 40MG TAB had ₹1.90 L.", "LIPOCORE 40MG TAB had ₹1.90 L."),
    ("KEYTRUDA 100MG INJ had ₹0.50 L.", "KEYTRUDA 100MG INJ had ₹0.50 L."),
    # a pack the answer does not give that brand is kept as said
    ("ZAVIEDGE 1GM INJ had ₹5.39 L.", "ZAVIEDGE 1GM INJ had ₹5.39 L."),
])
def test_a_product_is_said_as_its_brand_word_only_when_that_is_one_product(text, heard):
    assert S.for_the_ear(text, BRANDS) == heard


def test_what_is_never_a_product():
    # a percent is no strength; an abbreviation, a month or a hospital's name is no brand word;
    # a strength followed by another "/" is not read as a pack
    assert S.products("KR 98.42% and 5 L, AUG 50MG INJ, NAGPUR 20MG TAB, MNC 10MG CAP, XYZ 50MG/ML INJ") == {}
    # a hyphenated word ends the brand name, so nothing is shortened for it
    assert S.products("ALBUREL-OS 20% INJ 100ML BOTTLE") == {}


@pytest.mark.parametrize("text", [
    "HCG KR Bangalore (hospital code HC05) had 98.42%, and HCG DR (HC06) had 97.10%.",
    "HCG Hospitals, Bhavnagar, hospital code HC22, had 77.00% at ₹19.06 L.",
    BRANDS, KR, TOP_OOF_LIST, TOP_OOF, "HC05 (HCG KR Bangalore) had 98.42% on 12 items.",
])
def test_for_the_ear_never_adds_or_changes_a_figure(text):
    heard = S.speak(S.for_the_ear(text, text))
    assert set(S.spoken_numbers(heard)) <= set(S.spoken_numbers(S.speak(text)))
    assert S.check_figures(heard, text)


def test_speakable_and_has_table_are_public():
    assert S.speakable("ninety-eight point four two percent", "98.42%")
    assert not S.speakable("98.42 percent", "98.42%")
    assert not S.speakable("ninety-eight point four percent", "98.42%")
    assert S.has_table("x\n\n| a | b |\n|---|---|\n| 1 | 2 |") and not S.has_table("a | b")


# ---------- a pack with two strengths (2026-11-29) ----------
# "ALBUMIN 20G 100ML INJ" is 20 grams in 100 millilitres: both strengths are its pack. Before,
# only the first was, and the ear heard "Albumin one hundred millilitres injection".
ALBUMIN = ("In Aug-26 the top brands were:\n1. **ALBUMIN 20G 100ML INJ**: ₹2.10 L\n"
           "2. **DURAFEN 100MG TAB**: ₹1.75 L\n3. **NOVAPLEX 2GM/0.5MG 10ML INJ VIAL**: ₹0.90 L")


def test_a_pack_with_two_strengths_written_apart_is_one_pack():
    assert S.products(ALBUMIN) == {"ALBUMIN": {"20G100MLINJ"}, "DURAFEN": {"100MGTAB"},
                                   "NOVAPLEX": {"2GM/0.5MG10MLINJVIAL"}}
    assert S.for_the_ear("ALBUMIN 20G 100ML INJ had ₹2.10 L.", ALBUMIN) == "ALBUMIN had ₹2.10 L."
    assert S.speak(S.for_the_ear("ALBUMIN 20G 100ML INJ had ₹2.10 L.", ALBUMIN)) == (
        "Albumin had two point one lakh rupees.")
    assert S.for_the_ear("NOVAPLEX 2GM/0.5MG 10ML INJ VIAL: ₹0.90 L", ALBUMIN) == "NOVAPLEX: ₹0.90 L"
    # still one product per pack: the brand written with another pack is said in full
    assert S.for_the_ear("ALBUMIN 20G 50ML INJ had ₹2.10 L.", ALBUMIN) == "ALBUMIN 20G 50ML INJ had ₹2.10 L."
    two = ALBUMIN + "\n4. **ALBUMIN 10G 50ML INJ**: ₹0.40 L"
    assert S._brands(two)[1] == {"ALBUMIN"}
    assert S.for_the_ear("ALBUMIN 20G 100ML INJ had ₹2.10 L.", two) == "ALBUMIN 20G 100ML INJ had ₹2.10 L."


def test_a_figure_after_a_pack_is_never_part_of_it():
    # only a glued strength is: "ALBUMIN 20G 100ML INJ 2 vials" keeps its count, "50MG/ML" is no pack
    assert S.for_the_ear("ALBUMIN 20G 100ML INJ 2 vials", ALBUMIN) == "ALBUMIN 2 vials"
    assert S.products("XYZAB 20G 50MG/ML INJ") == {"XYZAB": {"20G"}}



# ---------- 2026-11-29: the fallback never says a first statement its next one qualifies ----------
QUALIFIED_TABLE = "\n\n| Category | Compliance |\n|---|---|\n| Oncology | 98.10% |"
ONGOLE_FIRST = "Compliance at HCG Ongole in Jul-26 was 96.84%."
ONGOLE_FIRST_SAID = "Compliance at H C G Ongole in July twenty twenty-six was ninety-six point eight four percent."


@pytest.mark.parametrize("second, said", [
    # it opens with a qualifying word, or says the first's amount again with one: both are said
    ("However, this figure is provisional because returns are not yet posted.",
     "However, this figure is provisional because returns are not yet posted."),
    ("The figures exclude returns.", "The figures exclude returns."),
    ("The 96.84% is provisional.", "The ninety-six point eight four percent is provisional."),
])
def test_a_first_statement_its_second_qualifies_is_said_with_it(second, said):
    assert S.build_speech(answer(f"{ONGOLE_FIRST} {second}{QUALIFIED_TABLE}")) == f"{ONGOLE_FIRST_SAID} {said}"


def test_a_qualifying_second_statement_too_long_to_say_says_nothing():
    second = "However, " + "this figure is provisional because the returns of the month are not yet posted " * 3
    assert S.build_speech(answer(f"{ONGOLE_FIRST} {second.strip()}.{QUALIFIED_TABLE}")) == S.CANT_READ


@pytest.mark.parametrize("second", [
    # detail about its own amount, or about its own subject: the first is said alone
    "Oncology compliance was 98.10% after returns.",
    "This means that 96.84% of the drug cost was spent on formulary items, with only ₹7.42 L spent on "
    "out-of-formulary drugs.",
    "These items represent high spend, with ZAVIEDGE alone accounting for 5.63%.",
])
def test_a_second_statement_that_only_adds_detail_leaves_the_first_alone(second):
    assert S.build_speech(answer(f"{ONGOLE_FIRST} {second}{QUALIFIED_TABLE}")) == ONGOLE_FIRST_SAID


def test_what_qualifies_the_first_statement():
    assert S._qualifies("It was ₹8.40 Cr.", "Excluding returns, it was ₹8.20 Cr.")
    assert S._qualifies("It was ₹8.40 Cr.", "But spend rose.")
    assert S._qualifies("It was ₹8.40 Cr.", "The ₹8.40 Cr is net of returns.")
    assert not S._qualifies("It was ₹8.40 Cr.", "Spend was ₹2.10 Cr after returns.")
    assert not S._qualifies("In Jul-26 it was ₹8.40 Cr.", "In Jul-26, spend was ₹2.10 Cr, with only one item.")


# a first statement of 51-70 spoken words whose last clause qualifies it, and one of more
EXCLUDING_FIRST = ("In Jul-26, formulary compliance at HCG Ongole was 96.84%, with oncology at 98.10%, non-oncology "
                   "at 93.60% and the out-of-formulary drug cost at ₹7.42 L across the wards of the hospital, "
                   "excluding returns and credit notes posted after the close.")
EXCLUDING_TOO_LONG = EXCLUDING_FIRST.replace("across the wards of the hospital",
                                             "across the oncology, the non-oncology and the paediatric wards of "
                                             "the hospital, its day-care unit and its two satellite pharmacies in "
                                             "the city")


def test_a_cut_that_would_drop_a_qualifying_clause_is_not_made():
    said = S.build_speech(answer(EXCLUDING_FIRST + QUALIFIED_TABLE))
    assert S.MAX_WORDS < len(said.split()) <= S.MAX_UNCUT_WORDS
    assert said.endswith("excluding returns and credit notes posted after the close.")
    assert len(S._end(S.speak(EXCLUDING_TOO_LONG)).split()) > S.MAX_UNCUT_WORDS
    assert S.build_speech(answer(EXCLUDING_TOO_LONG + QUALIFIED_TABLE)) == S.CANT_READ
    assert S._shorten(S.speak(EXCLUDING_FIRST), S.MAX_WORDS) is None
    assert S.needs_summary(EXCLUDING_FIRST + QUALIFIED_TABLE)


def test_the_uncut_ceiling_is_its_own_and_above_the_spoken_summarys():
    # The fallback reading is unchanged by the shorter spoken summary: a first statement that
    # cannot be cut is still said whole up to 70 words.
    from app.ai import voice_summary as VS
    assert S.MAX_UNCUT_WORDS == 70 > VS.MAX_SUMMARY_SPOKEN_WORDS
