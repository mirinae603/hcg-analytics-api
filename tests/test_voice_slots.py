# tests/test_voice_slots.py — number slots (app/ai/voice_slots.py): which figures of a written
# answer become slots and of what kind, which names that hold digits never do, the view, how a
# summary written with figures becomes slot form (slot_text), how a reply in slot form is parsed
# (every fault it can have) and how its slots are filled and said. Names and figures are made up; real
# hospital names appear only with made-up figures.
from __future__ import annotations

from decimal import Decimal

import pytest

from app.ai import speech as S
from app.ai import voice_slots as V


def slots(text):
    return [(s.text, s.kind, s.family) for s in V.slot_answer(text).slots]


def one(text):
    (slot,) = V.slot_answer(text).slots
    return slot


# =============================================================================================
# A. Extraction
# =============================================================================================
@pytest.mark.parametrize("text, found", [
    ("Spend was ₹16.39 L.", [("₹16.39 L", "F", "rupees")]),
    ("Spend was -₹1.20 Cr.", [("-₹1.20 Cr", "F", "rupees")]),
    ("Compliance was 98.42%.", [("98.42%", "F", "percent")]),
    ("Compliance was 98.42 percent.", [("98.42 percent", "F", "percent")]),
    ("It moved 1.2 pp and 30 bps.", [("1.2 pp", "F", "pp"), ("30 bps", "F", "bps")]),
    ("It moved 1.2 percentage points.", [("1.2 percentage points", "F", "pp")]),
    ("Stock lasts 16 d, or 16 days.", [("16 d", "F", "days"), ("16 days", "F", "days")]),
    ("Turnover was 3.5x.", [("3.5x", "F", "times")]),
    ("Spend was 5 lakh rupees.", [("5 lakh rupees", "F", "rupees")]),
    ("Spend was ₹1.2 Cr – ₹1.5 Cr.", [("₹1.2 Cr – ₹1.5 Cr", "F", "range:rupees")]),
    ("Spend was ₹1–2 Cr.", [("₹1–2 Cr", "F", "range:rupees")]),
    ("Compliance was 95% to 98%.", [("95% to 98%", "F", "range:percent")]),
    ("Compliance rose from 95% to 98%.", [("95%", "F", "percent"), ("98%", "F", "percent")]),
    ("We had 12 out-of-formulary brands.", [("12", "F", "count:brand")]),
    ("We had twelve brands, 5 of the hospitals.", [("twelve", "F", "count:brand"), ("5", "F", "count:hospital")]),
    ("There were 1950 invoices.", [("1950", "F", "count:invoice")]),
    ("We had 3/4 hospitals.", [("3/4", "F", "fraction:hospital")]),
    ("Support is 24/7 and it was 26/08.", [("24/7", "F", "unreadable"), ("26/08", "F", "unreadable")]),
    ("The top 5 brands.", [("5", "N", "rank:brand")]),
    ("The top five brands.", [("five", "N", "rank:brand")]),
    ("It ranked 3rd and came second.", [("3rd", "N", "ordinal"), ("second", "N", "ordinal")]),
    ("In Aug-26 and in August 2026.", [("Aug-26", "P", "month"), ("August 2026", "P", "month")]),
    ("On 2026-08-31, 31-08-2026 and 31 Aug 2026.", [("2026-08-31", "P", "date"), ("31-08-2026", "P", "date"),
                                                    ("31 Aug 2026", "P", "date")]),
    ("It was Aug 26.", [("Aug 26", "P", "date")]),
    ("Over Jun–Aug 2026.", [("Jun–Aug 2026", "P", "window")]),
    ("From June to August 2026.", [("June to August 2026", "P", "window")]),
    ("Between June and August 2026.", [("Between June and August 2026", "P", "window")]),
    ("From May 2026 to July 2026.", [("May 2026", "P", "month"), ("July 2026", "P", "month")]),
    ("In 2025–2026.", [("2025–2026", "P", "window")]),
    ("In 2026.", [("2026", "P", "year")]),
    ("In FY 2026-27 and FY26.", [("FY 2026-27", "P", "fy"), ("FY26", "P", "fy")]),
    ("A 3-month window.", [("3", "P", "length:month")]),
    ("H1 FY 2026-27 and Q2 FY 2026-27.", [("H1", "P", "half"), ("FY 2026-27", "P", "fy"), ("Q2", "P", "quarter"),
                                          ("FY 2026-27", "P", "fy")]),
])
def test_each_family_of_figure(text, found):
    assert slots(text) == found


def test_values_are_at_full_scale_and_signed():
    assert one("Spend was ₹16.39 L.").value == Decimal("1639000")
    assert one("Spend was -₹1.20 Cr.").value == Decimal("-12000000")
    assert one("Spend was 5 lakh rupees.").value == Decimal("500000")
    assert one("We had twelve brands.").value == 12
    assert one("Spend was ₹1–2 Cr.").value is None


def test_months_of_periods():
    assert one("In Aug-26.").months == {(2026, 8)}
    assert one("It was Aug 26.").months == {(None, 8)}
    assert one("Over Nov–Feb 2026.").months == {(2025, 11), (2025, 12), (2026, 1), (2026, 2)}
    assert one("In FY 2026-27.").months == {(2026, m) for m in range(4, 13)} | {(2027, m) for m in (1, 2, 3)}
    assert one("In FY26.").months is None                      # 2025-26 or 2026-27: unknown
    half, _fy = V.slot_answer("H2 FY 2026-27.").slots
    assert half.months == {(2026, 10), (2026, 11), (2026, 12), (2027, 1), (2027, 2), (2027, 3)}
    assert one("In Q3.").months is None                        # no financial year after it


def test_a_period_length_binds_the_window_it_is_given_with():
    length, window = V.slot_answer("Over the last three months (Jun–Aug 2026), spend rose.").slots
    assert (length.family, length.noun, window.family) == ("length:month", "month", "window")
    assert length.months == window.months == {(2026, 6), (2026, 7), (2026, 8)}
    (length,) = V.slot_answer("Over the last three months (Jun–Aug), spend rose.").slots
    assert length.months == {(None, 6), (None, 7), (None, 8)}
    assert one("Over the last three months, spend rose.").months is None


@pytest.mark.parametrize("text", [
    "Compliance at HC05 was high.", "Material 10002345 was short.", "COVID-19 and 5-FU and PD-1 drugs.",
    "ZAVIEDGE 2GM/0.5MG INJ VIAL was the top brand.", "KEYTRUDA 100 MG INJ was costly.",
    "ALBUMIN 20% 100ML INJ was costly.", "Over Jun–Aug the spend rose.", "One of the hospitals led.",
    "The first month and the last month.",
])
def test_names_that_hold_digits_and_words_that_say_no_number_are_never_slots(text):
    slotted = V.slot_answer(text)
    assert slotted.slots == () and slotted.view == text


def test_codes_long_numbers_hyphenated_names_and_products_are_kept_for_reading_the_reply():
    slotted = V.slot_answer("HC05 used 10002345, COVID-19 drugs and ZAVIEDGE 2GM/0.5MG INJ VIAL.")
    assert {"HC05", "10002345", "COVID-19"} <= slotted.masked
    assert ("ZAVIEDGE", "2GM/0.5MG") in slotted.products


def test_a_tables_serial_column_is_text_and_its_rank_column_ordinals():
    serial = V.slot_answer("| # | Brand | Spend |\n|---|---|---|\n| 1 | ALPHA | ₹5.39 L |\n| 2 | BETA | ₹2.10 L |")
    assert [(s.text, s.family) for s in serial.slots] == [("₹5.39 L", "rupees"), ("₹2.10 L", "rupees")]
    numbered = V.slot_answer("| Row | Spend |\n|---|---|\n| 1 | ₹5.39 L |\n| 2 | ₹2.10 L |\n| 3 | ₹1 L |")
    assert [s.family for s in numbered.slots] == ["rupees"] * 3
    ranked = V.slot_answer("| Rank | Brand | Spend |\n|---|---|---|\n| 1 | ALPHA | ₹5.39 L |\n| 2 | BETA | ₹2.10 L |")
    assert [(s.text, s.kind, s.family, s.said) for s in ranked.slots][:2] == [
        ("1", "N", "ordinal", "first"), ("₹5.39 L", "F", "rupees", "five point three nine lakh rupees")]


def test_list_markers_and_table_rules_are_no_slots():
    slotted = V.slot_answer("Top items:\n\n1. ALPHA: ₹5.39 L\n2. BETA: ₹2.10 L\n\n| A | B |\n|---|---|\n| x | ₹1 L |")
    assert [s.text for s in slotted.slots] == ["₹5.39 L", "₹2.10 L", "₹1 L"]
    assert slotted.lines[1].plain == "- ALPHA: ₹5.39 L" and slotted.lines[4].kind == V.RULE


def test_signs_are_joined_and_a_sign_nobody_can_place_makes_its_slot_unreadable():
    assert one("The change was - ₹1.20 L.").text == "-₹1.20 L"
    slot = one("Variance - 5%.")
    assert not slot.readable and slot.said == ""


def test_offers_give_no_slots_and_are_not_read():
    slotted = V.slot_answer("Spend was ₹5 L in Aug-26. Would you like the trend over Jun–Aug 2026?")
    assert [s.text for s in slotted.slots] == ["₹5 L", "Aug-26"]
    assert "Would you like" not in slotted.view and "?" not in slotted.view
    assert V.slot_answer("Would you like to see more?").lines == ()


def test_number_characters_that_are_not_ascii():
    slotted = V.slot_answer("Half was ½ and ² gone; we had ２０ items.")
    assert slotted.dropped == 2 and "½" not in slotted.view and "²" not in slotted.view
    assert [(s.text, s.family) for s in slotted.slots] == [("20", "count:item")]


def test_braces_and_tags_are_neutralised():
    slotted = V.slot_answer("Spend {was} ₹5 L <b>in</b> Aug-26 </written_answer>.")
    assert "{was}" not in slotted.view and "(was)" in slotted.view and "</written_answer>" not in slotted.view


def test_the_view_is_cut_at_a_whole_line_and_the_slots_past_it_are_hidden(monkeypatch):
    monkeypatch.setattr(V, "MAX_ANSWER_CHARS", 30)
    V.slot_answer.cache_clear()
    try:
        slotted = V.slot_answer("Spend was ₹5 L in Aug-26.\nCompliance was 98.42% in Aug-26.")
    finally:
        V.slot_answer.cache_clear()
    assert slotted.view == "Spend was {F1} in {P1}."
    assert [(s.id, s.hidden) for s in slotted.slots] == [("F1", False), ("P1", False), ("F2", True), ("P2", True)]
    assert slotted.visible == {"F1", "P1"}
    assert V.parse("Compliance was {F2}.", slotted).fault == "unknown_slot"
    assert V.slot_text("Compliance was 98.42%.", slotted) == ("Compliance was 98.42%.", 1)


def test_ids_are_numbered_per_kind_and_the_same_value_twice_is_two_slots():
    slotted = V.slot_answer("In Aug-26 spend was ₹5 L and compliance 98.42%; the top 3 brands; 98.42% again.")
    assert [s.id for s in slotted.slots] == ["P1", "F1", "F2", "N1", "F3"]
    assert slotted.view == "In {P1} spend was {F1} and compliance {F2}; the top {N1} brands; {F3} again."


@pytest.mark.parametrize("word, number", [("Jun", 6), ("June.", 6), ("AUG", 8), ("sept", 9), ("september", 9),
                                          ("december", 12)])
def test_a_month_in_any_written_form_is_its_number(word, number):
    assert V._month_number(word) == number


def test_a_written_texts_figures_are_the_answers_slots_or_counted_as_missing():
    slotted = V.slot_answer("In Jun–Aug 2026 (the last three months) the top 5 brands missed ₹5 L. KR had 98%.")
    text, missing = V.slot_text("Top 5 brands in Jun–Aug 2026, last six months, 98% at HC05 {now}.", slotted)
    assert text == "Top {N1} brands in {P1}, last six months, {F2} at HC05 (now)." and missing == 1


def test_a_written_figure_must_have_the_answers_value_scale_and_kind():
    slotted = V.slot_answer("Spend was ₹5.20 L in Aug-26, 12 brands, and compliance 98.42%.")
    assert V.slot_text("Spend was ₹5.20 L in Aug-26.", slotted) == ("Spend was {F1} in {P1}.", 0)
    assert V.slot_text("Spend was ₹5.2 L.", slotted) == ("Spend was {F1}.", 0)        # the same value
    for wrong in ("Spend was ₹5.20 Cr.", "Spend was ₹5 L.", "Compliance was 98.4%.", "Spend in Sep-26."):
        assert V.slot_text(wrong, slotted)[1] == 1, wrong
    # a count is not a percent of the same number, and codes stay as written
    assert V.slot_text("12 brands at HC05 and 10002345.", slotted)[0].startswith("{F2} brands at HC05")


def test_the_same_value_twice_takes_the_answers_slots_in_turn():
    slotted = V.slot_answer("KR spent ₹5 L and HSR spent ₹5 L in Aug-26.")
    assert V.slot_text("KR spent ₹5 L, HSR ₹5 L, and again ₹5 L.", slotted) == \
        ("KR spent {F1}, HSR {F2}, and again {F1}.", 0)


def test_statements_are_read_on_the_plain_text():
    slotted = V.slot_answer("₹5 L was spent in Aug-26. Compliance was 98%.\n\n| A | B |\n|---|---|\n| x | 97% |")
    assert [(s.text, s.statement) for s in slotted.slots] == [("₹5 L", 0), ("Aug-26", 0), ("98%", 1), ("97%", None)]
    lead = V.slot_answer("The top brands by spend were:\nALPHA: ₹5 L\nBETA: ₹4 L")
    assert [s.statement for s in lead.slots] == [0, 1]                 # the lead-in joins its first item


def test_the_answer_is_slotted_once():
    V.slot_answer.cache_clear()
    first, second = V.slot_answer("Spend was ₹5 L."), V.slot_answer("Spend was ₹5 L.")
    assert first is second and V.slot_answer.cache_info().misses == 1
    assert V.slot_answer.cache_parameters()["maxsize"] == V.READINGS_CACHED


# ---------- the invariants (the live shapes are held to them in test_voice_summary.py) ----------
def assert_invariants(answer):
    """(a) the view has no digit, number word or number character outside a slot or a name; (b)
    putting each slot's text back gives the normalised answer; (c) each readable slot's words
    pass the figure check against the answer."""
    slotted = V.slot_answer(answer)
    masked = slotted.view
    for slot in slotted.slots:
        masked = masked.replace("{" + slot.id + "}", " ")
    for name in sorted(slotted.masked, key=len, reverse=True):
        masked = masked.replace(name, " ")
    prose = "\n".join(line for line in masked.split("\n") if not line.startswith("|"))
    assert not any(ch.isdigit() for ch in prose), "(a) a digit outside a slot"
    assert not S.number_word_spans(prose), "(a) a number word outside a slot"
    assert not S._number_char("".join(ch for ch in masked if not ch.isdigit())), "(a) a number character"
    for k, line in enumerate(slotted.lines):
        filled = line.text
        for slot in slotted.slots:
            if slot.line == k:
                filled = filled.replace("{" + slot.id + "}", slot.text, 1)
        assert filled == line.plain, "(b) the view gives back the answer"
    for slot in slotted.slots:
        if slot.readable:
            assert S.speakable(slot.said, answer), "(c) " + slot.id


def test_the_invariants_hold_for_every_answer_here():
    for answer in ("In Aug-26 HC05 spent ₹5 L on ZAVIEDGE 2GM/0.5MG INJ VIAL across twelve brands, the top 3 of them.",
                   "Over the last three months (Jun–Aug 2026):\n- Jun 2026: ₹1 L\n- Jul 2026: ₹2 L",
                   "| # | Hospital | Compliance |\n|---|---|---|\n| 1 | KR | 98.42% |\n| 2 | DR | 97.10% |",
                   ANSWER):
        assert_invariants(answer)


# =============================================================================================
# B. Parsing a reply
# =============================================================================================
ANSWER = ("In Aug-26, HCG KR, Bangalore (HC05) had 12 out-of-formulary brands; the top 3 brands missed ₹5.39 L, "
          "and compliance was 98.42%, from 97.10% in Jul-26, up 1.32 pp over the last three months (Jun–Aug 2026). "
          "ZAVIEDGE 2GM/0.5MG INJ VIAL led. It ranked 2nd. Spend doubled.")
SLOTTED = V.slot_answer(ANSWER)


def parse(text):
    return V.parse(text, SLOTTED)


def test_the_answer_used_for_parsing():
    assert [(s.id, s.text) for s in SLOTTED.slots] == [
        ("P1", "Aug-26"), ("F1", "12"), ("N1", "3"), ("F2", "₹5.39 L"), ("F3", "98.42%"), ("F4", "97.10%"),
        ("P2", "Jul-26"), ("F5", "1.32 pp"), ("P3", "three"), ("P4", "Jun–Aug 2026"), ("N2", "2nd")]


def test_loose_tokens_are_made_canonical():
    reply = parse("Compliance was { f 03 } in {p1}.")
    assert reply.fault is None and reply.text == "Compliance was {F3} in {P1}."
    assert [u.id for u in reply.uses] == ["F3", "P1"]


@pytest.mark.parametrize("text", ["Compliance was F3.", "Compliance was [F3].", "Compliance was (F3).",
                                  "Compliance was <F3>.", "Compliance was {F}.", "Compliance was {X1}.",
                                  "{F1}s were out.", "a {P3}-month window", "{F3}/{F4} was it",
                                  "Change was -{F5}."])
def test_a_slot_not_written_as_shown_is_malformed(text):
    assert parse(text).fault == "malformed_slot"


def test_a_bare_code_the_answer_writes_is_a_name_unless_it_is_a_slot_id():
    answer = "Unit B12 had compliance of 98.42%."
    assert V.parse("Unit B12 had {F1}.", V.slot_answer(answer)).fault is None
    assert V.parse("Unit F1 had {F1}.", V.slot_answer("Unit F1 had compliance of 98.42%.")).fault == "malformed_slot"


@pytest.mark.parametrize("text", ["Compliance was {F9}.", "It was {N7}."])
def test_a_slot_the_answer_does_not_show_is_unknown(text):
    assert parse(text).fault == "unknown_slot"


def test_a_free_number_is_rejected_with_its_hint():
    reply = parse("In 2026 compliance was {F3} at 98.42%.")
    assert reply.fault == "free_number" and reply.items == ('"2026"', '"98.42%" -> {F3}')


def test_codes_and_packs_the_answer_writes_pass_and_others_are_free_numbers():
    assert parse("HCG KR (HC05) had {F3}.").fault is None
    assert parse("HCG KR (HC09) had {F3}.").fault == "free_number"
    assert parse("ZAVIEDGE 2GM/0.5MG INJ VIAL led with {F2}.").fault is None
    assert parse("ZAVIEDGE 2GM/0.5MG led with {F2}.").fault is None          # form words left out
    assert parse("ZAVIEDGE 4GM INJ VIAL led with {F2}.").fault == "free_number"


@pytest.mark.parametrize("text", ["Five brands missed {F2}.", "Twenty-six brands missed {F2}.",
                                  "Twelve hundred brands missed {F2}.", "A dozen brands missed {F2}.",
                                  "It was {F2}, lakhs of it.", "A hundred brands missed {F2}.",
                                  "A crore was {F2}.", "It grew fourfold to {F2}.", "Spend was nil and {F2}.",
                                  "Spend was ½ of {F2}.", "Spend was ２０ and {F2}.",
                                  "It was the second-highest at {F2}."])
def test_number_words_and_number_characters_are_free_numbers(text):
    assert parse(text).fault == "free_number"


def test_a_multiple_is_a_free_number_unless_the_answer_writes_that_word():
    assert parse("Spend doubled to {F2}.").fault is None              # ANSWER says "Spend doubled."
    assert parse("Spend Doubled to {F2}.").fault is None
    assert parse("Spend tripled to {F2}.").fault == "free_number"
    assert parse("Spend was twice {F2}.").items == ('"twice"',)
    assert parse("Spend was double {F2}.").fault == "free_number"     # the answer's word only, as written
    hidden = V.slot_answer("Spend was ₹5 L in Aug-26.\n\n" + "x" * V.MAX_ANSWER_CHARS + "\n\nSpend doubled.")
    assert V.parse("Spend doubled to {F1}.", hidden).fault == "free_number"     # only a line the summary may use


@pytest.mark.parametrize("text, kept", [
    ("Compliance was {F3}%.", "Compliance was {F3}."),
    ("Missed ₹{F2} in all.", "Missed {F2} in all."),
    ("Missed {F2} rupees.", "Missed {F2}."),
    ("Missed {F2} L.", "Missed {F2}."),
    ("Missed {F2} lakh.", "Missed {F2}."),
    ("In August {P1}, it was {F3}.", "In {P1}, it was {F3}."),
    ("Up {F5} pp.", "Up {F5}."),
])
def test_a_units_said_twice_is_said_once(text, kept):
    reply = parse(text)
    assert reply.fault is None and reply.text == kept


@pytest.mark.parametrize("text", ["Missed {F2} crore.", "Compliance was ₹{F3}.", "Missed {F2}%.",
                                  "It was minus {F5}.", "It was plus {F5}.", "In June {P1} it was {F3}.",
                                  "Across {F1} times.", "Up {F5}%."])
def test_another_unit_scale_sign_or_month_beside_a_slot_is_a_slot_unit(text):
    assert parse(text).fault == "slot_unit"


@pytest.mark.parametrize("text", ["The top {F1} brands.", "The top {P1} brands.", "{N1} brands missed {F2}.",
                                  "There were {F1} in all.", "There were {F1} hospitals.", "Over {P3} weeks.",
                                  "In {P1} brands missed {F2}.", "Brand {N2} missed {F2}."])
def test_a_slot_used_as_another_kind_of_number_is_a_slot_kind(text):
    assert parse(text).fault == "slot_kind"


@pytest.mark.parametrize("text", ["There were {F1} brands.", "There were {F1} out-of-formulary brands.",
                                  "The top {N1} brands missed {F2}.", "Over the last {P3} months ({P4}).",
                                  "It ranked {N2}.", "It came {N2} highest."])
def test_each_slot_used_as_its_kind_passes(text):
    assert parse(text).fault is None


def test_a_slot_used_twice_is_two_uses_of_one_slot():
    reply = parse("Compliance was {F3}, and {F3} again.")
    assert [u.id for u in reply.uses] == ["F3", "F3"] and len({u.id for u in reply.uses}) == 1


# =============================================================================================
# Rendering
# =============================================================================================
def test_each_slot_is_said_on_its_own_with_nothing_next_to_it_changing_it():
    answer = "Spend was ₹12 in Aug 2026, and 1950 invoices."
    slotted = V.slot_answer(answer)
    rendered = V.render(V.parse("spend was {F1} {P1}, across {F2} invoices.", slotted), slotted, answer)
    assert rendered.written == "Spend was ₹12 Aug 2026, across 1950 invoices."
    assert rendered.spoken == ("Spend was twelve rupees August twenty twenty-six, across one thousand nine hundred "
                               "fifty invoices.")
    assert S.speakable(rendered.spoken, answer)


def test_the_words_written_are_counted_for_the_ear():
    answer = "HCG Hospitals, Bhavnagar (hospital code HC22) missed ₹5.39 L on ZAVIEDGE 2GM/0.5MG INJ VIAL."
    slotted = V.slot_answer(answer)
    rendered = V.render(V.parse("HCG Hospitals, Bhavnagar (hospital code HC22) missed {F1} on ZAVIEDGE 2GM/0.5MG "
                                "INJ VIAL.", slotted), slotted, answer)
    assert rendered.ear_words == len("HCG Hospitals, Bhavnagar missed ₹5.39 L on ZAVIEDGE.".split())
    assert rendered.spoken == ("H C G Hospitals, Bhavnagar missed five point three nine lakh rupees on Zaviedge.")


def test_the_limits_are_named():
    assert V.MAX_ANSWER_CHARS == 4000 and V.COUNT_NOUN_REACH == 3 and V.MAX_SLOT_USES == 32


# =============================================================================================
# Review of 2026-11-30
# =============================================================================================
@pytest.mark.parametrize("text", [
    "Spend quadrupled to {F2}.", "Spend quintupled to {F2}.", "Spend sextupled to {F2}.",
    "Spend was in the single-digit lakhs, at {F2}.", "Spend was double-digit, at {F2}.",
    "It was one in a trillion at {F2}.", "Compliance was in the nineties, at {F3}.",
    "Spend was {F2} across a couple of brands.", "Spend was {F2}, a few percent.", "Spend was {F2} on both brands.",
    "Spend was {F2} over a fortnight.", "Spend was {F2} over the last decade.", "Spend was {F2} per mille.",
    "A majority of brands missed {F2}.", "A minority of brands missed {F2}.", "A pair of brands missed {F2}.",
    "A handful of brands missed {F2}.", "Hundreds of brands missed {F2}.", "Thousands missed {F2}.",
])
def test_number_phrases_are_free_numbers(text):
    assert parse(text).fault == "free_number"


def test_both_as_in_both_this_and_that_is_no_number():
    answer = "HCG Jaipur and HCG Indore each had compliance of 84.10%."
    assert V.parse("Both HCG Jaipur and HCG Indore had {F1}.", V.slot_answer(answer)).fault is None


def test_a_long_number_before_a_count_noun_is_a_figure_and_a_code_only_after_a_code_word():
    answer = ("In Aug-26 at HCG Jaipur, ALPHAMAB 100MG INJ used 12500 vials costing ₹5.20 L, and BETAMAB 50MG INJ "
              "used 30000 vials costing ₹3.10 L. Material 10002345 was short.")
    slotted = V.slot_answer(answer)
    assert [(s.text, s.family) for s in slotted.slots if s.kind == "F"] == [
        ("12500", "count:vial"), ("₹5.20 L", "rupees"), ("30000", "count:vial"), ("₹3.10 L", "rupees")]
    assert "10002345" in slotted.masked and slotted.slot("F1").said == "twelve thousand five hundred"
    assert V.parse("ALPHAMAB 100MG INJ used {F1} vials costing {F2}.", slotted).fault is None
    assert V.parse("ALPHAMAB 100MG INJ used 30000 vials costing {F2}.", slotted).fault == "free_number"
    assert V.parse("Material 10002345 was short.", slotted).fault is None
    assert V.parse("ALPHAMAB 100MG INJ used 10002345 vials.", slotted).fault == "free_number"


def test_a_tables_quantity_column_is_figures_and_its_code_column_text():
    table = ("| Material code | Brand | Qty |\n|---|---|---|\n| 10002345 | ALPHAMAB | 12500 |\n"
             "| 10002346 | BETAMAB | 30000 |")
    slotted = V.slot_answer(table)
    assert [s.text for s in slotted.slots] == ["12500", "30000"]
    assert {"10002345", "10002346"} <= slotted.masked
    assert V.parse("Material code 10002345 had {F1}.", slotted).fault is None
    assert V.parse("ALPHAMAB used 10002345.", slotted).fault == "free_number"


@pytest.mark.parametrize("char", ["", "", "\U000f0000", "﷐"])
def test_a_private_use_or_unassigned_character_is_a_format_fault(char):
    reply = parse(f"Spend was {{F2}} and {char} in {{P1}}.")
    assert reply.fault == "format"


@pytest.mark.parametrize("text", ["Spend was {F2}—a total.", "Spend was {F2} – a total.", "It was—{F2}—a total.",
                                  "{P1}'s spend was {F2}.", "{P1}’s spend was {F2}."])
def test_a_dash_beside_a_slot_and_a_periods_possessive_are_well_formed(text):
    assert parse(text).fault is None


def test_a_hyphen_glued_to_a_word_and_an_amounts_possessive_stay_malformed():
    assert parse("a {P3}-month window").fault == "malformed_slot"
    assert parse("{F2}'s share").fault == "malformed_slot"
