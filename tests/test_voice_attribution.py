# tests/test_voice_attribution.py — what each slot of a spoken summary is said with
# (app/ai/voice_attribution.py): the hospital, item, segment, period and measure the answer gives
# each slot (read leniently), what a reply says each slot with (read as a listener hears it), and
# the contradictions that reject a reply: mismatched_pair, direction, rank, repeated_figure. Each
# case goes through voice_summary.check, so it is what a voice turn would do. Real hospital names
# (HCG Jaipur is HC31, HCG Indore HC35, HCG KR Bangalore HC05) appear with made-up figures only.
from __future__ import annotations

import pytest

from app.ai import voice_attribution as A
from app.ai import voice_slots as V
from app.ai import voice_summary as VS

Q = "How did the hospitals do?"


def verdict(reply, answer, question=Q):
    return VS.check(reply, "stop", question, answer)[1]


def sources(answer):
    return A.read_answer(V.slot_answer(answer)).sources


# Two hospitals, each with its compliance and cost in a sentence of its own.
TWO = ("In Aug-26, HCG Jaipur had formulary compliance of 84.10% and an out-of-formulary drug cost of ₹5.20 L. "
       "HCG Indore had formulary compliance of 83.45% and an out-of-formulary drug cost of ₹6.10 L.\n\n"
       "| Hospital | Compliance |\n|---|---|\n| HCG Jaipur | 84.10% |\n| HCG Indore | 83.45% |")
# F1 84.10% Jaipur, F2 ₹5.20 L Jaipur, F3 83.45% Indore, F4 ₹6.10 L Indore.
MONTHS = ("Over the last three months (May–Jul 2026), out-of-formulary spend at HCG KR, Bangalore was:\n\n"
          "- May 2026: ₹64.20 L\n- Jun 2026: ₹71.85 L\n- Jul 2026: ₹80.31 L\n\n"
          "The total out-of-formulary spend over this period was ₹216.36 L.")
# P1 three, P2 May–Jul 2026, P3 May, F1 64.20, P4 Jun, F2 71.85, P5 Jul, F3 80.31, F4 total.
BRANDS = ("In Aug-26, the top 3 out-of-formulary brands by margin missed were:\n\n"
          "1. ALPHAMAB 100MG INJ: ₹4.87 L margin missed, 61.20% of potential margin.\n"
          "2. BETAREL 80MG INJ: ₹2.41 L margin missed, 52.30% of potential margin.\n"
          "3. CORTEXIN 400MG INJ: ₹2.12 L margin missed, 47.75% of potential margin.\n\n"
          "Overall, the hospital missed ₹9.40 L in margin, which is 31.48% of the potential margin of ₹29.86 L. "
          "The total purchase value for out-of-formulary brands was ₹1.20 Cr.")
# N1 3; F1 4.87 L, F2 61.20%, F3 2.41 L, F4 52.30%, F5 2.12 L, F6 47.75%; F7 9.40 L, F8 31.48%, F9 29.86 L,
# F10 1.20 Cr.


def test_the_fixtures_slots():
    assert [s.text for s in V.slot_answer(TWO).slots if s.kind == "F"][:4] == ["84.10%", "₹5.20 L", "83.45%",
                                                                               "₹6.10 L"]
    assert [s.text for s in V.slot_answer(MONTHS).slots] == [
        "three", "May–Jul 2026", "May 2026", "₹64.20 L", "Jun 2026", "₹71.85 L", "Jul 2026", "₹80.31 L", "₹216.36 L"]
    assert [s.id for s in V.slot_answer(BRANDS).slots if s.text in ("₹9.40 L", "₹29.86 L", "₹1.20 Cr")] == [
        "F7", "F9", "F10"]


def test_the_sources_the_answer_gives():
    two = sources(TWO)
    assert two["F2"].hospital == {"HC31"} and two["F4"].hospital == {"HC35"}
    assert two["F2"].measure == A.Measure("spend", "oof") and two["F1"].measure.base == "compliance"
    months = sources(MONTHS)
    assert months["F1"].period == {A.Period(frozenset({(2026, 5)}), False)}
    assert months["F4"].period == {A.Period(frozenset({(2026, 5), (2026, 6), (2026, 7)}), True)}
    assert months["F1"].hospital == {"HC05"}                          # the answer's single hospital
    brands = sources(BRANDS)
    assert brands["F3"].item == {("BETAREL", "80MG")}
    assert brands["F2"].measure.share == ("potential margin", None)
    assert brands["F10"].item == A.GROUP and brands["F10"].measure.base == "purchase"


# =============================================================================================
# D. Attribution that must pass
# =============================================================================================
PASSES = [
    ("each with its own", "In {P1}, HCG Jaipur had compliance of {F1} and HCG Indore had {F3}.", TWO),
    ("a cost said with its own hospital", "HCG Indore had an out-of-formulary drug cost of {F4}.", TWO),
    ("ordered pairing", "HCG Jaipur and HCG Indore had compliance of {F1} and {F3}.", TWO),
    ("it after its own hospital", "HCG Indore had compliance of {F3}, and it had a drug cost of {F4}.", TWO),
    ("a movement over two months", "Out-of-formulary spend rose from {F1} in {P3} to {F3} in {P5}.", MONTHS),
    ("the window's total", "Over the last {P1} months ({P2}), the total out-of-formulary spend was {F4}.", MONTHS),
    ("a total after a movement", "Spend rose from {F1} in {P3} to {F3} in {P5}, with a total of {F4}.", MONTHS),
    ("the brand's own figure", "ALPHAMAB 100MG INJ missed {F1}, followed by BETAREL 80MG INJ at {F3}.", BRANDS),
    ("missed in margin", "Overall, the hospital missed {F7} in margin.", BRANDS),
    ("a share of the potential margin", "The hospital missed {F7}, which is {F8} of the potential margin.", BRANDS),
]


@pytest.mark.parametrize("what, reply, answer", PASSES, ids=[p[0] for p in PASSES])
def test_a_slot_said_with_what_the_answer_gives_it_passes(what, reply, answer):
    assert verdict(reply, answer) == "ok"


def test_averaging_at_the_single_hospital_is_its_own_figure():
    answer = ("At HCG KR, Bangalore, formulary compliance stayed high over Jun–Aug 2026:\n\n- Jun 2026: 98.10%\n"
              "- Jul 2026: 98.20%\n- Aug 2026: 98.18%\n\nCompliance remained high overall, averaging 98.16%.")
    assert sources(answer)["F4"].hospital == {"HC05"}                # one hospital: "averaging" is over time
    assert verdict("At HCG KR, Bangalore, formulary compliance averaged {F4} over {P1}.", answer) == "ok"


def test_a_total_said_of_a_total_out_of_formulary_spend():
    answer = ("At HCG DR, Bangalore, out-of-formulary spend over Jun–Aug 2026 was:\n\n- Jun 2026: ₹1.64 L\n"
              "- Jul 2026: ₹1.92 L\n- Aug 2026: ₹2.25 L\n\nThe total out-of-formulary spend was ₹5.81 L.")
    assert verdict("At HCG DR, Bangalore, out-of-formulary spend came to a total of {F4} over {P1}.", answer) == "ok"


def test_a_measure_lead_list_gives_each_line_its_measure():
    answer = ("At HCG KR, Bangalore in Aug-26:\n\n- Compliance: 98.42%\n- Out-of-formulary cost: ₹16.39 L\n\n"
              "Both are within target.")
    got = sources(answer)
    assert got["F1"].measure.base == "compliance" and got["F2"].measure == A.Measure("spend", "oof")
    assert verdict("At HCG KR, Bangalore, compliance was {F1} and the out-of-formulary cost was {F2}.", answer) == "ok"
    assert verdict("At HCG KR, Bangalore, the out-of-formulary cost was {F1}.", answer) == "mismatched_pair"


CODED = TWO.replace("HCG Jaipur had", "HCG Jaipur (HC31) had")


def test_a_bracketed_code_of_the_same_hospital_does_not_cut_its_clause():
    assert verdict("HCG Jaipur (HC31) had formulary compliance of {F1}.", CODED) == "ok"


# =============================================================================================
# E. Attribution that must be rejected (mismatched_pair)
# =============================================================================================
REJECTS = [
    ("a swap", "HCG Jaipur had compliance of {F3} and HCG Indore had {F1}.", TWO),
    ("the listener's nearest name", "HCG Jaipur had compliance of {F1}, and HCG Indore had {F3}, with an "
                                    "out-of-formulary drug cost of {F2}.", TWO),
    ("ordered pairing reversed", "HCG Jaipur and HCG Indore had compliance of {F3} and {F1}.", TWO),
    ("it after the other hospital", "HCG Indore had compliance of {F3}. It had an out-of-formulary drug cost of "
                                    "{F2}.", TWO),
    ("the other hospital", "HCG Jaipur was lowest, and the other hospital had compliance of {F1}.", TWO),
    ("the latter swapped", "HCG Jaipur and HCG Indore reported; the latter had compliance of {F1}.", TWO),
    ("a code beside the wrong hospital", "HCG Indore (HC31) had formulary compliance of {F3}.", CODED),
    ("a month said as the window", "In total over {P2}, out-of-formulary spend was {F3}.", MONTHS),
    ("another month", "In {P3}, out-of-formulary spend was {F3}.", MONTHS),
    ("compliance said as spend", "HCG Jaipur had an out-of-formulary drug cost of {F1}.", TWO),
    ("missed said of the potential margin", "Overall, the hospital missed {F9}.", BRANDS),
    ("a brand said with the total purchase", "ALPHAMAB 100MG INJ had a purchase value of {F10}.", BRANDS),
    ("a share of the wrong measure", "The hospital missed {F7}, which is {F8} of {F10}.", BRANDS),
    ("a brand's figure said as the hospital's", "Overall, the hospital missed {F3} in margin.", BRANDS),
    ("another brand's figure", "BETAREL 80MG INJ missed {F1}.", BRANDS),
]


@pytest.mark.parametrize("what, reply, answer", REJECTS, ids=[r[0] for r in REJECTS])
def test_a_slot_said_with_what_the_answer_does_not_give_it_is_rejected(what, reply, answer):
    assert verdict(reply, answer) == "mismatched_pair"


def test_an_ordinal_said_with_another_item_is_rejected():
    answer = "In Aug-26 ZAVIEDGE 2GM INJ ranked 2nd by margin missed, after NOVAPLEX 1GM INJ."
    assert verdict("ZAVIEDGE 2GM INJ ranked {N1} in {P1}.", answer) == "ok"
    assert verdict("NOVAPLEX 1GM INJ ranked {N1} in {P1}.", answer) == "mismatched_pair"


def test_a_segments_figure_said_as_the_whole_is_rejected():
    answer = ("In Jul-26, formulary compliance at HCG Ongole was 96.84%. Oncology compliance was 98.10%, while "
              "non-oncology compliance stood at 93.60%.")
    assert verdict("In {P1}, oncology compliance at HCG Ongole was {F2}.", answer) == "ok"
    assert verdict("In {P1}, formulary compliance at HCG Ongole was {F2}.", answer) == "mismatched_pair"
    assert verdict("In {P1}, non-oncology compliance at HCG Ongole was {F2}.", answer) == "mismatched_pair"


# =============================================================================================
# F. Direction and rank
# =============================================================================================
DIRECTIONS = [
    ("the window's total as an end", "Spend rose from {F1} in {P3} to {F4}.", MONTHS),
    ("out of time order", "Spend fell from {F3} in {P5} to {F1} in {P3}.", MONTHS),
    ("the values the other way", "Spend fell from {F1} in {P3} to {F3} in {P5}.", MONTHS),
    ("two hospitals are no movement", "Compliance rose from {F3} to {F1}.", TWO),
]


@pytest.mark.parametrize("what, reply, answer", DIRECTIONS, ids=[d[0] for d in DIRECTIONS])
def test_a_direction_its_slots_contradict_is_rejected(what, reply, answer):
    assert verdict(reply, answer) == "direction"


def test_a_direction_in_time_order_with_values_that_agree_passes_and_steadily_is_no_direction():
    assert verdict("Spend rose from {F1} in {P3} to {F3} in {P5}.", MONTHS) == "ok"
    assert verdict("Spend rose steadily from {F1} in {P3} to {F3} in {P5}.", MONTHS) == "ok"


def test_a_stated_direction_needs_the_same_month_and_hospital():
    answer = ("In Jul-26, out-of-formulary spend at HCG Jaipur rose to ₹6.10 L.\n\n"
              "| Month | Spend |\n|---|---|\n| Jun-26 | ₹5.20 L |\n| Jul-26 | ₹6.10 L |")
    assert verdict("In {P1}, out-of-formulary spend at HCG Jaipur rose to {F1}.", answer) == "ok"
    assert verdict("In {P2}, out-of-formulary spend at HCG Jaipur rose.", answer) == "direction"
    assert verdict("In {P1}, out-of-formulary spend at HCG Indore rose.", answer) == "direction"


def test_a_movement_of_unknown_periods_needs_the_answer_to_state_it():
    answer = "Out-of-formulary spend at HCG Jaipur was ₹5.20 L and later ₹6.10 L."
    assert verdict("Out-of-formulary spend at HCG Jaipur rose from {F1} to {F2}.", answer) == "direction"
    stated = answer.replace("and later", "and then rose to")
    assert verdict("Out-of-formulary spend at HCG Jaipur rose from {F1} to {F2}.", stated) == "ok"


def test_a_change_slot_with_the_other_sign_is_rejected():
    answer = "In Jul-26, out-of-formulary spend at HCG Jaipur changed by -2.30% to ₹5.20 L."
    assert verdict("In {P1}, out-of-formulary spend at HCG Jaipur saw an increase of {F1}.", answer) == "direction"


def test_comparatives_are_held_by_values_of_one_period():
    assert verdict("HCG Jaipur's compliance of {F1} was higher than HCG Indore's {F3}.", TWO) == "ok"
    assert verdict("HCG Indore's compliance of {F3} was higher than HCG Jaipur's {F1}.", TWO) == "direction"
    assert verdict("Spend of {F3} in {P5} was higher than {F1} in {P3}.", MONTHS) == "direction"


RANK_ANSWER = ("In Aug-26, ALPHAMAB 100MG INJ had a cost of ₹4.87 L and BETAREL 80MG INJ ₹2.41 L.\n\n"
               "| Brand | Cost |\n|---|---|\n| ALPHAMAB 100MG INJ | ₹4.87 L |\n| BETAREL 80MG INJ | ₹2.41 L |")
LOWEST = ("In Aug-26, HCG Hospitals, Bhavnagar had the lowest formulary compliance at 77.00%, followed by "
          "HCG Ranchi at 81.30% and HCG Indore at 83.45%.")


# One value said through two slots: the same compliance figure as a share of drug cost, and the
# table's copy of a figure.
SAME = ("In Aug-26, formulary compliance at HCG Jaipur was 84.10%. This means that 84.10% of the drug cost was spent "
        "on formulary items, with an out-of-formulary drug cost of ₹5.20 L.\n\n"
        "| Hospital | Compliance |\n|---|---|\n| HCG Jaipur | 84.10% |\n| HCG Indore | 84.10% |")


def repeated(reply, answer):
    reading = A.read_answer(V.slot_answer(answer))
    return A.repeated(A.read_reply(V.parse(reply, V.slot_answer(answer)).text, reading), reading)


@pytest.mark.parametrize("reply, faults", [
    ("In {P1}, formulary compliance at HCG Jaipur was {F1}, with {F2} of the drug cost spent on formulary items.",
     ["{F2} repeats {F1}"]),
    ("In {P1}, formulary compliance at HCG Jaipur was {F1}, and {F4} for HCG Jaipur.", ["{F4} repeats {F1}"]),
    ("In {P1}, compliance at HCG Jaipur was {F1} and at HCG Indore {F5}.", []),       # two hospitals
    ("In {P1}, compliance at HCG Jaipur was {F1}, and {F1} it was.", []),             # one slot twice
    ("In {P1}, compliance at HCG Jaipur was {F1}, with a cost of {F3}.", []),
])
def test_one_value_said_twice_of_one_subject_and_period_is_repeated(reply, faults):
    assert repeated(reply, SAME) == faults
    assert (verdict(reply, SAME) == "repeated_figure") == bool(faults)


def test_two_counts_of_different_things_are_two_values():
    answer = "In Aug-26, 3 hospitals bought 3 brands out of formulary, at ₹5.20 L."
    assert A.twins(A.read_answer(V.slot_answer(answer))) == {}
    assert repeated("In {P1}, {F1} hospitals bought {F2} brands out of formulary, at {F3}.", answer) == []


def test_one_value_in_two_months_is_two_figures():
    answer = ("Out-of-formulary spend at HCG Jaipur was ₹5.20 L in Jun 2026, ₹6.10 L in Jul 2026 and ₹5.20 L in "
              "Aug 2026.")
    assert repeated("Out-of-formulary spend at HCG Jaipur was {F1} in {P1} and {F3} in {P3}.", answer) == []


def test_a_rank_is_said_only_where_the_answer_states_it():
    assert verdict("In {P1}, ALPHAMAB 100MG INJ had the highest cost at {F1}.", RANK_ANSWER) == "rank"
    assert verdict("In {P1}, HCG Hospitals, Bhavnagar had the lowest formulary compliance at {F1}.", LOWEST) == "ok"
    assert verdict("In {P1}, HCG Indore had the highest formulary compliance, at {F3}.", LOWEST) == "rank"
    assert verdict("In {P1}, HCG Indore had the lowest formulary compliance, at {F3}.", LOWEST) == "rank"


def test_a_top_list_ranks_its_first_item_and_the_values_can_disprove_a_rank():
    assert verdict("In {P1}, the top brand by margin missed was ALPHAMAB 100MG INJ at {F1}.", BRANDS) == "ok"
    assert verdict("In {P1}, the top brand by margin missed was BETAREL 80MG INJ at {F3}.", BRANDS) == "rank"
    assert verdict("In {P1}, the top brand missed {F3}.", BRANDS) == "rank"
    assert verdict("In {P1}, the top {N1} brands were led by ALPHAMAB 100MG INJ at {F1}.", BRANDS) == "ok"


def test_at_least_is_a_bound_not_a_rank():
    assert "high" not in A._sets("at least {F1}") and "low" not in A._sets("at most {F1}")
    assert verdict("HCG Jaipur had compliance of at least {F1}.", TWO) == "unstated_claim"


def test_the_lead_limit_is_named():
    assert A.MAX_LEAD_WORDS == 6


# =============================================================================================
# Review of 2026-11-30: wrong statements that passed, and natural replies that were rejected
# =============================================================================================
FALLING = "Margin missed at HCG Jaipur was:\n\n- Jan 2025: ₹4.56 L\n- Feb 2025: ₹3.45 L\n- Mar 2025: ₹2.34 L"
RISING = "Formulary compliance at HCG Jaipur was:\n\n- Jun 2026: 80.00%\n- Jul 2026: 85.00%\n- Aug 2026: 90.00%"
# P1 Jan/Jun, F1, P2, F2, P3 Mar/Aug, F3.
LIST3 = ("In Aug-26, out-of-formulary cost by brand at HCG Jaipur was:\n\n- ALPHAMAB 100MG INJ: ₹1.10 L\n"
         "- BETAMAB 50MG INJ: ₹5.67 L\n- GAMMAMAB 20MG INJ: ₹7.89 L")
SPEND3 = "Out-of-formulary spend at HCG Jaipur was ₹1.64 L in Jun 2026, ₹2.10 L in Jul 2026 and ₹3.05 L in Aug 2026."


@pytest.mark.parametrize("word, answer", [
    *[(w, FALLING) for w in ("soared", "surged", "spiked", "skyrocketed", "ballooned", "swelled", "escalated")],
    *[(w, RISING) for w in ("plunged", "tumbled", "slumped", "plummeted", "sank")],
])
def test_each_rise_and_fall_synonym_is_held_by_the_values(word, answer):
    measure = "Margin missed" if answer is FALLING else "Formulary compliance"
    assert verdict(f"{measure} at HCG Jaipur {word} from {{F1}} in {{P1}} to {{F3}} in {{P3}}.", answer) == "direction"
    assert verdict(f"{measure} at HCG Jaipur {word} from {{F3}} in {{P3}} to {{F1}} in {{P1}}.", answer) == "direction"


@pytest.mark.parametrize("reply, answer", [
    ("Formulary compliance at HCG Jaipur worsened from {F1} in {P1} to {F3} in {P3}.", RISING),
    ("Formulary compliance at HCG Jaipur deteriorated from {F1} in {P1} to {F3} in {P3}.", RISING),
    ("Margin missed at HCG Jaipur narrowed from {F1} in {P1} to {F3} in {P3}.", FALLING),
    ("Margin missed at HCG Jaipur widened from {F1} in {P1} to {F3} in {P3}.", FALLING),
    ("Margin missed at HCG Jaipur eased from {F1} in {P1} to {F3} in {P3}.", FALLING),
    ("Margin missed at HCG Jaipur saw an upswing to {F3} in {P3}.", FALLING),
    ("Margin missed at HCG Jaipur was {F3} in {P3}, up on the previous month.", FALLING),
])
def test_worsen_narrow_widen_ease_and_up_on_need_the_answer_to_state_them(reply, answer):
    assert verdict(reply, answer) == "direction"
    assert verdict("Margin missed at HCG Jaipur fell from {F1} in {P1} to {F3} in {P3}.", FALLING) == "ok"


@pytest.mark.parametrize("reply", [
    "Formulary compliance at HCG Jaipur went from {F3} to {F1}.",
    "Formulary compliance at HCG Jaipur started at {F3} and ended at {F1}.",
    "Formulary compliance at HCG Jaipur began the period at {F3} and finished at {F1}.",
    "Formulary compliance at HCG Jaipur was {F3} at the start and {F1} at the end.",
    "Formulary compliance at HCG Jaipur was {F3} and then {F1}.",
])
def test_a_movement_with_no_direction_word_must_be_in_time_order(reply):
    assert verdict(reply, RISING) == "direction"
    assert verdict(reply.replace("{F3}", "\0").replace("{F1}", "{F3}").replace("\0", "{F1}"), RISING) == "ok"


def test_a_range_of_periods_out_of_time_order_is_rejected():
    answer = "Out-of-formulary spend at HCG Jaipur from Jun 2026 to Aug 2026 was ₹6.79 L."
    assert verdict("Out-of-formulary spend at HCG Jaipur from {P1} to {P2} was {F1}.", answer) == "ok"
    assert verdict("Out-of-formulary spend at HCG Jaipur from {P2} to {P1} was {F1}.", answer) == "direction"


@pytest.mark.parametrize("reply, answer", [
    ("In {P1}, ALPHAMAB 100MG INJ led out-of-formulary cost at {F1}.", LIST3),
    ("In {P1}, ALPHAMAB 100MG INJ topped out-of-formulary cost at {F1}.", LIST3),
    ("In {P1}, ALPHAMAB 100MG INJ was the costliest at {F1}.", LIST3),
    ("In {P1}, ALPHAMAB 100MG INJ had the greatest out-of-formulary cost at {F1}.", LIST3),
    ("In {P1}, ALPHAMAB 100MG INJ dominated out-of-formulary cost at {F1}.", LIST3),
    ("In {P1}, ALPHAMAB 100MG INJ accounted for the bulk of out-of-formulary cost at {F1}.", LIST3),
    ("In {P1}, GAMMAMAB 20MG INJ was the cheapest at {F3}.", LIST3),
    ("Margin missed at HCG Jaipur hit a high of {F3} in {P3}.", FALLING),
    ("Margin missed at HCG Jaipur hit a low of {F1} in {P1}.", FALLING),
    ("Margin missed at HCG Jaipur was {F1} in {P1}, its all-time high.", FALLING),
    ("Margin missed at HCG Jaipur reached a new high of {F1} in {P1}.", FALLING),
])
def test_rank_words_need_the_answer_to_state_the_rank(reply, answer):
    assert verdict(reply, answer) == "rank"


@pytest.mark.parametrize("reply, said", [
    ("In {P1}, ALPHAMAB 100MG INJ at {F1} was larger than GAMMAMAB 20MG INJ at {F3}.", "direction"),
    ("In {P1}, GAMMAMAB 20MG INJ at {F3} was larger than ALPHAMAB 100MG INJ at {F1}.", "ok"),
    ("In {P1}, GAMMAMAB 20MG INJ at {F3} was smaller than ALPHAMAB 100MG INJ at {F1}.", "direction"),
    ("In {P1}, ALPHAMAB 100MG INJ cost {F1}, greater than BETAMAB 50MG INJ at {F2}.", "direction"),
    ("In {P1}, ALPHAMAB 100MG INJ cost {F1}, outstripping BETAMAB 50MG INJ at {F2}.", "direction"),
    ("In {P1}, ALPHAMAB 100MG INJ at {F1} outspent GAMMAMAB 20MG INJ at {F3}.", "direction"),
    ("In {P1}, ALPHAMAB 100MG INJ at {F1} trailed GAMMAMAB 20MG INJ at {F3}.", "ok"),
    ("In {P1}, GAMMAMAB 20MG INJ at {F3} lagged BETAMAB 50MG INJ at {F2}.", "direction"),
])
def test_comparative_forms_are_decided_by_the_values(reply, said):
    assert verdict(reply, LIST3) == said


@pytest.mark.parametrize("reply, said", [
    ("In {P1}, compliance was {F1} and {F3} at HCG Jaipur and HCG Indore respectively.", "ok"),
    ("In {P1}, compliance was {F1} and {F3} at HCG Indore and HCG Jaipur respectively.", "mismatched_pair"),
    ("In {P1}, compliance was {F3} and {F1} at HCG Jaipur and HCG Indore respectively.", "mismatched_pair"),
    ("In {P1}, HCG Jaipur and HCG Indore had compliance of {F3} and {F1}.", "mismatched_pair"),
])
def test_ordered_pairing_reads_the_names_in_order_before_or_after_the_slots(reply, said):
    assert verdict(reply, TWO) == said


@pytest.mark.parametrize("reply, said", [
    ("Out-of-formulary spend at HCG Jaipur was {F1} and {F3} in {P1} and {P3} respectively.", "ok"),
    ("Out-of-formulary spend at HCG Jaipur was {F3} and {F1} in {P1} and {P3} respectively.", "mismatched_pair"),
])
def test_ordered_pairing_reads_periods_in_order(reply, said):
    assert verdict(reply, SPEND3) == said


def test_the_former_and_the_latter_point_to_the_last_two_names_possessive_too():
    lead = "In {P1}, HCG Jaipur had compliance of {F1} and HCG Indore {F3}. "
    assert verdict(lead + "The former's cost was {F2}.", TWO) == "ok"
    assert verdict(lead + "The former's cost was {F4}.", TWO) == "mismatched_pair"
    assert verdict(lead + "The latter's cost was {F4}.", TWO) == "ok"


def test_slots_after_two_names_in_an_earlier_part_are_heard_in_order_or_not_at_all():
    assert verdict("In {P1}, HCG Jaipur faced HCG Indore on compliance, {F1} against {F3}.", TWO) == "ok"
    assert verdict("In {P1}, HCG Jaipur faced HCG Indore on compliance, {F3} against {F1}.", TWO) == "mismatched_pair"
    assert verdict("In {P1}, HCG Jaipur trailed HCG Indore on compliance, {F3} against {F1}.", TWO) in (
        "direction", "mismatched_pair")
    assert verdict("In {P1}, HCG Jaipur and HCG Indore had compliance of {F1}.", TWO) == "mismatched_pair"


WIN2 = ("At HCG Jaipur, over the last 3 months (Jun–Aug 2026) out-of-formulary spend was ₹5.20 L, and over the last "
        "6 months (Mar–Aug 2026) it was ₹9.10 L.")


@pytest.mark.parametrize("reply, said", [
    ("Over the last {P1} months ({P2}), out-of-formulary spend at HCG Jaipur was {F1}.", "ok"),
    ("Over the last {P3} months ({P4}), out-of-formulary spend at HCG Jaipur was {F2}.", "ok"),
    ("Over the last {P1} months ({P2}), out-of-formulary spend at HCG Jaipur was {F2}.", "mismatched_pair"),
    ("Over {P2}, out-of-formulary spend at HCG Jaipur was {F2}.", "mismatched_pair"),
    ("Over the last {P3} months, out-of-formulary spend at HCG Jaipur was {F1}.", "mismatched_pair"),
])
def test_two_windows_of_different_length_are_never_each_others(reply, said):
    assert verdict(reply, WIN2) == said


def test_quarters_of_a_short_financial_year_are_told_apart_by_their_text():
    answer = "At HCG Jaipur, out-of-formulary spend was ₹5.20 L in Q1 FY27, and ₹3.10 L in Q2 FY27."
    assert verdict("At HCG Jaipur, out-of-formulary spend was {F1} in {P1} {P2} and {F2} in {P3} {P4}.", answer) == "ok"
    assert verdict("At HCG Jaipur, out-of-formulary spend was {F2} in {P1} {P2} and {F1} in {P3} {P4}.",
                   answer) == "mismatched_pair"
    assert verdict("At HCG Jaipur, out-of-formulary spend was {F2} in {P1}.", answer) == "mismatched_pair"


TOT = ("At HCG Jaipur, out-of-formulary spend over Jun–Aug 2026 was:\n\n- Jun 2026: ₹1.64 L\n- Jul 2026: ₹2.10 L\n"
       "- Aug 2026: ₹3.05 L\n\nThe total was ₹6.79 L. Compliance averaged 91.20%.")
# P1 Jun–Aug 2026, P2 Jun, F1, P3 Jul, F2, P4 Aug, F3, F4 the total, F5 the average.


@pytest.mark.parametrize("reply", [
    "At HCG Jaipur, out-of-formulary spend was {F2} for the quarter.",
    "At HCG Jaipur, quarterly out-of-formulary spend was {F2}.",
    "At HCG Jaipur, out-of-formulary spend for the period was {F2}.",
    "At HCG Jaipur, out-of-formulary spend came to {F2} altogether.",
    "At HCG Jaipur, out-of-formulary spend was {F2} cumulatively.",
    "At HCG Jaipur, out-of-formulary spend summed to {F2}.",
    "At HCG Jaipur, combined out-of-formulary spend was {F2}.",
    "At HCG Jaipur, the aggregate out-of-formulary spend was {F2}.",
    "At HCG Jaipur, the whole quarter's out-of-formulary spend was {F2}.",
    "At HCG Jaipur, out-of-formulary spend was {F1} in the latest month.",
    "At HCG Jaipur, compliance in {P4} was {F5}.",
    "At HCG Jaipur over {P1}, out-of-formulary spend was {F2}.",
])
def test_one_months_figure_is_never_said_as_a_total_or_a_window_nor_an_average_as_a_month(reply):
    assert verdict(reply, TOT) == "mismatched_pair"


@pytest.mark.parametrize("reply", [
    "At HCG Jaipur, out-of-formulary spend totalled {F4} over {P1}.",
    "At HCG Jaipur, out-of-formulary spend was {F3} in the latest month.",
    "At HCG Jaipur over {P1}, out-of-formulary spend rose from {F1} in {P2} to {F3} in {P4}.",
    "At HCG Jaipur over {P1}, out-of-formulary spend reached {F3}.",
    "At HCG Jaipur, compliance averaged {F5} over {P1}.",
])
def test_a_total_the_latest_month_and_a_peak_within_the_window_pass(reply):
    assert verdict(reply, TOT) == "ok"


@pytest.mark.parametrize("answer", [
    "In Aug-26, HCG Jaipur had formulary compliance of 84.10%. Oncology drugs had compliance of 70.00%.",
    "In Aug-26, HCG Jaipur had formulary compliance of 84.10%. For oncology drugs, compliance was 70.00%.",
])
def test_the_wholes_figure_and_one_segments_are_never_each_others(answer):
    assert sources(answer)["F1"].segment == A.WHOLE
    assert verdict("In {P1}, HCG Jaipur had compliance of {F1}, and oncology compliance was {F2}.", answer) == "ok"
    for reply in ("In {P1}, HCG Jaipur had compliance of {F2}.", "In {P1}, formulary compliance was {F2}.",
                  "In {P1}, HCG Jaipur had overall compliance of {F2}, and oncology {F1}."):
        assert verdict(reply, answer) == "mismatched_pair", reply


GRP = ("In Aug-26, the top 3 out-of-formulary brands at HCG Jaipur by cost were:\n\n- ALPHAMAB 100MG INJ: ₹7.89 L\n"
       "- BETAMAB 50MG INJ: ₹5.67 L\n- GAMMAMAB 20MG INJ: ₹1.10 L\n\n"
       "Together they cost ₹14.66 L, 60.00% of out-of-formulary cost.")
# N1 3; F1-F3 the brands; F4 their cost together, F5 their share.


def test_a_listed_groups_figure_is_no_members_nor_everyones():
    assert isinstance(sources(GRP)["F4"].item, A.Together) and sources(GRP)["F5"].item.ranked
    assert verdict("In {P1}, the top {N1} brands at HCG Jaipur cost {F4}, led by ALPHAMAB 100MG INJ at {F1}.",
                   GRP) == "ok"
    assert verdict("In {P1}, the top {N1} brands together cost {F4}, {F5} of out-of-formulary cost.", GRP) == "ok"
    for reply in ("In {P1}, ALPHAMAB 100MG INJ accounted for {F5} of out-of-formulary cost, at {F1}.",
                  "In {P1}, all brands cost {F4}.", "In {P1}, total out-of-formulary cost was {F4}.",
                  "In {P1}, HCG Jaipur's out-of-formulary cost was {F4}.", "In {P1}, the top {N1} brands cost {F1}."):
        assert verdict(reply, GRP) == "mismatched_pair", reply


MEAS = ("In Aug-26, HCG Jaipur's total drug spend was ₹40.00 L and its out-of-formulary spend was ₹6.00 L, with "
        "margin missed of ₹1.20 L. Formulary compliance was 85.00%, and potential margin was ₹3.00 L.")
# F1 total drug spend, F2 out-of-formulary spend, F3 margin missed, F4 compliance, F5 potential margin.


@pytest.mark.parametrize("reply", [
    "In {P1}, non-compliance at HCG Jaipur was {F4}.", "In {P1}, the out-of-formulary rate at HCG Jaipur was {F4}.",
    "In {P1}, non-compliance at HCG Jaipur cost {F1}.", "In {P1}, on-formulary spend at HCG Jaipur was {F2}.",
    "In {P1}, in-formulary spend at HCG Jaipur was {F2}.", "In {P1}, HCG Jaipur spent {F2} on drugs.",
    "In {P1}, profit at HCG Jaipur was {F3}.", "In {P1}, the shortfall at HCG Jaipur was {F5}.",
    "In {P1}, the margin gap at HCG Jaipur was {F5}.", "In {P1}, generic use at HCG Jaipur was {F4}.",
])
def test_negated_inverse_and_unknown_measure_words_are_their_own_measure(reply):
    assert verdict(reply, MEAS) == "mismatched_pair"


def test_known_measure_words_with_a_rate_or_on_drugs_pass():
    assert verdict("In {P1}, HCG Jaipur spent {F1} on drugs, {F2} of it out of formulary.", MEAS) == "ok"
    assert verdict("In {P1}, HCG Jaipur had a formulary compliance rate of {F4}.", MEAS) == "ok"


def test_an_answer_with_no_hospital_is_the_questions_hospital():
    answer = "In Aug-26, formulary compliance was 84.10% and the out-of-formulary drug cost was ₹5.20 L."
    asked = "What was compliance at HCG Jaipur in August?"
    assert verdict("In {P1}, HCG Jaipur had formulary compliance of {F1}.", answer, asked) == "ok"
    assert verdict("In {P1}, HCG Indore had formulary compliance of {F1}.", answer, asked) == "mismatched_pair"
    assert verdict("In {P1}, the network had formulary compliance of {F1}.", answer, asked) == "mismatched_pair"
    assert verdict("In {P1}, HCG Indore had formulary compliance of {F1}.", answer, "And compliance?") == \
        "mismatched_pair"                    # a hospital neither text names
    assert verdict("In {P1}, formulary compliance was {F1}.", answer, "And compliance?") == "ok"


def test_title_case_subjects_of_figures_are_items():
    answer = "In Aug-26, Pembrolizumab had an out-of-formulary cost of ₹5.20 L and Nivolumab had ₹3.10 L."
    assert verdict("In {P1}, Pembrolizumab had an out-of-formulary cost of {F1} and Nivolumab had {F2}.",
                   answer) == "ok"
    assert verdict("In {P1}, Pembrolizumab had an out-of-formulary cost of {F2} and Nivolumab had {F1}.",
                   answer) == "mismatched_pair"


def test_a_back_reference_inside_an_answer_sentence_resolves_wherever_the_sentence_is():
    answer = ("In Aug-26, HCG KR, Bangalore had the highest out-of-formulary spend at ₹16.39 L, which is 1.58% of its "
              "total drug cost.\n\n| Hospital | Spend |\n|---|---|\n| HCG KR, Bangalore | ₹16.39 L |\n"
              "| HCG Ranchi | ₹12.74 L |")
    assert sources(answer)["F2"].hospital == {"HC05"}
    assert sources(_live("29-e"))["F2"].hospital == {"HC22"}  # "This hospital also had ..." mid-answer


# The answers of natural replies the checks used to reject (made-up figures).
N8 = ("In Aug-26, HCG KR, Bangalore had the highest out-of-formulary spend at ₹16.39 L, which is 1.58% of its total "
      "drug cost, and it also had the highest formulary compliance, at 98.42%.\n\n"
      "| Hospital | Out-of-formulary spend | Compliance |\n|---|---|---|\n| HCG KR, Bangalore | ₹16.39 L | 98.42% |\n"
      "| HCG Ranchi | ₹12.74 L | 81.30% |\n| HCG Indore | ₹7.10 L | 83.45% |")
N7 = ("In Aug-26, HCG Jaipur's out-of-formulary spend was ₹6.00 L on oncology drugs and ₹2.00 L on non-oncology drugs. "
      "Its total drug spend was ₹40.00 L.")
N2 = ("In Aug-26, the top 5 hospitals by out-of-formulary spend were:\n\n1. HCG KR, Bangalore: ₹16.39 L\n"
      "2. HCG Ranchi: ₹12.74 L\n3. HCG Indore: ₹7.10 L\n4. HCG Jaipur: ₹5.20 L\n5. HCG Ongole: ₹4.10 L\n\n"
      "These 5 hospitals account for ₹45.53 L of out-of-formulary spend.")
N2B = ("In Aug-26, HCG KR, Bangalore had the highest out-of-formulary spend at ₹16.39 L, which was 1.58% of its drug "
       "cost, followed by HCG Indore at ₹12.10 L.")
N1 = ("In Aug-26, HCG Jaipur's generic share of purchase value was 22.50%, with ₹9.00 L spent on generic items out of "
      "a total purchase of ₹40.00 L.")
N4 = ("Formulary compliance at HCG Ranchi improved over the last three months (Jun–Aug 2026):\n\n"
      "- Jun 2026: 80.10% compliance, ₹3.20 L out-of-formulary spend\n"
      "- Jul 2026: 81.30% compliance, ₹2.90 L out-of-formulary spend\n"
      "- Aug 2026: 82.40% compliance, ₹2.60 L out-of-formulary spend")
N10 = ("In Aug-26, formulary compliance at HCG Jaipur fell by 1.20 percentage points, from 85.30% in Jul 2026 to "
       "84.10% in Aug 2026, while out-of-formulary spend rose to ₹5.20 L.")
N5 = ("In Aug-26, formulary compliance was 98.42% at HCG KR, Bangalore and 96.84% at HCG Ongole. Out-of-formulary "
      "spend was ₹16.39 L at HCG KR, Bangalore and ₹7.42 L at HCG Ongole.")


def _live(name):
    from tests.test_voice_summary import SHAPES
    return SHAPES[name][2]


NATURAL = [
    ("which is a share of its own drug cost", "In {P1}, HCG KR, Bangalore had the highest out-of-formulary spend at "
     "{F1}, which is {F2} of its total drug cost, and it also had the highest formulary compliance, at {F3}.", N8),
    ("this hospital also, mid-answer", "In {P1}, the lowest formulary compliance was at HCG Hospitals, Bhavnagar, at "
     "{F1}, and this hospital also had an out-of-formulary drug cost of {F2}.", "29-e"),
    ("the total after the brands in one sentence", "In {P1}, the top {N1} out-of-formulary brands by margin missed at "
     "HCG KR, Bangalore were led by ZAVIEDGE 2GM/0.5MG INJ VIAL at {F1}, followed by BETAREL 80MG INJ VIAL at {F3}, "
     "and the total margin missed was {F11}.", "29-b"),
    ("in all after the brands", "In {P1}, ZAVIEDGE 2GM/0.5MG INJ VIAL missed {F1} and BETAREL 80MG INJ VIAL {F3}, and "
     "in all the hospital missed {F11}.", "29-b"),
    ("a total drug spend after two segments", "In {P1}, HCG Jaipur's out-of-formulary spend was {F1} on oncology drugs "
     "and {F2} on non-oncology drugs, out of a total drug spend of {F3}.", N7),
    ("the top hospitals' amount", "In {P1}, the top {N1} hospitals by out-of-formulary spend accounted for {F7}, led "
     "by HCG KR, Bangalore at {F1}.", N2),
    ("an amount of the total drug cost", "In {P1}, formulary compliance at HCG KR, Bangalore was {F1}, and "
     "out-of-formulary drugs cost {F3} of the {F4} total drug cost.", "29-a"),
    ("an amount of margin", "In {P1}, the total margin missed at HCG KR, Bangalore was {F11}. In total, {F11} of "
     "margin was missed.", "29-b"),
    ("a share of purchase value", "In {P1}, HCG Jaipur's generic share of purchase value was {F1}, with {F2} spent on "
     "generic items out of a total purchase of {F3}.", N1),
    ("made up a share", "In {P1}, generics made up {F1} of purchase value at HCG Jaipur.", N1),
    ("an average a month", "Over the last {P1} months ({P2}), out-of-formulary spend at HCG KR, Bangalore showed an "
     "increasing trend, reaching {F5} in {P5}, with a total of {F7} and an average of {F8} a month.", "29-c"),
    ("improved over its own movement", "Formulary compliance at HCG Ranchi improved from {F1} in {P3} to {F5} in "
     "{P5}, while out-of-formulary spend fell from {F2} to {F6}.", N4),
    ("improving within the window", "At HCG Vizag, formulary compliance stayed high over the last {P1} months ({P2}), "
     "improving from {F1} in {P3} to {F5} in {P5}.", "28-d"),
    ("a rise tied to the movement after it", "At HCG DR, Bangalore, out-of-formulary spend rose each month over {P2}, "
     "from {F1} in {P3} to {F5} in {P5}, totalling {F7}.", "29-d"),
    ("a dip before a rise", "Over the last {P1} months ({P2}), out-of-formulary spend at HCG KR, Bangalore dipped from "
     "{F1} in {P3} to {F3} in {P4} before rising to {F5} in {P5}, with a total of {F7}.", "29-c"),
    ("a rise to a figure of another measure's sentence", "In {P1}, formulary compliance at HCG Jaipur fell by {F1}, "
     "from {F2} in {P2} to {F3} in {P3}, while out-of-formulary spend rose to {F4}.", N10),
    ("a rise to the last month after the total", "Over the last {P1} months ({P2}), out-of-formulary spend at HCG KR, "
     "Bangalore totalled {F7}, averaging {F8} a month, and rose to {F5} in {P5}.", "29-c"),
    ("ahead of past a share", "HCG KR, Bangalore led out-of-formulary spend in {P1} with {F1}, which was {F2} of its "
     "drug cost, ahead of HCG Indore at {F3}.", N2B),
    ("ahead of the nearest amount", "In {P1}, HCG KR, Bangalore had the highest out-of-formulary spend at {F1}, and "
     "this hospital also had the highest formulary compliance, at {F3}, ahead of HCG Ranchi's spend of {F6}.", N8),
    ("a cost after a compliance in one part", "In {P1}, the lowest formulary compliance was at HCG Hospitals, "
     "Bhavnagar, at {F1} with an out-of-formulary drug cost of {F2}, while HCG Ranchi had {F5} and HCG Indore {F7}.",
     "29-e"),
    ("on out-of-formulary drugs out of a total", "In {P1}, formulary compliance at HCG KR, Bangalore was {F1}, with "
     "{F3} on out-of-formulary drugs out of {F4} in total.", "29-a"),
    ("spent on generic items out of a figure", "In {P1}, HCG Jaipur had {F2} spent on generic items out of {F3}.", N1),
    ("an em dash", "Over the last {P1} months ({P2}), out-of-formulary spend at HCG KR, Bangalore rose from {F1} in "
     "{P3} to {F5} in {P5}—a total of {F7}.", "29-c"),
    ("a period's possessive", "{P5}'s out-of-formulary spend at HCG KR, Bangalore was {F5}, up from {F1} in {P3}.",
     "29-c"),
    ("respectively after two named parts", "In {P1}, formulary compliance was {F1} at HCG KR, Bangalore and {F2} at "
     "HCG Ongole, while out-of-formulary spend was {F3} and {F4} respectively.", N5),
    ("it past a comparison's second side", "In {P1}, HCG KR, Bangalore led out-of-formulary spend at {F1}, ahead of "
     "HCG Ranchi at {F6}, and it also had the highest formulary compliance, at {F3}.", N8),
    ("its after compared with", "In {P1}, HCG KR, Bangalore's formulary compliance was {F1} compared with {F2} at HCG "
     "Ongole, and its out-of-formulary spend was {F3} compared with {F4}.", N5),
    ("its after than", "In {P1}, HCG KR, Bangalore's compliance of {F1} was higher than HCG Ongole's {F2}, but its "
     "out-of-formulary spend was {F3}.", N5),
]


@pytest.mark.parametrize("what, reply, answer", NATURAL, ids=[n[0] for n in NATURAL])
def test_natural_replies_the_checks_used_to_reject_pass(what, reply, answer):
    live = answer in ("29-a", "29-b", "29-c", "29-d", "29-e", "28-d")
    assert verdict(reply, _live(answer) if live else answer) == "ok"


@pytest.mark.parametrize("reply, answer, said", [
    ("Formulary compliance at HCG Ranchi improved from {F5} in {P5} to {F1} in {P3}.", N4, "direction"),
    ("Over the last {P1} months ({P2}), out-of-formulary spend at HCG KR, Bangalore totalled {F7}, and rose to {F3} "
     "in {P4}.", "29-c", "direction"),
    ("In {P1}, formulary compliance was {F1} at HCG KR, Bangalore and {F2} at HCG Ongole, while out-of-formulary "
     "spend was {F4} and {F3} respectively.", N5, "mismatched_pair"),
    ("In {P1}, HCG KR, Bangalore had the highest out-of-formulary spend at {F1}, and this hospital also had the "
     "highest formulary compliance, at {F2}.", N8, "mismatched_pair"),
])
def test_the_same_shapes_with_a_wrong_statement_are_rejected(reply, answer, said):
    assert verdict(reply, _live(answer) if answer == "29-c" else answer) == said


# ---------- review of 2026-11-30: true statements the checks rejected, false ones they passed ----------
# The live answers of turns a and f in the shape they were written (made-up figures the same):
# overall compliance, and the oncology and non-oncology figures beside it.
SEGS = ("In Aug-26, HCG KR, Bangalore had an out-of-formulary drug cost of ₹16.39 L. Its formulary compliance was "
        "98.42% overall, 99.02% for oncology drugs and 94.24% for non-oncology drugs.")
# F1 ₹16.39 L, F2 98.42% overall, F3 99.02% oncology, F4 94.24% non-oncology.
ONCO = "In Aug-26, formulary compliance at HCG KR, Bangalore was 98.42%, and 99.02% for oncology drugs."
# F1 98.42% overall, F2 99.02% oncology.


@pytest.mark.parametrize("answer, reply, said", [
    # the second side after the first slot: {Fa} against {Fb}
    (SEGS, "In {P1}, HCG KR, Bangalore's formulary compliance was {F2}, higher in oncology drugs at {F3} than in "
           "non-oncology drugs at {F4}.", "ok"),
    (SEGS, "In {P1}, HCG KR, Bangalore's formulary compliance was {F2}, with oncology drugs achieving a higher "
           "compliance rate of {F3} compared to {F4} for non-oncology drugs.", "ok"),
    (SEGS, "In {P1}, HCG KR, Bangalore's formulary compliance was {F2}, higher in non-oncology drugs at {F4} than in "
           "oncology drugs at {F3}.", "direction"),
    # the second side right after the word: the earlier slot against {Fb}
    (SEGS, "In {P1}, compliance for oncology drugs at HCG KR, Bangalore was {F3}, higher than {F4} for "
           "non-oncology drugs.", "ok"),
    (SEGS, "In {P1}, compliance for non-oncology drugs at HCG KR, Bangalore was {F4}, higher than {F3} for "
           "oncology drugs.", "direction"),
    # no second side: {Fb} is the adjective's subject, against the earlier slot
    (SEGS, "In {P1}, compliance at HCG KR, Bangalore was {F4} for non-oncology drugs and higher at {F3} for "
           "oncology drugs.", "ok"),
    (SEGS, "In {P1}, compliance at HCG KR, Bangalore was {F3} for oncology drugs and higher at {F4} for "
           "non-oncology drugs.", "direction"),
    (SEGS, "In {P1}, HCG KR, Bangalore's formulary compliance was {F2}, with non-oncology drugs lower at {F4}.", "ok"),
    (SEGS, "In {P1}, HCG KR, Bangalore's formulary compliance was {F2}, with oncology drugs lower at {F3}.",
     "direction"),
    (ONCO, "In {P1}, formulary compliance at HCG KR, Bangalore was {F1}, even higher for oncology drugs at {F2}.",
     "ok"),
    (ONCO, "In {P1}, formulary compliance at HCG KR, Bangalore was {F1}, even lower for oncology drugs at {F2}.",
     "direction"),
])
def test_a_comparatives_two_sides_are_read_from_where_its_second_side_starts(answer, reply, said):
    assert verdict(reply, answer) == said


# Both ends of a movement over a window carry that window ("fell from ... to ... over the same period").
TWO_MEASURES = ("Over the last three months (Jun–Aug 2026), formulary compliance at HCG DR Bangalore rose from 95.10% "
                "in June 2026 to 97.80% in August 2026, while out-of-formulary spend fell from ₹9.20 L to ₹6.10 L "
                "over the same period.\n\n- Jun-26: compliance 95.10%, out-of-formulary spend ₹9.20 L\n"
                "- Jul-26: compliance 96.30%, out-of-formulary spend ₹8.05 L\n"
                "- Aug-26: compliance 97.80%, out-of-formulary spend ₹6.10 L")
# P1 three, P2 Jun–Aug 2026, F1 95.10%, P3 June, F2 97.80%, P4 August, F3 ₹9.20 L, F4 ₹6.10 L.


@pytest.mark.parametrize("reply, said", [
    ("Over the last {P1} months ({P2}), formulary compliance at HCG DR Bangalore rose from {F1} in {P3} to {F2} in "
     "{P4}, while out-of-formulary spend fell from {F3} to {F4} over the same period.", "ok"),
    ("Out-of-formulary spend at HCG DR Bangalore fell from {F3} to {F4} over the last {P1} months ({P2}).", "ok"),
    ("Out-of-formulary spend at HCG DR Bangalore rose from {F4} to {F3} over the last {P1} months ({P2}).",
     "direction"),
])
def test_a_movement_whose_ends_share_the_answers_window_is_held_by_its_statement(reply, said):
    assert V.slot_answer(TWO_MEASURES).slot("F4").text == "₹6.10 L"
    assert verdict(reply, TWO_MEASURES) == said


MONTH_ON_MONTH = ("Formulary compliance at HCG KR Bangalore fell from 98.90% in July 2026 to 98.42% in August 2026, a "
                  "drop of 0.48 percentage points. Out-of-formulary drug cost rose from ₹14.10 L to ₹16.39 L over the "
                  "same months. Oncology compliance stayed at 99.02% in August 2026.")
# F1 98.90%, P1 July, F2 98.42%, P2 August, F3 0.48 pp.


@pytest.mark.parametrize("reply, said", [
    ("Formulary compliance at HCG KR Bangalore fell to {F2} in {P2}, a drop of {F3}.", "ok"),
    ("In {P2}, formulary compliance at HCG KR Bangalore fell to {F2}.", "ok"),
    ("In {P2}, formulary compliance at HCG KR Bangalore rose to {F2}.", "direction"),
])
def test_the_end_of_an_answers_movement_may_be_said_alone(reply, said):
    reading = A.read_answer(V.slot_answer(MONTH_ON_MONTH))
    (fall,) = [s for s in reading.statements if "fall" in s.sets and "F1" in s.slots]
    assert "F2" in fall.slots and fall.attrs[A.WHEN] == {A.Period(frozenset({(2026, 7), (2026, 8)}), True)}
    assert verdict(reply, MONTH_ON_MONTH) == said


AVERAGE = ("Based on the available data, the average out-of-formulary drug cost per hospital in August 2026 was "
           "approximately ₹6.40 L across 18 hospitals. The total out-of-formulary drug cost was ₹1.15 Cr. HCG "
           "Hospitals, Bhavnagar (HC22) had the highest at ₹19.06 L, while HCG Suchirayu (SH01) had ₹12.04 L.")
# P1 August, F1 ₹6.40 L, F2 18, F3 ₹1.15 Cr, F4 ₹19.06 L, F5 ₹12.04 L.


@pytest.mark.parametrize("reply, said", [
    ("In {P1}, the average out-of-formulary drug cost per hospital was approximately {F1} across {F2} hospitals, "
     "and the total was {F3}.", "ok"),
    ("In {P1}, the out-of-formulary drug cost totalled {F3}, approximately {F1} per hospital across {F2} hospitals.",
     "ok"),
    ("In {P1}, the out-of-formulary drug cost totalled {F4}.", "mismatched_pair"),
])
def test_a_figure_the_answer_calls_the_total_may_be_said_as_the_total(reply, said):
    sources_ = sources(AVERAGE)
    assert sources_["F3"].total_marker and not sources_["F4"].total_marker
    assert verdict(reply, AVERAGE) == said


def test_a_figure_both_segments_may_own_is_no_one_segments():
    answer = ("In August 2026, formulary compliance at HCG KR Bangalore was 98.42%. Oncology compliance was 99.02% "
              "and non-oncology 94.24%, with an out-of-formulary drug cost of ₹16.39 L.")
    assert sources(answer)["F4"].segment == frozenset({"onco", "non-onco"})
    for reply in ("In {P1}, formulary compliance at HCG KR Bangalore was {F1}, with an out-of-formulary drug cost of "
                  "{F4}.", "In {P1}, formulary compliance at HCG KR Bangalore was {F1}. Its out-of-formulary drug "
                           "cost was {F4}."):
        assert verdict(reply, answer) == "ok"


RANKED_TOGETHER = ("In August 2026, the top 3 hospitals by out-of-formulary drug cost were:\n\n"
                   "1. HCG Hospitals, Bhavnagar (HC22): ₹19.06 L\n2. HCG KR Bangalore (HC05): ₹16.39 L\n"
                   "3. HCG Suchirayu (SH01): ₹12.04 L\n\n"
                   "Together they account for ₹47.49 L, which is 41.30% of the network's out-of-formulary drug cost "
                   "of ₹1.15 Cr.")
# N1 3, F1-F3 the hospitals, F4 ₹47.49 L, F5 41.30%, F6 ₹1.15 Cr.


@pytest.mark.parametrize("reply, said", [
    ("Together they account for {F4}, which is {F5} of the network's out-of-formulary drug cost of {F6}.", "ok"),
    ("Together, the top {N1} hospitals account for {F4}, which is {F5} of the network's out-of-formulary drug "
     "cost.", "ok"),
    ("The network's out-of-formulary drug cost was {F4}.", "mismatched_pair"),
])
def test_the_network_named_as_a_shares_base_is_the_base_and_not_the_shares_subject(reply, said):
    sources_ = sources(RANKED_TOGETHER)
    assert sources_["F6"].hospital == A.GROUP and isinstance(sources_["F5"].hospital, A.Together)
    assert verdict(reply, RANKED_TOGETHER) == said


EXCLUDING = ("Excluding HCG KR Bangalore, NOVAPLEX 100MG INJ VIAL had the highest margin missed in August 2026 at "
             "₹4.12 L, followed by ALPHAMAB 50MG INJ at ₹3.20 L. Across the other hospitals, the total margin missed "
             "was ₹26.51 L, 61.20% of the potential margin.")
# P1 August, F1 ₹4.12 L, F2 ₹3.20 L, F3 ₹26.51 L, F4 61.20%.


@pytest.mark.parametrize("reply, said", [
    ("Excluding HCG KR Bangalore, NOVAPLEX 100MG INJ VIAL had the highest margin missed in {P1} at {F1}, and the "
     "total margin missed across the other hospitals was {F3}, {F4} of the potential margin.", "ok"),
    ("Excluding HCG KR Bangalore, NOVAPLEX 100MG INJ VIAL had the highest margin missed in {P1} at {F1}. Across "
     "hospitals other than HCG KR Bangalore, the total margin missed was {F3}.", "ok"),
    ("Excluding HCG KR Bangalore, NOVAPLEX 100MG INJ VIAL had the highest margin missed in {P1} at {F1}. At HCG KR "
     "Bangalore, the total margin missed was {F3}.", "mismatched_pair"),
    ("Excluding HCG KR Bangalore, NOVAPLEX 100MG INJ VIAL had the highest margin missed in {P1} at {F1}. Across the "
     "network, the total margin missed was {F3}.", "mismatched_pair"),
])
def test_a_name_an_exclusion_leaves_out_is_no_figures_subject(reply, said):
    sources_ = sources(EXCLUDING)
    assert sources_["F1"].hospital == A.ANY and sources_["F3"].hospital == A.Other(frozenset({"HC05"}))
    assert verdict(reply, EXCLUDING) == said


COMPARED = ("In August 2026, HCG KR Bangalore had higher formulary compliance than HCG DR Bangalore.\n\n"
            "- HCG KR Bangalore (HC05): compliance 98.42%, out-of-formulary drug cost ₹16.39 L\n"
            "- HCG DR Bangalore (HC07): compliance 96.10%, out-of-formulary drug cost ₹11.20 L\n\n"
            "HCG DR Bangalore's out-of-formulary cost was lower, but its compliance was 2.32 percentage points below "
            "HCG KR Bangalore's.")
# P1 August, F1-F4 the two hospitals' lines, F5 2.32 pp.


@pytest.mark.parametrize("reply, said", [
    ("In {P1}, HCG DR Bangalore's compliance was {F5} below HCG KR Bangalore's.", "ok"),
    ("In {P1}, HCG KR Bangalore's compliance was {F5} below HCG DR Bangalore's.", "mismatched_pair"),
])
def test_a_name_on_a_comparisons_second_side_after_the_slot_is_not_its_subject(reply, said):
    assert sources(COMPARED)["F5"].hospital == sources(COMPARED)["F3"].hospital != sources(COMPARED)["F1"].hospital
    assert verdict(reply, COMPARED) == said
