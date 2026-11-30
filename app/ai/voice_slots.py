"""Number slots: the figures of a spoken summary, taken from the written answer by code.

The model that writes a voice turn's spoken summary (app/ai/voice_summary.py) never writes a
number (user's decision of 2026-11-29). slot_answer() finds every figure of the written answer
(money, percents, percentage points, counts, days, quantities, dates, months, years, periods,
rankings) and gives each a slot id: F1, F2 ... for a figure, P1 ... for a date or a period, N1 ...
for the size of a ranking or a rank. The model is shown the answer with each figure replaced by
its slot (Slotted.view), what kind each slot is, never its value, and which F slot is the same
figure as an earlier one (legend; voice_attribution.twins decides which), and the question with
its numbers mapped to those slots (slot_question). It writes the summary with slot ids: "{F1}", "{P2}".

parse() reads the reply: every slot it uses must be one shown, written as shown, with no unit,
scale, sign or month word of its own beside it, used as its own kind of number, and no number of
the model's own anywhere, in digits or in words ("five", "twenty", "half"). render() fills each
slot with the answer's exact figure text, then says it on its own (speech.say_slot, computed once
per slot), so a wrong, rounded, computed or invented figure can never be spoken. What the slots
are said WITH (the hospital, the item, the month, the measure) is checked by
app/ai/voice_attribution.py.

Names that hold digits are never slots: a hospital code (HC05), a material code (10002345), a
hyphenated name part (COVID-19, 5-FU), a product's strength and pack (ZAVIEDGE 2GM/0.5MG INJ
VIAL, KEYTRUDA 100 MG INJ, ALBUMIN 20% 100ML INJ) and a table's serial column stay as text.

Also here: the word helpers the claim checks share (_W, _terms, _stem, _forms).
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from typing import NamedTuple, Optional

from app.ai import speech

log = logging.getLogger(__name__)

# How many answers' slots (slot_answer) are kept: those of the summary jobs that may run at once
# (voice_summary.SUMMARY_WORKERS), twice over, so a review never reads its answer again.
READINGS_CACHED = 8
# What the model is shown: the answer cut at its last whole line within MAX_ANSWER_CHARS (the
# slots on the lines cut off are hidden: using one is a fault), the question within
# MAX_QUESTION_CHARS. The checks always read the whole answer.
MAX_ANSWER_CHARS = 4000
MAX_QUESTION_CHARS = 500
# How many words after a number may stand before the noun it counts ("12 out-of-formulary
# brands", "5 of the hospitals", "the last three months").
COUNT_NOUN_REACH = 3
# The most slot uses one reply may hold: each is said through its own private-use character
# (render), and a reply of 2 sentences and 50 words never needs more.
MAX_SLOT_USES = 32
# A number of the question that the answer does not give, as the model is shown it.
NOT_IN_ANSWER = "{?}"

# The three kinds of slot.
FIGURE, PERIOD, RANK = "F", "P", "N"

# The kinds of line of a normalised answer.
PROSE, BULLET, HEADING, TABLE, RULE = "prose", "bullet", "heading", "table", "rule"


# ---------------------------------------------------------------------------------------------
# Word helpers, shared with the checks
# ---------------------------------------------------------------------------------------------

_W = r"(?<![A-Za-z])"


def _terms(*patterns: str) -> tuple[re.Pattern, ...]:
    return tuple(re.compile(_W + p, re.I) for p in patterns)


def _stem(word: str) -> str:
    """A plural 's' dropped, on both sides of a comparison."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


# Other forms of one word: a claim word is matched in any of its forms ("suggests" for
# "suggested", "rose" for "rising"). A form is the word with an inflection taken off
# (_INFLECTIONS, the base at least _MIN_BASE letters, a final "e" or a doubled consonant
# restored), or one of _IRREGULAR_FORMS. Never a comparative or superlative ("higher",
# "lowest"): a rank is another claim.
_INFLECTIONS = ("ing", "ed", "es", "s", "d")
_MIN_BASE = 3
_IRREGULAR_FORMS: dict[str, str] = {
    "rose": "rise", "risen": "rise", "fell": "fall", "fallen": "fall", "grew": "grow", "grown": "grow",
    "spent": "spend", "lost": "lose", "led": "lead", "stood": "stand", "paid": "pay", "bought": "buy",
    "sold": "sell", "made": "make", "held": "hold", "went": "go", "gone": "go",
    "upward": "up", "upwards": "up", "downward": "down", "downwards": "down",
}


def _forms(word: str) -> frozenset[str]:
    """The word in lower case and the bases it may be a form of: "increased" gives "increas"
    and "increase", "dropped" "drop", "categories" "category", "rose" "rise". Two words are
    forms of one word when their _forms meet."""
    word = word.lower()
    word = _IRREGULAR_FORMS.get(word, word)
    out = {word}
    for ending in ("ies", "ied"):
        if word.endswith(ending) and len(word) - len(ending) >= _MIN_BASE - 1:
            out.add(word[:-len(ending)] + "y")
    for ending in _INFLECTIONS:
        base = word[:-len(ending)]
        if word.endswith(ending) and len(base) >= _MIN_BASE:
            out |= {base, base + "e"}
            if len(base) > _MIN_BASE and base[-1] == base[-2] and base[-1] not in "aeiouls":
                out.add(base[:-1])            # "dropped", "dropping": "drop"
    return frozenset(out)


# ---------------------------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------------------------

class Slot(NamedTuple):
    """One figure of the answer. `text` is the answer's exact text, sign and unit word joined
    ("₹16.39 L", "98.42 percent", "Jun–Aug 2026", "three"); `family` what kind of figure it is
    (rupees, percent, pp, bps, days, times, qty:<unit>, count, count:<noun>, fraction:<noun>,
    range:<family>, unreadable; length:<noun>, window, month, year, fy, quarter, half, date;
    rank:<noun>, ordinal); `noun` the stem a count, period length, fraction or ranking counts;
    `value` its full-scale signed value (None for a range, a date, a period or an unreadable
    figure); `months` the (year or None, month) it covers, None when unknown; `said` its words,
    said on its own (speech.say_slot); `line`, `start`, `end` where it is in Slotted.lines'
    plain text; `statement` the index of the answer statement it is in (speech._statements;
    None in a table or a heading); `hidden` True on a line cut from the view."""
    id: str
    kind: str
    text: str
    family: str
    noun: Optional[str]
    value: Optional[Decimal]
    months: Optional[frozenset[tuple[Optional[int], int]]]
    readable: bool
    said: str
    line: int
    start: int
    end: int
    statement: Optional[int]
    hidden: bool


class Line(NamedTuple):
    """One line of the normalised answer: its kind (PROSE, BULLET, HEADING, TABLE, RULE), its
    plain text, the same text with each slot as its token, where each token is in it (slot id,
    start, end), whether only blank lines stand between it and the line before (`follows`), and
    whether it is cut from the view."""
    kind: str
    plain: str
    text: str
    tokens: tuple[tuple[str, int, int], ...]
    follows: bool
    hidden: bool


@dataclass(frozen=True, eq=False)
class Slotted:
    """An answer with its slots. `view` is what the model is shown (the visible lines, slots as
    tokens; legend() says what each slot is). `masked` the texts of names that hold
    digits (codes, long numbers, hyphenated names), `products` the answer's product names as
    (brand words, strengths), both for reading a reply's names; `dropped` how many number
    characters were taken out (a vulgar fraction, a superscript). Compared and hashed by identity:
    slot_answer gives one per answer, and the readings of it are cached on it."""
    lines: tuple[Line, ...]
    slots: tuple[Slot, ...]
    view: str
    masked: frozenset[str]
    products: frozenset[tuple[str, str]]
    dropped: int
    by_id: dict[str, Slot] = field(repr=False)
    visible: frozenset[str] = field(repr=False)

    def slot(self, slot_id: str) -> Optional[Slot]:
        return self.by_id.get(slot_id)


# ---- normalising the answer ----
_BRACES = str.maketrans("{}", "()")
_QUOTE_MARK = re.compile(r"^\s*>\s?")
_HEADING_MARK = re.compile(r"^\s*#{1,6}\s+")
_SPACES = re.compile(r"\s+")


def _clean(text: str) -> tuple[str, int]:
    """Inline markdown, symbols and braces out of `text`, each number character that is not ASCII
    made its ASCII digit or dropped (a vulgar fraction, a superscript: no voice says them, and
    the model must not see them as figures), spaces collapsed: (text, number characters dropped)."""
    for pattern, repl in speech._INLINE:
        text = pattern.sub(repl, text)
    text = speech._no_symbols(text).translate(_BRACES)
    out, dropped = [], 0
    for ch in text:
        if ord(ch) > 127 and unicodedata.category(ch)[0] == "N":
            try:
                out.append(str(unicodedata.decimal(ch)))
            except ValueError:
                dropped += 1
            continue
        out.append(ch)
    return _SPACES.sub(" ", "".join(out)).strip(), dropped


def _without_offers(body: str) -> str:
    """A prose line without its offers: every sentence that ends in "?" ("Would you like to see
    the trend over Jun–Aug 2026?") is no statement of the answer."""
    return " ".join(s for s in speech._split_sentences(body) if not s.rstrip("\"”’)").endswith("?"))


class _Raw(NamedTuple):
    kind: str
    plain: str
    follows: bool
    unread: tuple[int, ...]          # where place_signs wrote UNREAD: the next slot is unreadable


def _normalise(answer: str) -> tuple[list[_Raw], int]:
    """The answer's lines as the slots and the reading see them: fenced code and horizontal
    rules dropped, a heading's "#" and a list's marker ("1." becomes "- ") taken off, offers
    dropped, signs placed (speech.place_signs)."""
    lines: list[_Raw] = []
    dropped = 0
    in_code = follows = False
    for raw in (answer or "").splitlines():
        if not raw.strip():
            continue
        if speech._FENCE.match(raw):
            in_code, follows = not in_code, False
            continue
        if in_code or speech._RULE_LINE.match(raw):
            follows = False
            continue
        if speech._TABLE_LINE.match(raw):
            kind = RULE if set(raw.strip()) <= set("|-: ") else TABLE
            text, gone = _clean(raw)
            dropped += gone
            lines.append(_Raw(kind, text, False, ()))
            follows = False
            continue
        kind = PROSE
        body = _QUOTE_MARK.sub("", raw)
        if _HEADING_MARK.match(body):
            kind, body = HEADING, _HEADING_MARK.sub("", body)
        elif speech._BULLET.match(body):
            kind, body = BULLET, speech._BULLET.sub("", body)
        body, gone = _clean(body)
        dropped += gone
        body = _without_offers(body)
        if not body:
            continue
        placed = speech.place_signs(body)
        unread = []
        while speech.UNREAD in placed:
            at = placed.index(speech.UNREAD)
            unread.append(at + (2 if kind == BULLET else 0))
            placed = placed[:at] + placed[at + 1:]
        lines.append(_Raw(kind, ("- " if kind == BULLET else "") + placed, follows, tuple(unread)))
        follows = True
    return lines, dropped


# ---- finding the figures of one line ----
_MONTH = r"(?i:" + speech._MONTH + r")"
_MASK = ""                       # stands in for a masked name while figures are found
# A number joined by a hyphen to letters: a name ("COVID-19", "5-FU", "PD-1"), unless the letters
# are a month (a date: Aug-26) or a count or period noun ("3-month", "5-day": a slot).
_HYPHEN_NAME = re.compile(r"(?<![\w-])(?:(?P<a>[A-Za-z]+)-\d+(?:\.\d+)?|\d+(?:\.\d+)?-(?P<b>[A-Za-z]+))(?![\w-])")
_COUNT_NOUNS = frozenset({"hospital", "brand", "item", "product", "drug", "molecule", "vendor", "category", "sku",
                          "unit", "line", "invoice", "patient", "bill", "day", "vial", "tablet", "capsule", "strip",
                          "ampoule", "bottle", "dose", "injection", "syringe", "pack"})
_PERIOD_LENGTH_NOUNS = frozenset({"week", "month", "quarter", "year"})
_PLURALS = {"category": "categories", "sku": "SKUs"}
_RANK_LEAD = re.compile(r"(?<![A-Za-z])(?:top|bottom)[^\S\n]+$", re.I)
_REACH_WORD = re.compile(r"[^\S\n]*-?([A-Za-z][A-Za-z'’-]*)")
# A unit word after a bare number, made part of its slot: "98.42 percent", "16 days".
_ABSORBED = re.compile(r"[^\S\n]*(?P<u>per[^\S\n]?cent|percent|percentage[^\S\n]+points?|basis[^\S\n]+points?|days?"
                       r"|times|rupees?)(?![A-Za-z])", re.I)
_ABSORBED_FAMILY = (("percentage", "pp"), ("per", "percent"), ("basis", "bps"), ("day", "days"),
                    ("times", "times"), ("rupee", "rupees"))
# After an amount in lakh or crore with no rupee sign ("5 lakh rupees"): its currency, one slot.
_RUPEES_AFTER = re.compile(r"[^\S\n]+rupees?(?![A-Za-z])", re.I)
_UNIT_FAMILY = {"%": "percent", "pp": "pp", "bps": "bps", "d": "days", "x": "times", "×": "times"}
# Before a bare day of the month: "Aug 26" is a date with no year.
_MONTH_BEFORE = re.compile(r"(?<![A-Za-z])(?P<mon>" + _MONTH + r")[^\S\n]+$")
# Before a month slot: the first month of a window written in words ("June to August 2026",
# "between June and August 2026").
_WINDOW_OPEN = re.compile(r"(?<![A-Za-z])(?:between[^\S\n]+(?P<b>" + _MONTH + r")[^\S\n]+and|(?P<a>" + _MONTH
                          + r")[^\S\n]*(?:to|through|till|until|-|–|—))[^\S\n]*$", re.I)
# A month span with no digit ("Jun–Aug", "June to August"), which a period length may bind.
_WORD_SPAN = re.compile(r"(?<![A-Za-z])(?:between[^\S\n]+(?P<b1>" + _MONTH + r")[^\S\n]+and[^\S\n]+(?P<b2>" + _MONTH
                        + r")|(?P<a1>" + _MONTH + r")[^\S\n]*(?:to|through|till|until|-|–|—)[^\S\n]*(?P<a2>"
                        + _MONTH + r"))", re.I)
_RANGE_JOIN = re.compile(r"[^\S\n]*[–—-][^\S\n]*|[^\S\n]+to[^\S\n]+")
_FROM = re.compile(r"(?<![A-Za-z])from(?![A-Za-z])", re.I)
_CLAUSE_EDGE = re.compile(r"[,;:(]")
_BRACKET_AFTER = re.compile(r"[^\S\n]*(?:[A-Za-z'’-]+[^\S\n]+){0," + str(COUNT_NOUN_REACH - 1) + r"}\(([^()]*)\)")
_HALF = re.compile(r"H[12]")
_FY_GAP = re.compile(r"[^\S\n]?")         # between a quarter or a half and its financial year
_SERIAL_HEADERS = frozenset({"#", "no", "sno", "srno", "sr", "slno", "serial"})
_RANK_HEADER = "rank"
_FY_FIRST_MONTH = 4                     # HCG's financial year runs April to March
_LONG_NUMBER_DIGITS = 5                 # speech reads a bare number this long as a code
# A long number is a code (a material, an item, a batch: masked, said digit by digit) after one
# of these words or in a table column headed by one; in prose it is a code too unless a count
# noun follows it ("12500 vials" is a figure, a slot).
_CODE_WORDS = r"(?:code|material|sap|id|batch|ref|no\.?|number|#)"
_CODE_LEAD = re.compile(r"(?i:(?<![A-Za-z])" + _CODE_WORDS + r")[^\S\n]*[:#]?[^\S\n]*$")
_CODE_HEADER = re.compile(r"(?i:(?<![A-Za-z])(?:code|material|sap|id|batch|ref)(?![A-Za-z]))")


class _Found(NamedTuple):
    kind: str
    family: str
    noun: Optional[str]
    value: Optional[Decimal]
    months: Optional[frozenset[tuple[Optional[int], int]]]
    start: int
    end: int
    readable: bool = True


def _number(text: str) -> Decimal:
    return Decimal(text.replace(",", ""))


def _signed(sign: Optional[str], value: Decimal) -> Decimal:
    return -value if sign and sign.strip() in ("-", "−") else value


def _month_number(word: str) -> int:
    """A month as written ("Jun", "June.", "AUG", "sept", "september") to its number, 1-12."""
    return list(speech.MONTHS).index(word.rstrip(".").lower()[:3]) + 1


def _year(y4: Optional[str], y2: Optional[str]) -> Optional[int]:
    return int(y4) if y4 else (2000 + int(y2) if y2 else None)


def _span(first: int, last: int, year: Optional[int]) -> frozenset[tuple[Optional[int], int]]:
    """The months from `first` to `last`, the year being the last month's (a span past December
    starts the year before)."""
    y = None if year is None else (year - 1 if first > last else year)
    months, m = [], first
    for _ in range((last - first) % 12 + 1):
        months.append((y, m))
        m += 1
        if m > 12:
            m, y = 1, (None if y is None else y + 1)
    return frozenset(months)


def _fy_months(first_year: int, first: int = 1, count: int = 12) -> frozenset[tuple[Optional[int], int]]:
    """`count` months of the financial year that starts in April of `first_year`, from its
    `first` month (1 is April)."""
    out = []
    for k in range(first - 1, first - 1 + count):
        month = (_FY_FIRST_MONTH - 1 + k) % 12 + 1
        out.append((first_year + (_FY_FIRST_MONTH - 1 + k) // 12, month))
    return frozenset(out)


def _family_of_unit(unit: str) -> str:
    return _UNIT_FAMILY.get(unit, _UNIT_FAMILY.get(unit.lower(), "qty:" + unit.lower()))


def count_stem(word: str) -> str:
    """A count or period noun as compared: lower case, singular ("categories" is "category")."""
    word = word.lower().strip("'’")
    if word in _COUNT_NOUNS or word in _PERIOD_LENGTH_NOUNS:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    return word[:-1] if word.endswith("s") else word


def noun_after(text: str, at: int) -> Optional[tuple[str, str, int]]:
    """The first count or period noun within COUNT_NOUN_REACH words after `at`, past any other
    words ("out-of-formulary", "of the") but no punctuation or number: ("count" or "period",
    its stem, where it ends), else None."""
    for _ in range(COUNT_NOUN_REACH):
        m = _REACH_WORD.match(text, at)
        if not m:
            return None
        stem = count_stem(m.group(1))
        if stem in _COUNT_NOUNS:
            return "count", stem, m.end()
        if stem in _PERIOD_LENGTH_NOUNS:
            return "period", stem, m.end()
        at = m.end()
    return None


def _figure(fm: speech.FigureMatch, text: str) -> Optional[_Found]:
    """A matched figure as a slot, or None for a bare number (classified later, _bare)."""
    say, m, start, end = fm.family_rule, fm.match, fm.start, fm.end
    if say is speech._say_money:
        size = speech._SCALE_VALUE.get(speech._scale(m["scale"], money=True) or "", Decimal(1))
        return _Found(FIGURE, "rupees", None, _signed(m["pre"] or m["sign"], _number(m["a"]) * size), None, start, end)
    if say is speech._say_bare_scaled:
        size = speech._SCALE_VALUE[speech._scale(m["scale"], money=False)]
        rupees = _RUPEES_AFTER.match(text, end)
        return _Found(FIGURE, "rupees", None, _signed(m["sign"], _number(m["a"]) * size), None, start,
                      rupees.end() if rupees else end)
    if say is speech._say_quantity:
        return _Found(FIGURE, _family_of_unit(m["u"]), None, _signed(m["sign"], _number(m["a"])), None, start, end)
    if say is speech._say_money_range:
        return _Found(FIGURE, "range:rupees", None, None, None, start, end)
    if say is speech._say_quantity_range:
        return _Found(FIGURE, "range:" + _family_of_unit(m["ub"]), None, None, None, start, end)
    if say is speech._say_fraction:
        found = noun_after(text, end)
        noun = found[1] if found and found[0] == "count" else None
        return _Found(FIGURE, "fraction" + (f":{noun}" if noun else ""), noun, None, None, start, end)
    if say is speech._say_number_range:
        a, b = m["a"], m["b"]
        if all(x.isdigit() and speech.YEAR_FIRST <= int(x) <= speech.YEAR_LAST for x in (a, b)) and not (
                m["sa"] or m["sb"]):
            months = frozenset((y, mo) for y in range(int(a), int(b) + 1) for mo in range(1, 13))
            return _Found(PERIOD, "window", None, None, months, start, end)
        return _Found(FIGURE, "range:count", None, None, None, start, end)
    if say is speech._say_ordinal:
        return _Found(RANK, "ordinal", None, Decimal(m["a"]), None, start, end)
    if say in (speech._say_iso_date, speech._say_numeric_date):
        return _Found(PERIOD, "date", None, None, frozenset({(int(m["y"]), int(m["m"]))}), start, end)
    if say is speech._say_day_month:
        return _Found(PERIOD, "date", None, None, frozenset({(_year(m["y4"], m["y2"]), _month_number(m["mon"]))}),
                      start, end)
    if say is speech._say_month_day_year:
        return _Found(PERIOD, "date", None, None, frozenset({(int(m["y"]), _month_number(m["mon"]))}), start, end)
    if say is speech._say_month_range:
        if not any(ch.isdigit() for ch in text[start:end]):
            return None                    # "Jun–Aug": words the model may say
        months = _span(_month_number(m["a"]), _month_number(m["b"]), _year(m["y4"], m["y2"]))
        return _Found(PERIOD, "window", None, None, months, start, end)
    if say is speech._say_month_year:
        return _Found(PERIOD, "month", None, None, frozenset({(_year(m["y4"], m["y2"]), _month_number(m["mon"]))}),
                      start, end)
    if say is speech._say_year_month:
        return _Found(PERIOD, "month", None, None, frozenset({(int(m["y"]), int(m["m"]))}), start, end)
    if say is speech._say_fy:
        first = speech._two_digit_year(m["a"])
        # "FY26" alone could be 2025-26 or 2026-27: its months are unknown.
        return _Found(PERIOD, "fy", None, None, _fy_months(first) if m["b"] else None, start, end)
    if say is speech._say_year_pair:
        return _Found(PERIOD, "fy", None, None, _fy_months(int(m["a"])), start, end)
    if say is speech._say_quarter:
        return _Found(PERIOD, "quarter", None, None, None, start, end)
    return None


_JOIN = re.compile(r"[^\S\n]*(?:–|—|-|to)[^\S\n]*")


def _movement_ends(fm: speech.FigureMatch, text: str) -> list[_Found]:
    """A range speech reads ("61.20% to 70.10%", "₹1.2 to 1.5 Cr") that is the two ends of a
    movement, because "from" comes before it in its clause ("rose from 61.20% to 70.10%"): two
    figures, each with the range's unit and scale. Else []."""
    say, m = fm.family_rule, fm.match
    if say not in (speech._say_quantity_range, speech._say_money_range):
        return []
    first_end = m.end("ua") if say is speech._say_quantity_range and m["ua"] else m.end("a")
    join = _JOIN.match(text, first_end)
    edge = max((e.end() for e in _CLAUSE_EDGE.finditer(text, 0, fm.start)), default=0)
    if not join or "to" not in join.group(0) or not _FROM.search(text, edge, fm.start):
        return []
    if say is speech._say_money_range:
        family = "rupees"
        size = speech._SCALE_VALUE[speech._scale(m["scale"], money=bool(m["cur"]))]
    else:
        family, size = _family_of_unit(m["ub"]), Decimal(1)
    return [_Found(FIGURE, family, None, _signed(m["sa"], _number(m["a"]) * size), None, fm.start, first_end),
            _Found(FIGURE, family, None, _signed(m["sb"], _number(m["b"]) * size), None, join.end(), fm.end)]


def _masks(text: str, extra: tuple[tuple[int, int], ...]) -> list[tuple[int, int]]:
    """Where `text` writes a name that holds digits: a product (speech.product_names, for_slots)
    and a hyphenated name part, besides `extra` (a table's serial cells)."""
    spans = list(extra)
    spans += [(p.start, p.pack_end) for p in speech.product_names(text, for_slots=True)]
    for m in _HYPHEN_NAME.finditer(text):
        word = (m["a"] or m["b"]).lower()
        if re.fullmatch(_MONTH, word) or count_stem(word) in _COUNT_NOUNS | _PERIOD_LENGTH_NOUNS:
            continue
        spans.append((m.start(), m.end()))
    return spans


def _blank(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        chars[start:end] = _MASK * (end - start)
    return "".join(chars)


def _bare(text: str, start: int, end: int, value: Decimal, digits: bool) -> _Found:
    """A bare number, in digits or words, as a slot, by its context (the first that applies):
    after "top" or "bottom" the size of a ranking; before a count noun a count; a whole number
    1900-2099 a year; before a period noun a period length; else a count of nothing named. A
    unit word after it is part of it ("98.42 percent"), and a day number after a month is a date
    ("Aug 26")."""
    absorbed = _ABSORBED.match(text, end)
    if absorbed:
        unit = absorbed["u"].lower()
        family = next(family for head, family in _ABSORBED_FAMILY if unit.startswith(head))
        return _Found(FIGURE, family, None, value, None, start, absorbed.end())
    month = _MONTH_BEFORE.search(text, 0, start)
    if digits and month and value == value.to_integral_value() and 1 <= value <= 31:
        return _Found(PERIOD, "date", None, None, frozenset({(None, _month_number(month["mon"]))}), month.start(), end)
    noun = noun_after(text, end)
    if _RANK_LEAD.search(text, 0, start):
        stem = noun[1] if noun and noun[0] == "count" else None
        return _Found(RANK, "rank" + (f":{stem}" if stem else ""), stem, value, None, start, end)
    if noun and noun[0] == "count":
        return _Found(FIGURE, f"count:{noun[1]}", noun[1], value, None, start, end)
    whole = value == value.to_integral_value()
    if whole and speech.YEAR_FIRST <= value <= speech.YEAR_LAST:
        year = int(value)
        return _Found(PERIOD, "year", None, None, frozenset((year, m) for m in range(1, 13)), start, end)
    if noun:
        return _Found(PERIOD, f"length:{noun[1]}", noun[1], value, None, start, end)
    return _Found(FIGURE, "count", None, value, None, start, end)


def _family_base(family: str) -> str:
    return family.split(":")[0] if family.startswith("count") else family


def _merge_ranges(text: str, found: list[_Found]) -> list[_Found]:
    """Two figures of one family joined only by a dash, or by "to" with no "from" earlier in
    their clause ("₹1.2 Cr – ₹1.5 Cr", "95% to 98%"), are one range, as speech says them; two
    bare numbers joined by a slash that is no fraction ("24/7", "26/08") are one figure nobody
    can read aloud."""
    out: list[_Found] = []
    for f in found:
        last = out[-1] if out else None
        between = text[last.end:f.start] if last else ""
        if (last and last.kind == f.kind == FIGURE and between == "/" and last.family.startswith("count")
                and f.family.startswith("count")):
            out[-1] = _Found(FIGURE, "unreadable", None, None, None, last.start, f.end, False)
            continue
        if (last and last.kind == f.kind == FIGURE and not last.family.startswith(("range", "unreadable"))
                and _family_base(last.family) == _family_base(f.family) and _RANGE_JOIN.fullmatch(between)):
            clause = text[:last.start]
            edge = max((m.end() for m in _CLAUSE_EDGE.finditer(clause)), default=0)
            if "to" not in between or not _FROM.search(clause, edge):
                out[-1] = _Found(FIGURE, "range:" + _family_base(f.family), f.noun, None, None, last.start, f.end)
                continue
        out.append(f)
    return out


def _windows(text: str, found: list[_Found]) -> list[_Found]:
    """A month slot after a month word that opens a window ("June to August 2026", "between June
    and August 2026") is that whole window."""
    out = []
    for f in found:
        opening = _WINDOW_OPEN.search(text, 0, f.start) if f.kind == PERIOD and f.family == "month" else None
        if opening and f.months and len(f.months) == 1:
            ((year, last),) = f.months
            first = _month_number(opening["a"] or opening["b"])
            f = _Found(PERIOD, "window", None, None, _span(first, last, year), opening.start(), f.end)
        out.append(f)
    return out


def _bind(text: str, found: list[_Found]) -> list[_Found]:
    """A period length takes the months of the window it is given with: one in its own clause,
    or in a bracket that opens within COUNT_NOUN_REACH words after its noun ("the last three
    months (Jun–Aug 2026)"); a quarter or a half before a financial year, that year's months."""
    out = []
    for k, f in enumerate(found):
        if f.kind == PERIOD and f.family.startswith("length:"):
            noun = noun_after(text, f.end)
            bracket = _BRACKET_AFTER.match(text, noun[2]) if noun else None
            months = None
            if bracket:
                months = _window_in(text, bracket.start(1), bracket.end(1), found)
            if months is None:
                left = max((m.end() for m in re.finditer(r"[,;:.]", text[:f.start])), default=0)
                right = re.search(r"[,;:.]", text[f.end:])
                months = _window_in(text, left, f.end + right.start() if right else len(text), found)
            f = f._replace(months=months)
        if f.kind == PERIOD and f.family in ("quarter", "half"):
            fy = found[k + 1] if k + 1 < len(found) else None
            number = int(text[f.start + 1:f.end])
            if fy and fy.family == "fy" and fy.months and _FY_GAP.fullmatch(text[f.end:fy.start]):
                first_year = min(year for year, _m in fy.months)
                size = 3 if f.family == "quarter" else 6
                f = f._replace(months=_fy_months(first_year, (number - 1) * size + 1, size))
        out.append(f)
    return out


def _window_in(text: str, start: int, end: int, found: list[_Found]) -> Optional[frozenset]:
    for f in found:
        if f.kind == PERIOD and f.family == "window" and start <= f.start and f.end <= end:
            return f.months
    m = _WORD_SPAN.search(text, start, end)
    if m:
        first, last = (m["a1"], m["a2"]) if m["a1"] else (m["b1"], m["b2"])
        return _span(_month_number(first), _month_number(last), None)
    return None


def _find(text: str, serial: tuple[tuple[int, int], ...] = (), ranks: tuple[tuple[int, int], ...] = (),
          table: bool = False, codes: tuple[tuple[int, int], ...] = ()) -> tuple[list[_Found], list[str]]:
    """The slots of one line of plain text, in order, and the names with digits it writes (codes,
    long numbers that read as codes, hyphenated names). `serial` are table cells that only number
    the rows (kept as text), `ranks` cells of a rank column (ordinal slots), `codes` cells of a code
    column (names); `table` whether the line is a table row (a long number in a column that is no
    code column is a figure)."""
    masks = _masks(text, serial + ranks + codes)
    blanked = _blank(text, masks)
    names = [text[s:e] for s, e in masks if (s, e) not in serial and (s, e) not in ranks and text[s:e].strip()]
    found: list[_Found] = [_Found(RANK, "ordinal", None, _number(text[s:e].strip()), None, s, e) for s, e in ranks]
    bare: list[tuple[int, int, Decimal, bool]] = []
    matches = speech.figure_matches(blanked)
    for k, fm in enumerate(matches):
        written = text[fm.start:fm.end]
        if fm.family_rule is speech._say_code:
            after = matches[k + 1] if k + 1 < len(matches) else None
            if _HALF.fullmatch(written) and after and after.family_rule is speech._say_fy \
                    and _FY_GAP.fullmatch(text[fm.end:after.start]):
                found.append(_Found(PERIOD, "half", None, None, None, fm.start, fm.end))
            else:
                names.append(written)
            continue
        if fm.family_rule is speech._say_number:
            number = fm.match["a"]
            if not fm.match["sign"] and number.isdigit() and len(number) >= _LONG_NUMBER_DIGITS and _code(
                    text, fm.start, fm.end, table):
                names.append(written)          # a material code, read digit by digit
                continue
            bare.append((fm.start, fm.end, _signed(fm.match["sign"], _number(number)), True))
            continue
        ends = _movement_ends(fm, blanked)
        if ends:
            found += ends
            continue
        slot = _figure(fm, blanked)
        if slot is not None:
            found.append(slot)
    taken = [(f.start, f.end) for f in found] + [(s, e) for s, e, _v, _d in bare] + masks
    for start, end, value in speech.number_word_spans(blanked):
        if not any(s < end and start < e for s, e in taken):
            words = text[start:end].lower().replace("-", " ").split()
            if words and words[-1] in speech._ORDINAL_UNITS | speech._ORDINAL_TEENS | speech._ORDINAL_TENS:
                found.append(_Found(RANK, "ordinal", None, value, None, start, end))
            else:
                bare.append((start, end, value, False))
    found += [_bare(text, start, end, value, digits) for start, end, value, digits in bare]
    found.sort(key=lambda f: f.start)
    found = _bind(text, _windows(text, _merge_ranges(text, found)))
    return found, names


def _code(text: str, start: int, end: int, table: bool) -> bool:
    """True when the long bare number at [start, end) reads as a code: after a code word
    ("material 10002345", "code: 10002345"), or in prose with no count noun after it; never a
    count ("used 12500 vials") or a table cell outside a code column."""
    if _CODE_LEAD.search(text, 0, start):
        return True
    if table:
        return False
    noun = noun_after(text, end)
    return not (noun and noun[0] == "count")


def slot_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each figure that slot_answer would make a slot of, in one line of plain
    text with its signs placed (speech.place_signs)."""
    found, _names = _find(text)
    return [(f.start, f.end) for f in found]


def _table_cells(line: str) -> list[tuple[int, int]]:
    """(start, end) of each cell's text in a table row, spaces left out."""
    bars = [k for k, ch in enumerate(line) if ch == "|"]
    cells = []
    for a, b in zip(bars, bars[1:]):
        start, end = a + 1, b
        while start < end and line[start] == " ":
            start += 1
        while end > start and line[end - 1] == " ":
            end -= 1
        cells.append((start, end))
    return cells


def _serial_columns(rows: list[str]) -> tuple[set[int], set[int], set[int]]:
    """The columns of one table (its header first, rule left out) that number its rows or hold
    codes: by their header ("#", "No.", "S. No.", "Sr", "Rank"; "Material code"), or because their
    cells are 1..n in order. A rank column's cells are ordinal slots; a serial column's stay text;
    a code column's are names the reply may write after a code word. (serial, rank, code) column
    indexes."""
    if not rows:
        return set(), set(), set()
    cells = [[row[s:e] for s, e in _table_cells(row)] for row in rows]
    header, body = cells[0], cells[1:]
    serial, rank, code = set(), set(), set()
    for c, name in enumerate(header):
        key = re.sub(r"[\s.]", "", name.lower())
        column = [row[c].strip() for row in body if c < len(row)]
        numbered = len(column) >= 2 and column == [str(n) for n in range(1, len(column) + 1)]
        if key == _RANK_HEADER and column and all(v.isdigit() for v in column):
            rank.add(c)
        elif key in _SERIAL_HEADERS or numbered:
            serial.add(c)
        elif _CODE_HEADER.search(name):
            code.add(c)
    return serial, rank, code


# ---- statements ----
def _statement_spans(raws: list[_Raw]) -> dict[int, list[tuple[int, int, int]]]:
    """For each line, (start, end, statement index) of its statements, as speech._statements
    reads the normalised answer: fillers left out, an unfinished lead-in joined to the line
    straight after it. A heading is prose here; a table holds none."""
    out: dict[int, list[tuple[int, int, int]]] = {}
    index = 0
    lead: Optional[tuple[int, int, int]] = None
    for k, raw in enumerate(raws):
        if raw.kind in (TABLE, RULE):
            lead = None
            continue
        offset = 2 if raw.kind == BULLET else 0
        body = raw.plain[offset:]
        pieces, cursor = [], 0
        for sentence in speech._split_sentences(body):
            at = body.find(sentence, cursor)
            cursor = at + len(sentence)
            if not speech._FILLER.match(sentence):
                pieces.append((offset + at, offset + cursor))
        if lead is not None and raw.follows and pieces:
            line, a, b = lead
            out.setdefault(line, []).append((a, b, index))
            s, e = pieces.pop(0)
            out.setdefault(k, []).append((s, e, index))
            index += 1
        lead = None
        if pieces and speech._UNFINISHED.search(raw.plain[pieces[-1][0]:pieces[-1][1]]):
            s, e = pieces.pop()
            lead = (k, s, e)
        for s, e in pieces:
            out.setdefault(k, []).append((s, e, index))
            index += 1
    return out


# ---- the answer, slotted ----
_KIND_WORDS = {
    "rupees": "rupees", "percent": "percent", "pp": "percentage points", "bps": "basis points", "days": "days",
    "times": "times", "count": "count", "unreadable": "figure", "fraction": "fraction",
    "window": "range of months", "month": "month", "year": "year", "fy": "financial year", "quarter": "quarter",
    "half": "half year", "date": "date", "ordinal": "ordinal", "rank": "size of a ranking",
}


def _plural(noun: str) -> str:
    return _PLURALS.get(noun, noun + "s")


def kind_words(slot: Slot) -> str:
    """What kind of number a slot is, in words, never its value: "rupees", "count of brands",
    "number of months", "size of a ranking of brands", "range of percent"."""
    family = slot.family
    if family.startswith("range:"):
        return "range of " + kind_words(slot._replace(family=family[len("range:"):]))
    if family.startswith("qty:"):
        return f"quantity in {family[len('qty:'):]}"
    if family.startswith("length:"):
        return f"number of {_plural(slot.noun or family.split(':')[1])}"
    head = family.split(":")[0]
    words = _KIND_WORDS.get(head, head)
    return f"{words} of {_plural(slot.noun)}" if slot.noun and head in ("count", "fraction", "rank") else words


def same_value(slot: Slot) -> tuple[str, str]:
    """What two F slots share when a listener hears one value twice: the family (so 3 hospitals
    and 3 brands are two values) and the words said."""
    return slot.family, slot.said


def legend(slotted: Slotted, twins: Optional[dict[str, str]] = None) -> str:
    """Each visible slot's id and kind in words (kind_words), and "(same value as F1)" after each
    F slot `twins` maps to the earlier one it repeats (voice_attribution.twins: the same value of
    the same subject and month): the model never sees a value, so without it "compliance was
    {F1}, with {F2} of the drug cost ..." says one figure twice when F2 repeats F1 (the voice
    summary rejects that: voice_attribution.repeated)."""
    parts = []
    for s in slotted.slots:
        if s.hidden:
            continue
        twin = (twins or {}).get(s.id)
        parts.append(f"{s.id} {kind_words(s)}" + (f" (same value as {twin})" if twin else ""))
    return "; ".join(parts)


@lru_cache(maxsize=READINGS_CACHED)
def slot_answer(answer: str) -> Slotted:
    """The answer with every figure a slot (see the module docstring). Cached: a review and the
    message it is for read the same answer."""
    raws, dropped = _normalise(answer)
    statements = _statement_spans(raws)
    serial_of: dict[int, tuple[tuple[int, int], ...]] = {}
    rank_of: dict[int, tuple[tuple[int, int], ...]] = {}
    code_of: dict[int, tuple[tuple[int, int], ...]] = {}
    k = 0
    while k < len(raws):
        if raws[k].kind not in (TABLE, RULE):
            k += 1
            continue
        block = []
        while k < len(raws) and raws[k].kind in (TABLE, RULE):
            block.append(k)
            k += 1
        rows = [j for j in block if raws[j].kind == TABLE]
        serial, rank, code = _serial_columns([raws[j].plain for j in rows])
        for j in rows[1:]:
            cells = _table_cells(raws[j].plain)
            serial_of[j] = tuple(cells[c] for c in sorted(serial) if c < len(cells))
            code_of[j] = tuple(cells[c] for c in sorted(code) if c < len(cells))
            rank_of[j] = tuple(cells[c] for c in sorted(rank) if c < len(cells))
    founds: list[list[_Found]] = []
    masked: set[str] = set()
    for k, raw in enumerate(raws):
        if raw.kind == RULE:
            founds.append([])
            continue
        found, names = _find(raw.plain, serial_of.get(k, ()), rank_of.get(k, ()), raw.kind == TABLE,
                             code_of.get(k, ()))
        for at in raw.unread:
            later = [f for f in found if f.start >= at]
            if later:
                found[found.index(later[0])] = later[0]._replace(readable=False)
        founds.append(found)
        masked.update(names)
    # the view: whole lines within MAX_ANSWER_CHARS, slots as tokens
    counters = {FIGURE: 0, PERIOD: 0, RANK: 0}
    slots: list[Slot] = []
    lines: list[Line] = []
    shown = 0
    for k, (raw, found) in enumerate(zip(raws, founds)):
        text, tokens, at = [], [], 0
        line_slots = []
        for f in found:
            counters[f.kind] += 1
            slot_id = f"{f.kind}{counters[f.kind]}"
            token = "{" + slot_id + "}"
            text.append(raw.plain[at:f.start])
            start = sum(len(t) for t in text)
            text.append(token)
            tokens.append((slot_id, start, start + len(token)))
            at = f.end
            line_slots.append((slot_id, f))
        text.append(raw.plain[at:])
        tokened = "".join(text)
        joined = len(tokened) + (1 if lines else 0)          # with the line break before it
        hidden = bool(lines and lines[-1].hidden) or shown + joined > MAX_ANSWER_CHARS
        if not hidden:
            shown += joined
        lines.append(Line(raw.kind, raw.plain, tokened, tuple(tokens), raw.follows, hidden))
        for slot_id, f in line_slots:
            statement = next((index for s, e, index in statements.get(k, ()) if s <= f.start < e), None)
            written = raw.plain[f.start:f.end]
            said = speech.say_slot(written, f.family) if f.readable and f.family != "unreadable" else ""
            slots.append(Slot(slot_id, f.kind, written, f.family, f.noun, f.value, f.months,
                              f.readable and f.family != "unreadable", said, k, f.start, f.end, statement,
                              hidden))
    view = "\n".join(line.text for line in lines if not line.hidden)
    products = frozenset((p.stem.upper(), _strengths(p.pack)) for line in lines
                         for p in speech.product_names(line.plain, for_slots=True))
    if dropped:
        log.info("voice.slots dropped_number_chars=%d", dropped)
    return Slotted(tuple(lines), tuple(slots), view, frozenset(masked), products, dropped,
                   {s.id: s for s in slots}, frozenset(s.id for s in slots if not s.hidden))


_STRENGTH_PART = re.compile(r"\d+(?:\.\d+)?(?:(?i:mcg|mg|gm|g|ml|iu)|%)")


def _strengths(pack: str) -> str:
    """A pack's strengths only, as compared: its form words may be left out when it is said."""
    return "/".join(m.group(0).upper() for m in _STRENGTH_PART.finditer(pack or ""))


# ---- the question ----
def slot_question(question: str, slotted: Slotted) -> str:
    """The question as the model is shown it: braces and number characters as in the answer,
    each of its numbers shown as the first visible slot of the answer with the same kind and
    value (a period by its months, one of the same family first: "Jun–Aug 2026" is the
    window, not the "three" of "the last three months" bound to it), else NOT_IN_ANSWER. Codes
    stay as written."""
    text, _dropped = _clean(question or "")
    found, _names = _find(text)
    out, at = [], 0
    for f in found:
        match = same_slot(slotted, f)
        out.append(text[at:f.start] + ("{" + match.id + "}" if match else NOT_IN_ANSWER))
        at = f.end
    out.append(text[at:])
    return "".join(out)[:MAX_QUESTION_CHARS]


def same_slot(slotted: Slotted, found: _Found) -> Optional[Slot]:
    """The first visible slot with the kind and value of a figure `found` elsewhere (_find), one
    of its family first."""
    same = [s for s in slotted.slots if not s.hidden and s.kind == found.kind and _same(s, found)]
    return next((s for s in same if s.family == found.family), same[0] if same else None)


def _same(slot: Slot, found: _Found) -> bool:
    if found.kind == PERIOD:
        return found.months is not None and slot.months == found.months
    if found.kind == FIGURE:
        return found.value is not None and slot.family == found.family and slot.value == found.value
    return found.value is not None and slot.value == found.value


# ---------------------------------------------------------------------------------------------
# The reply
# ---------------------------------------------------------------------------------------------

_LOOSE_TOKEN = re.compile(r"\{\s*([FfPpNn])\s*0*([1-9]\d{0,2})\s*\}")
TOKEN = re.compile(r"\{([FPN])([1-9]\d{0,2})\}")
_BRACKETED_ID = re.compile(r"[\[(<]\s*[FPN]\d{1,3}\s*[\])>]")
_BARE_ID = re.compile(r"(?<![A-Za-z0-9{])[FPN]\d{1,3}(?![A-Za-z0-9}])")
# What may touch a token: before it a space, "(", a dash or a rupee sign; after it a space, a mark
# that ends a clause, ")", a dash or a unit (read in step 4); after a period slot also its
# possessive ("{P5}'s spend"). A hyphen glued to a word stays a fault ("{F3}-month").
_BEFORE_OK = frozenset(" (₹—–")
_AFTER_OK = frozenset(" ,.;:)%—–")
_POSSESSIVE = re.compile(r"['’]s(?![A-Za-z])")
# Characters no reply may hold: private use (render's own stand-ins for the slots), surrogates,
# unassigned code points.
_NOT_TEXT = frozenset({"Co", "Cs", "Cn"})
_CURRENCY_WORDS = r"₹|Rs\.?|INR|rupees?"
_UNIT_BEFORE = re.compile(r"(?:(?<![A-Za-z])(?P<w>Rs\.?|INR|rupees?|minus|plus|negative|FY|Q|year|" + _MONTH
                          + r")[^\S\n]?|(?P<s>₹))$", re.I)
_UNIT_AFTER = re.compile(r"[^\S\n]?(?P<u>%|(?i:per[^\S\n]?cent|percent|percentage[^\S\n]+points?|pp|basis[^\S\n]+points?"
                         r"|bps|days?|times|fold|lakhs?|lacs?|thousand|crores?|cr|million|mn|billion|hundred|rupees?)"
                         r"|d|x|L|K|M)(?![A-Za-z])")
_SIGN_WORDS = frozenset({"minus", "plus", "negative"})
_ORDINAL_BEFORE = frozenset({"ranked", "came", "was", "is", "at"})
_ORDINAL_AFTER = frozenset({"highest", "lowest", "largest", "smallest", "place"})
_WORD_BEFORE = re.compile(r"([A-Za-z]+)[^\S\n]*$")
_WORD_AFTER = re.compile(r"[^\S\n]*([A-Za-z]+)")
_SCALE_ALONE = re.compile(_W + r"(?:hundreds?|thousands?|lakhs?|lacs?|crores?|millions?|billions?|trillions?"
                          r"|dozens?)(?![A-Za-z])", re.I)
# Words that say a number without a digit or a number word: a multiple of four or more, a count
# ("a couple", "a few", "a pair", "a fortnight", "a decade", "the nineties"), a share ("a
# majority", "per mille"), "both" (two) unless it is "both ... and ...".
_NUMBER_PHRASES = re.compile(
    _W + r"(?:nil|\w+fold|a\s+quarter\s+of|(?:single|double|triple)[\s-]+digits?|quadrupl\w*|quintupl\w*"
    r"|sextupl\w*|couple|few|pair|trio|handful|fortnights?|decades?|mille|majority|minority"
    r"|(?:twent|thirt|fort|fift|sixt|sevent|eight|ninet)ies|teens|both(?![^,.;:]*\sand\s))(?![A-Za-z])", re.I)
MULTIPLE_WORDS = re.compile(_W + r"(?:half|halved|halve|twice|double|doubled|triple|tripled|thrice)(?![A-Za-z])",
                            re.I)
_NEUTRAL = "figure"                    # what a token is read as by the format and style checks
# A number the reply writes in digits, with the scale or unit word after it ("₹300.21 Cr").
_DIGITS = re.compile(r"\S*\d\S*(?:[^\S\n](?:L|K|M|Cr|(?i:crores?|lakhs?|lacs?|pp|bps|days?|percent))(?![A-Za-z]))?")


class Use(NamedTuple):
    """One slot used in a reply: its id and where its token is in Reply.text."""
    id: str
    start: int
    end: int


class Reply(NamedTuple):
    """A parsed reply: its text with each token canonical and each repeated unit taken out, the
    slot uses in order, the first fault (None when it parsed) with the parts at fault (`items`,
    for the correction; never logged), and each multiple word ("doubled") it says, with where,
    for the claim check to prove or reject."""
    text: str
    uses: tuple[Use, ...]
    fault: Optional[str]
    items: tuple[str, ...]
    multiples: tuple[tuple[str, int], ...]

    @property
    def neutral(self) -> str:
        """The text with each token as a plain word, for the format and style checks."""
        return TOKEN.sub(_NEUTRAL, self.text)


def _faulty(text: str, fault: str, items: list[str]) -> Reply:
    return Reply(text, (), fault, tuple(items), ())


def _unit_key(word: str) -> str:
    """A unit, scale, sign or period word beside a token, as compared."""
    low = _SPACES.sub(" ", word.strip().lower())
    if re.fullmatch(_CURRENCY_WORDS, low, re.I) or low == "₹":
        return "rupees"
    if low in ("%", "percent", "per cent", "percent"):
        return "percent"
    if low in ("pp", "percentage point", "percentage points"):
        return "pp"
    if low in ("bps", "basis point", "basis points"):
        return "bps"
    if low in ("d", "day", "days"):
        return "days"
    if low in ("times", "x", "fold"):
        return "times"
    if low in _SIGN_WORDS:
        return "sign"
    if low in ("fy", "q", "year"):
        return {"fy": "fy", "q": "quarter", "year": "year"}[low]
    if re.fullmatch(_MONTH, word.strip()):
        return f"month:{_month_number(word.strip())}"
    scale = speech._scale(word.strip(), money=True)
    return f"scale:{scale}" if scale else f"other:{low}"


def _slot_scale(slot: Slot) -> Optional[str]:
    m = re.search(r"(" + speech._MONEY_SCALE + r")\s*$", slot.text)
    return speech._scale(m.group(1), money=True) if m else None


def _own(slot: Slot, key: str) -> bool:
    """True when the unit `key` beside `slot` is the slot's own (said once, by the slot)."""
    family = slot.family[len("range:"):] if slot.family.startswith("range:") else slot.family
    if slot.kind == PERIOD:
        if key.startswith("month:"):
            months = {m for _y, m in slot.months or ()}
            return slot.family in ("month", "date") and months == {int(key.split(":")[1])}
        return key == {"fy": "fy", "quarter": "quarter", "year": "year"}.get(slot.family)
    if key.startswith("scale:"):
        return family == "rupees" and _slot_scale(slot) == key.split(":")[1]
    if family.startswith("qty:"):
        return key == f"other:{family[len('qty:'):]}"
    return key == family


def _period_word(key: str) -> bool:
    return key.startswith("month:") or key in ("fy", "quarter", "year")


def parse(content: str, slotted: Slotted) -> Reply:
    """Read a reply written with slots (see the module docstring), in order; the first fault ends
    it: format (a private-use, surrogate or unassigned character: render says each slot through a
    private-use character), unknown_slot, malformed_slot, slot_unit, slot_kind, free_number."""
    text = _LOOSE_TOKEN.sub(lambda m: "{" + m.group(1).upper() + str(int(m.group(2))) + "}", (content or "").strip())
    if any(unicodedata.category(ch) in _NOT_TEXT for ch in text):
        return _faulty(text, "format", [])
    visible = slotted.visible
    unknown = [m.group(0) for m in TOKEN.finditer(text) if m.group(1) + m.group(2) not in visible]
    if NOT_IN_ANSWER in text or unknown:
        return _faulty(text, "unknown_slot", unknown or [NOT_IN_ANSWER])
    # step 3: written as shown
    outside = TOKEN.sub(lambda m: " " * len(m.group(0)), text)
    bad = [m.group(0) for m in _BRACKETED_ID.finditer(outside)]
    bad += [m.group(0) for m in _BARE_ID.finditer(outside) if m.group(0) not in slotted.masked or m.group(0) in visible]
    brace = min((k for k in (outside.find("{"), outside.find("}")) if k >= 0), default=None)
    if brace is not None:
        bad.append(outside[max(0, brace - 3):brace + 9].strip())
    for m in TOKEN.finditer(text):
        before = text[m.start() - 1] if m.start() else " "
        after = text[m.end()] if m.end() < len(text) else " "
        glued_unit = after.isalpha() and _UNIT_AFTER.match(text, m.end()) and _UNIT_AFTER.match(text, m.end()).start(
            "u") == m.end()
        possessive = m.group(1) == PERIOD and _POSSESSIVE.match(text, m.end())
        if before not in _BEFORE_OK or (after not in _AFTER_OK and not glued_unit and not possessive):
            bad.append(text[max(0, m.start() - 1):m.end() + 1])
    if bad:
        return _faulty(text, "malformed_slot", bad)
    # step 4: units, scales, signs and period words beside a slot
    wrong: list[str] = []
    cuts: list[tuple[int, int]] = []
    for m in TOKEN.finditer(text):
        slot = slotted.slot(m.group(1) + m.group(2))
        before = _UNIT_BEFORE.search(text, 0, m.start())
        if before:
            word = before["w"] or before["s"]
            key = _unit_key(word)
            relevant = key in ("rupees", "sign") or (slot.kind == PERIOD and _period_word(key))
            if word == "may":
                relevant = False                # the verb
            if relevant and key != "sign" and _own(slot, key):
                cuts.append((before.start(), m.start()))
            elif relevant:
                wrong.append(text[before.start():m.end()])
        after = _UNIT_AFTER.match(text, m.end())
        if after and slot.kind != PERIOD:
            key = _unit_key(after["u"])
            if _own(slot, key):
                cuts.append((m.end(), after.end()))
            else:
                wrong.append(text[m.start():after.end()])
    if wrong:
        return _faulty(text, "slot_unit", wrong)
    for start, end in sorted(cuts, reverse=True):
        text = text[:start] + " " + text[end:]
    if cuts:                                   # the gaps a unit word leaves, closed up
        text = re.sub(r"[^\S\n]+([,.;:)])", r"\1", re.sub(r"[^\S\n]{2,}", " ", text)).strip()
    # step 5: each slot used as its own kind of number
    misused: list[str] = []
    for m in TOKEN.finditer(text):
        slot = slotted.slot(m.group(1) + m.group(2))
        word_before = _WORD_BEFORE.search(text, 0, m.start())
        before = word_before.group(1).lower() if word_before else ""
        word_after = _WORD_AFTER.match(text, m.end())
        after = word_after.group(1).lower() if word_after else ""
        ranked = slot.kind == RANK and slot.family.startswith("rank")
        ok = True
        if before in ("top", "bottom") and not ranked:
            ok = False
        elif ranked and before not in ("top", "bottom"):
            ok = False
        elif slot.family == "ordinal" and before not in _ORDINAL_BEFORE and after not in _ORDINAL_AFTER:
            ok = False
        elif slot.kind == PERIOD and not slot.family.startswith("length:") and (
                count_stem(after) in _COUNT_NOUNS or _UNIT_AFTER.match(text, m.end())):
            ok = False
        if ok and slot.noun and (slot.family.split(":")[0] in ("count", "fraction", "length", "rank")):
            noun = noun_after(text, m.end())
            ok = bool(noun) and noun[1] == slot.noun
        elif ok and slot.family == "count" and after and count_stem(after) in _COUNT_NOUNS | _PERIOD_LENGTH_NOUNS:
            ok = False                         # a count of nothing named, said of something
        if not ok:
            misused.append(text[word_before.start() if word_before else m.start():
                                word_after.end() if word_after else m.end()].strip())
    if misused:
        return _faulty(text, "slot_kind", misused)
    # step 6: no number of the reply's own
    blanked = _blank(text, _named_spans(text, slotted) + [(m.start(), m.end()) for m in TOKEN.finditer(text)])
    free = [m.group(0).replace(_MASK, "").strip(",.;:()") for m in _DIGITS.finditer(blanked)]
    words = speech.number_word_spans(blanked)
    free += [text[s:e] for s, e, _v in words]
    free += [m.group(0) for m in _SCALE_ALONE.finditer(blanked)
             if not any(s <= m.start() < e for s, e, _v in words)]   # "five lakh" is one number
    free += [m.group(0) for m in _NUMBER_PHRASES.finditer(blanked)]
    free += [ch for ch in blanked if unicodedata.category(ch)[0] == "N" and not ch.isdigit()]
    if free:
        return _faulty(text, "free_number", [_hinted(item, slotted) for item in free])
    uses = tuple(Use(m.group(1) + m.group(2), m.start(), m.end()) for m in TOKEN.finditer(text))
    multiples = tuple((m.group(0).lower(), m.start()) for m in MULTIPLE_WORDS.finditer(blanked))
    return Reply(text, uses, None, (), multiples)


def _named_spans(text: str, slotted: Slotted) -> list[tuple[int, int]]:
    """Where the reply writes a name with digits that the answer writes: a code, a long number
    after a code word (anywhere else it would be a quantity of the reply's own), a hyphenated
    name, a product with the same brand words and strengths (its form words may be left out)."""
    spans = []
    for name in slotted.masked:
        code = name.isdigit()                  # a long number: said only as a code ("material 10002345")
        for m in re.finditer(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", text):
            if not code or _CODE_LEAD.search(text, 0, m.start()):
                spans.append((m.start(), m.end()))
    for p in speech.product_names(text, for_slots=True):
        if (p.stem.upper(), _strengths(p.pack)) in slotted.products:
            spans.append((p.start, p.pack_end))
    return spans


def _hinted(item: str, slotted: Slotted) -> str:
    """A free number, with the one visible slot whose text it is when there is exactly one:
    '"2026" -> {P1}'."""
    same = [s.id for s in slotted.slots if not s.hidden and s.text == item.strip(",.;:")]
    return f'"{item}" -> {{{same[0]}}}' if len(same) == 1 else f'"{item}"'


# ---------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------

class Rendered(NamedTuple):
    """A reply with its slots filled: `written` with each slot's text as the answer writes it,
    `ear_words` how many words that is once for the ear (speech.for_the_ear: a pack and a code
    beside its hospital are not said), `spoken` the words the voice says."""
    written: str
    ear_words: int
    spoken: str


_SENTENCE_START = re.compile(r"(^|[.!?]\s+)([a-z])")
_PRIVATE_USE = 0xE000


def _capitalised(text: str) -> str:
    return _SENTENCE_START.sub(lambda m: m.group(1) + m.group(2).upper(), text)


def render(reply: Reply, slotted: Slotted, answer: str) -> Rendered:
    """Fill a parsed reply's slots. The words written fill each token with the slot's text; the
    words spoken read the reply around a private-use character per slot use and put each slot's
    own words (Slot.said) in its place, so nothing next to a slot changes how it is read ("₹12"
    beside "Aug 2026" is never a date)."""
    def fill(m: re.Match) -> str:
        return slotted.slot(m.group(1) + m.group(2)).text

    written = _capitalised(TOKEN.sub(fill, reply.text))
    ear_words = len(speech.for_the_ear(written, answer).split())
    said: list[str] = []

    def hold(m: re.Match) -> str:
        said.append(slotted.slot(m.group(1) + m.group(2)).said)
        return chr(_PRIVATE_USE + len(said) - 1)

    held = TOKEN.sub(hold, reply.text)
    spoken = speech.speak(speech.for_the_ear(held, answer))
    for k, words in enumerate(said):
        spoken = spoken.replace(chr(_PRIVATE_USE + k), words)
    return Rendered(written, ear_words, speech._end(_capitalised(spoken)))
