"""What the voice assistant says aloud: a short spoken version of a chat turn, written for the ear.

The chat pipeline (orchestrator.answer, saved by chat_service) ends every turn with one result:
an answer, a clarifying question or an error. The screen shows it in full; the voice says a
short version of it. A figure the voice says can never differ from a figure the answer states:

  answer  a spoken summary of the whole answer (the analysis model writes it with the answer and
          app/ai/voice_summary.py checks it; build_speech gets it as `summary`), or, without
          one, the code reading: a short
          answer whole (at most MAX_SENTENCES sentences, about MAX_WORDS words), and a long one
          (needs_summary) as its first statement only (LONG_ANSWER_SENTENCES), with its second
          when that one qualifies it ("However, this figure is provisional.": _qualifies),
          markdown removed, fillers ("Here's the breakdown:") left out, figures turned into
          words. A first statement is never cut where the cut would drop a qualifying clause
          (", excluding returns ..."). Nothing is
          added after either. A checked and an unchecked answer are spoken alike: the caller
          takes the orchestrator's ⚠️ banner off first (voice_reply.without_caveat). When the
          answer has nothing that can be read aloud, the short apology CANT_READ.
  clarify the question and up to MAX_OPTIONS of its choices.
  error   a fixed short apology. The error text is for the screen and the logs, not the ear.

Before words are spoken, for_the_ear() leaves out what a listener does not need: a hospital's
plant code said right beside that hospital's name ("HCG KR Bangalore (hospital code HC05)" is
"HCG KR Bangalore"), and a product's strength and pack when its brand word alone names one
product in the answer ("ZAVIEDGE 2GM/0.5MG INJ VIAL" is "ZAVIEDGE"). It only removes words, so
it never adds or changes a figure.

Figures are written as words so that any text-to-speech voice reads them right, the way people
say them: "₹174.02 Cr" is "one hundred seventy-four point zero two crore rupees", "77.00%" is
"seventy-seven percent" (trailing zeros dropped: the same value), "16 d" is "sixteen days",
"Aug-26" is "August twenty twenty-six", "HC05" is "H C zero five". Abbreviations come from one
table, ABBREVIATIONS.

Then a second, separate reading checks the words. check_figures() reads every number back out
of the spoken words and requires each to be a number the source text states, at the same scale
(300.21 crore never passes for 30.02 crore). If it fails, or any digit, "₹", "%", a slash
between numbers or a sign nobody can place (UNREAD) survived, CANT_READ is said instead.
English only.

A voice turn may speak the summary the analysis model wrote with its answer instead. Every figure
in it must be one the answer writes: each becomes the answer's number slot
(app/ai/voice_slots.py) and is said from the answer's own figure text (say_slot), so the
summary's figures are the answer's. It goes through the same figure check, plus the checks in
app/ai/voice_summary.py, and any failure falls back to the code reading. In a live conversation
(app/ai/voice_live_speech.py) these readers also check every line Voice Live speaks:
source_numbers reads the figures of its transcript, and of the user's.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence, Union

from app.ai import hospitals

# How much of an answer the code reading says. A longer spoken reply is a lecture.
MAX_SENTENCES = 2
MAX_WORDS = 45
# A long answer (one the reading cannot say whole: needs_summary) said without its spoken
# summary, when there is none or it failed its checks: its first statement
# only. Its second would be the top of a list or a table read out (live run of 2026-11-28: "June
# twenty twenty-six: eighty-eight point seven lakh rupees, compliance: ..."), never a summary.
LONG_ANSWER_SENTENCES = 1
# ... unless the answer's second statement qualifies its first (_qualifies: "However, this figure
# is provisional."): then both are said when the reading holds them, else CANT_READ, never the
# first alone. A first statement past MAX_WORDS whose cut would drop a qualifying clause
# (", excluding returns ...") is said whole up to MAX_UNCUT_WORDS words (about 30 s); past that,
# CANT_READ. Its own limit: the spoken summary's ceiling (voice_summary.MAX_SUMMARY_SPOKEN_WORDS)
# is lower, and a first statement cut shorter would drop the clause that qualifies it.
MAX_UNCUT_WORDS = 70
MAX_OPTIONS = 3

# The fixed sentences. None speaks of the screen: what is said stands on its own. CANT_READ and
# CLARIFY_FALLBACK, said in place of a turn's own words, hold no number words, so they never trip
# the figure check; ERROR's "one" is a plain word, and ERROR is never checked against an answer.
ERROR = "Sorry, I couldn't answer that one. Could you try asking again?"
# The last resort for an answer: nothing in it can be read aloud (no statement, or figures
# speak() cannot read). A summary or the code reading always comes first.
CANT_READ = "Sorry, I can't read that answer out loud."
CLARIFY_FALLBACK = "I need a little more detail to answer that. Could you say a bit more?"

# Words that qualify a statement: they leave something out of it, set a condition on it, turn
# it ("but", "however") or call its figure not final. A sentence that opens with one, or says one
# before its first amount, may change what the sentence before it means; one said after an
# amount of the sentence before qualifies that amount ("This 96.84% is provisional."). Regex
# sources, each read as a whole word start and in any case. Beyond the words the voice design
# names (except ... adjusted): the other ways the
# answers say the same ("excl.", "leaves out", "does not include", "alone", "solely"), and words
# that call a figure not final ("provisional", "partial", "estimated", "preliminary").
QUALIFYING_TERMS: tuple[str, ...] = (
    r"except", r"exclud", r"excl\b", r"exclusive\s+of\b", r"apart\s+from\b", r"other\s+than\b",
    r"(?:leave|leaves|leaving|left)\s+out\b", r"(?:not|[a-z]+n['’]t)\s+includ", r"but\b", r"however\b",
    r"(?:al)?though\b", r"unless\b", r"only\b", r"alone\b", r"solely\b", r"note[ds]?\b", r"net\s+of\b",
    r"after\b", r"before\b", r"adjust", r"provisional", r"partial", r"estimat", r"preliminary")
_QUALIFYING = tuple(re.compile(r"(?<![A-Za-z])" + term, re.I) for term in QUALIFYING_TERMS)

# One table for every abbreviation the answers use, read as the words a listener expects.
# Taken from the app's own texts (kpi_registry, hcg_reports, routing, semantics, the dashboard
# labels). Matched as whole words and case-sensitively, so "IP" is in-patient but "ip" is not.
# Short capital words that are not here (HCG, TPA, SKU, KR) are read letter by letter, which
# is how people say them; longer capital words (ZAVIEDGE) are read as words.
ABBREVIATIONS: dict[str, str] = {
    "OOF": "out of formulary",
    "MNC": "multinational company",
    "MNCs": "multinational companies",
    "GOV": "government",
    "IP": "in-patient",
    "OP": "out-patient",
    "IPD": "in-patient department",
    "OPD": "out-patient department",
    "FY": "financial year",
    "YTD": "year to date",
    "MTD": "month to date",
    "YoY": "year on year",
    "MoM": "month on month",
    "QoQ": "quarter on quarter",
    "DOH": "days on hand",
    "ITR": "inventory turnover ratio",
    "UOM": "unit of measure",
    "AMC": "annual maintenance contract",
    "CMC": "comprehensive maintenance contract",
    "COGS": "cost of goods sold",
    "INJ": "injection",
    "TAB": "tablet",
    "CAP": "capsule",
    "SYP": "syrup",
    "N/A": "not available",
    "pp": "percentage points",
    "bps": "basis points",
    "vs": "versus",
    "vs.": "versus",
    "e.g.": "for example",
    "i.e.": "that is",
    "approx.": "about",
    "Approx.": "About",
    "approx": "about",
    "etc.": "and so on",
    "avg": "average",
    "Avg": "average",
    "qty": "quantity",
    "Qty": "quantity",
    "Rs": "rupees",
    "Rs.": "rupees",
    "INR": "rupees",
}

# The units a number can carry, as (one, many). Case is as the answers write them; drug
# strengths come in either case (100ML, 5 mg).
UNITS: dict[str, tuple[str, str]] = {
    "%": ("percent", "percent"),
    "pp": ("percentage point", "percentage points"),
    "bps": ("basis point", "basis points"),
    "d": ("day", "days"),
    "x": ("times", "times"),
    "×": ("times", "times"),
    "mcg": ("microgram", "micrograms"),
    "mg": ("milligram", "milligrams"),
    "gm": ("gram", "grams"),
    "g": ("gram", "grams"),
    "kg": ("kilogram", "kilograms"),
    "ml": ("millilitre", "millilitres"),
    "iu": ("international unit", "international units"),
}

# Rupee scales as _fmt writes them (Cr, L, K) and as prose spells them. L, K and M mean lakh,
# thousand and million only beside a rupee sign: "5 L" alone is not money.
_SCALE_WORDS: dict[str, str] = {
    "cr": "crore", "crore": "crore", "crores": "crore",
    "lakh": "lakh", "lakhs": "lakh", "lac": "lakh", "lacs": "lakh",
    "thousand": "thousand", "million": "million", "mn": "million",
    "billion": "billion", "bn": "billion",
}
_MONEY_ONLY_SCALES: dict[str, str] = {"L": "lakh", "K": "thousand", "k": "thousand", "M": "million"}
_SCALE_VALUE: dict[str, Decimal] = {
    "thousand": Decimal(10) ** 3, "lakh": Decimal(10) ** 5, "million": Decimal(10) ** 6,
    "crore": Decimal(10) ** 7, "billion": Decimal(10) ** 9,
}

MONTHS: dict[str, str] = {
    "jan": "January", "feb": "February", "mar": "March", "apr": "April", "may": "May",
    "jun": "June", "jul": "July", "aug": "August", "sep": "September", "oct": "October",
    "nov": "November", "dec": "December",
}
_MONTH_NAMES = tuple(MONTHS.values())

# ---------------------------------------------------------------------------------------------
# Numbers as words
# ---------------------------------------------------------------------------------------------

_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen")
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_ORDINAL_ENDS = {"one": "first", "two": "second", "three": "third", "five": "fifth",
                 "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def _under_hundred(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")


def _under_thousand(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    if not hundreds:
        return _under_hundred(rest)
    return f"{_ONES[hundreds]} hundred" + (f" {_under_hundred(rest)}" if rest else "")


def _whole_words(n: int, indian: bool = True) -> str:
    """A whole number >= 0 in words, in lakh and crore (Indian) or million and billion."""
    if n < 1000:
        return _under_thousand(n)
    steps = ((10 ** 7, "crore"), (10 ** 5, "lakh"), (10 ** 3, "thousand")) if indian else \
            ((10 ** 9, "billion"), (10 ** 6, "million"), (10 ** 3, "thousand"))
    parts = []
    for size, name in steps:
        count, n = divmod(n, size)
        if count:
            # past the largest step the count itself is a number in words: "two thousand crore"
            parts.append(f"{_whole_words(count, indian) if count >= 1000 else _under_thousand(count)} {name}")
    if n:
        parts.append(_under_thousand(n))
    return " ".join(parts)


def _digit_words(digits: str) -> str:
    return " ".join(_ONES[int(d)] for d in digits)


def _year_words(year: int) -> str:
    """2026 -> twenty twenty-six, 2005 -> two thousand five, 1905 -> nineteen oh five."""
    if 2000 <= year <= 2009:
        return "two thousand" + (f" {_ONES[year % 10]}" if year % 10 else "")
    high, low = divmod(year, 100)
    if not low:
        return f"{_under_hundred(high)} hundred"
    return f"{_under_hundred(high)} " + (f"oh {_ONES[low]}" if low < 10 else _under_hundred(low))


def _ordinal_words(n: int) -> str:
    words = _whole_words(n)
    head, _, last = words.rpartition(" ")
    stem_head, dash, stem = last.rpartition("-")
    if stem in _ORDINAL_ENDS:
        stem = _ORDINAL_ENDS[stem]
    elif stem.endswith("y"):
        stem = stem[:-1] + "ieth"
    else:
        stem += "th"
    last = f"{stem_head}{dash}{stem}"
    return f"{head} {last}" if head else last


# The two digit groupings an answer can use: Western 1,234,567 and Indian 12,34,567. A grouped
# number that is not Western is read in lakh and crore (_number_words).
_WESTERN_GROUPS = re.compile(r"\d{1,3}(?:,\d{3})+")
# ".5" is a number too: left out, the digit after the point was read on its own, and ".5%" was
# spoken as "five percent" (and passed the figure check, which read the same "5").
NUMBER = (r"(?:(?:\d{1,3}(?:,\d{3})+(?!,?\d)|\d{1,2}(?:,\d{2})+,\d{3}(?!,?\d)|\d+)(?:\.\d+)?"
          r"|\.\d+)")


def _number_words(text: str, *, as_year: bool = False, as_code: bool = False) -> str:
    """One written number ("1,234.5", "12,34,567", "05", ".5") in words.

    Digits after the point are read one by one ("point four two"), and trailing zeros are
    dropped: the same value, said the way people say it ("77.00" is "seventy-seven", "98.40" is
    "ninety-eight point four"; "174.02" keeps its "point zero two"). A number grouped the
    Western way is read in thousands and millions, any other in thousands, lakhs and crores.
    `as_year` reads a bare four-digit 1900-2099 as a year; `as_code` reads a bare number of five
    or more digits digit by digit (a material or plant code, never a count: _fmt groups counts).
    Both are decided on the number as written, so "2026.00" is never read as a year."""
    whole, _, decimals = text.partition(".")
    grouped = "," in whole
    whole = whole.replace(",", "") or "0"             # ".5" is "zero point five"
    n = int(whole)
    if not decimals and not grouped:
        if as_year and len(whole) == 4 and 1900 <= n <= 2099:
            return _year_words(n)
        if as_code and len(whole) >= 5:
            return _digit_words(whole)
    decimals = decimals.rstrip("0")
    words = _whole_words(n, indian=not (grouped and _WESTERN_GROUPS.fullmatch(text.partition(".")[0])))
    return words + (f" point {_digit_words(decimals)}" if decimals else "")


def _signed(sign: Optional[str], words: str) -> str:
    if sign and sign.strip() in ("-", "−"):
        return f"minus {words}"
    if sign and sign.strip() == "+":
        return f"plus {words}"
    return words


def _is_one(number: str) -> bool:
    """True for a written one in any form ("1", "1.00"): with its trailing zeros left unsaid,
    "₹1.00" is "one rupee" and "1.0 d" "one day", never "one rupees"."""
    return Decimal(number.replace(",", "")) == 1


# ---------------------------------------------------------------------------------------------
# Figures in the text, read as words
# ---------------------------------------------------------------------------------------------

_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
          r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?(?![A-Za-z])")
_CURRENCY = r"(?:₹|Rs\.?|INR)"
_SIGN = r"[-−+]"

# A sign written apart from its figure. Before a figure, a spaced "-" or "−" is read by what
# stands before it (place_signs), the same way for the words and for source_numbers():
#   - "(", "[", ":", "=", "|" or a word that leads into an amount (_INTO_FIGURE): "was - ₹1.20 L",
#     "a change of - 2.30 pp". It is the figure's sign, joined to it: "minus".
#   - a figure ("92% - 3%", "Aug-26 - ₹51.2 K") or nothing (a bullet): left to the rules.
#   - a short name (_LIST_NAME_WORDS words at most) since the line or a ":", "," or "(": a list's
#     pause between a name and its figure, "KR - ₹3.12 Cr", "Top brands: ZAVIEDGE - ₹5.39 L".
#   - anything else ("Variance - 5%", "the spend for the month - ₹3 Cr"): nobody can tell which
#     it is. UNREAD is written in its place, and the turn is not spoken (_UNSPEAKABLE).
_SPACED_SIGN = re.compile(r"[-−][^\S\n]+(?=(?:" + _CURRENCY + r")?[^\S\n]?\d)")
_SIGN_AFTER = "([:=|"
_INTO_FIGURE = frozenset({"was", "were", "is", "are", "be", "been", "of", "at", "by", "to", "from", "than",
                          "with", "as", "and", "or", "a", "an", "minus", "plus", "equals"})
# Words no list item's name holds: with one, the words before the dash are a phrase.
_NOT_A_NAME = _INTO_FIGURE | {"the", "for", "in", "on", "per", "this", "that", "its", "their"}
# A name that labels a change, after which "- 5%" may as well be "minus five percent".
_CHANGE_LABELS = frozenset({"change", "variance", "difference", "delta", "growth", "gap", "movement", "shift"})
_LIST_NAME_WORDS = 4
_NAME_START = re.compile(r"[:;,(\[|]")
_LIST_MARK = re.compile(r"^\s*(?:[-*+•▪◦]|\d{1,2}[.)])\s+")
# What stands for a sign no rule can place. No voice says it.
UNREAD = "\ufffd"
_DASH = r"\s*(?:–|—|-|to)\s*"
_START = r"(?<![\w.])"
_MONEY_SCALE = r"(?:(?i:crores?|cr|lakhs?|lacs?|thousand|million|mn|billion|bn)|L|K|k|M)(?![A-Za-z])"
_BARE_SCALE = r"(?i:crores?|cr|lakhs?|lacs?)(?![A-Za-z])"
_UNIT = r"(?:%|pp(?![A-Za-z])|bps(?![A-Za-z])|d(?![\w])|x(?![\w])|×|(?i:mcg|mg|gm|kg|ml|iu|g)(?![A-Za-z]))"


def _month(word: str) -> str:
    return MONTHS[word.rstrip(".").lower()[:3]]


def _scale(word: Optional[str], money: bool) -> Optional[str]:
    if not word:
        return None
    if money and word in _MONEY_ONLY_SCALES:
        return _MONEY_ONLY_SCALES[word]
    return _SCALE_WORDS.get(word.lower())


def _unit(word: str, plural: bool) -> str:
    one, many = UNITS.get(word, UNITS.get(word.lower(), (word, word)))
    return many if plural else one


def _say_iso_date(m: re.Match) -> Optional[str]:
    year, month, day = int(m["y"]), int(m["m"]), int(m["d"])
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return f"{_ordinal_words(day)} {_MONTH_NAMES[month - 1]} {_year_words(year)}"


def _say_year_month(m: re.Match) -> Optional[str]:
    month = int(m["m"])
    if not 1 <= month <= 12:
        return None
    return f"{_MONTH_NAMES[month - 1]} {_year_words(int(m['y']))}"


def _two_digit_year(text: str, after: Optional[int] = None) -> int:
    """'26' -> 2026; in a pair ('2026-27') the century of the first year."""
    if len(text) == 4:
        return int(text)
    return (after // 100 * 100 if after else 2000) + int(text)


def _say_fy(m: re.Match) -> str:
    first = _two_digit_year(m["a"])
    words = f"financial year {_year_words(first)}"
    if m["b"]:
        words += f" to {_year_words(_two_digit_year(m['b'], first))}"
    return words


def _say_year_pair(m: re.Match) -> Optional[str]:
    first, second = int(m["a"]), int(m["b"])
    if second != (first + 1) % 100:
        return None   # not a financial year: "2026-08" is August, read by the next rule
    return f"{_year_words(first)} to {_year_words(_two_digit_year(m['b'], first))}"


def _say_year_suffix(m: re.Match) -> str:
    if m["y4"]:
        return f" {_year_words(int(m['y4']))}"
    if m["y2"]:
        return f" {_year_words(_two_digit_year(m['y2']))}"
    return ""


def _say_day_month(m: re.Match) -> Optional[str]:
    day = int(m["d"])
    if not 1 <= day <= 31:
        return None
    return f"{_ordinal_words(day)} {_month(m['mon'])}" + _say_year_suffix(m)


def _say_numeric_date(m: re.Match) -> Optional[str]:
    # day first, the Indian way: 31-08-2026
    day, month = int(m["d"]), int(m["m"])
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return f"{_ordinal_words(day)} {_MONTH_NAMES[month - 1]} {_year_words(int(m['y']))}"


def _say_month_day_year(m: re.Match) -> Optional[str]:
    day = int(m["d"])
    if not 1 <= day <= 31:
        return None
    return f"{_month(m['mon'])} {_ordinal_words(day)}, {_year_words(int(m['y']))}"


def _say_month_range(m: re.Match) -> str:
    return f"{_month(m['a'])} to {_month(m['b'])}" + _say_year_suffix(m)


def _say_month_year(m: re.Match) -> str:
    return _month(m["mon"]) + _say_year_suffix(m)


def _say_money_range(m: re.Match) -> Optional[str]:
    scale = _scale(m["scale"], money=bool(m["cur"]))
    if not scale:
        return None
    a = _signed(m["sa"], f"{_number_words(m['a'])} {scale}")
    b = _signed(m["sb"], f"{_number_words(m['b'])} {scale}")
    return f"{a} to {b}" + (" rupees" if m["cur"] else "")


def _say_money(m: re.Match) -> str:
    scale = _scale(m["scale"], money=True)
    words = _number_words(m["a"]) + (f" {scale}" if scale else "")
    rupees = "rupee" if not scale and _is_one(m["a"]) else "rupees"
    return _signed(m["pre"] or m["sign"], f"{words} {rupees}")


def _say_bare_scaled(m: re.Match) -> str:
    return _signed(m["sign"], f"{_number_words(m['a'])} {_scale(m['scale'], money=False)}")


def _say_quantity_range(m: re.Match) -> str:
    unit = m["ub"]
    a = _signed(m["sa"], _number_words(m["a"]))
    if m["ua"]:
        a += f" {_unit(m['ua'], not _is_one(m['a']))}"
    b = _signed(m["sb"], _number_words(m["b"]))
    return f"{a} to {b} {_unit(unit, not _is_one(m['b']))}"


def _say_quantity(m: re.Match) -> str:
    return _signed(m["sign"], f"{_number_words(m['a'])} {_unit(m['u'], not _is_one(m['a']))}")


def _say_quarter(m: re.Match) -> str:
    return f"quarter {_ONES[int(m['a'])]}"


def _say_ordinal(m: re.Match) -> str:
    return _ordinal_words(int(m["a"]))


def _letters(word: str) -> str:
    """A short capital code (HC, KR) letter by letter; anything else as it is."""
    return " ".join(word) if word.isupper() and len(word) <= 4 else word


def _say_code(m: re.Match) -> str:
    # HC05 -> "H C zero five": a code is read character by character, never as a quantity
    parts = re.findall(r"[A-Za-z]+|\d+", m.group(0))
    return " ".join(_digit_words(p) if p.isdigit() else _letters(p) for p in parts)


def _say_fraction(m: re.Match) -> Optional[str]:
    """3/4, 4.5/5: a share or a score, "three out of four". Not 24/7 or a day and month (26/08,
    05/08): those are left to speak(), which does not guess what the slash means."""
    a, b = m["a"], m["b"]
    if any(x.startswith("0") and len(x.partition(".")[0]) > 1 for x in (a, b)) or Decimal(a) > Decimal(b):
        return None
    return f"{_number_words(a)} out of {_number_words(b)}"


def _say_number_range(m: re.Match) -> str:
    a = _signed(m["sa"], _number_words(m["a"], as_year=True))
    b = _signed(m["sb"], _number_words(m["b"], as_year=True))
    return f"{a} to {b}"


def _say_number(m: re.Match) -> str:
    return _signed(m["sign"], _number_words(m["a"], as_year=not m["sign"], as_code=not m["sign"]))


@dataclass(frozen=True)
class _Rule:
    pattern: re.Pattern
    say: Callable[[re.Match], Optional[str]]


def _rule(pattern: str, say: Callable[[re.Match], Optional[str]]) -> _Rule:
    return _Rule(re.compile(pattern), say)


# A year after a month: "Aug 2026", "Aug-2026", or two digits glued on ("Aug-26", "Aug'26").
_YEAR_AFTER = r"(?:[\s,-]*(?P<y4>\d{4})|[-'’](?P<y2>\d{2}))(?!\d|\.\d)"
# The same, optional, after a day or a month range ("31 Aug", "Jun–Aug 2026").
_YEAR_SUFFIX = r"(?:(?:[\s,-]+(?P<y4>\d{4})|[-'’](?P<y2>\d{2}))(?!\d|\.\d))?"
_N = NUMBER

# Tried in this order at every position; the first that matches (and accepts) wins, so the
# specific forms (dates, financial years, money ranges) come before the general ones.
_RULES: tuple[_Rule, ...] = (
    _rule(_START + r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})(?![\w])", _say_iso_date),
    _rule(_START + r"(?P<d>\d{1,2})[-/.](?P<m>\d{1,2})[-/.](?P<y>\d{4})(?!\d)", _say_numeric_date),
    _rule(_START + r"(?P<d>\d{1,2})(?:st|nd|rd|th)?[\s-](?P<mon>(?i:" + _MONTH + r"))" + _YEAR_SUFFIX,
          _say_day_month),
    _rule(_START + r"(?P<mon>(?i:" + _MONTH + r"))\s(?P<d>\d{1,2})(?:st|nd|rd|th)?,\s?(?P<y>\d{4})(?!\d)",
          _say_month_day_year),
    _rule(_START + r"(?P<a>(?i:" + _MONTH + r"))\s*[–—-]\s*(?P<b>(?i:" + _MONTH + r"))" + _YEAR_SUFFIX,
          _say_month_range),
    _rule(_START + r"(?P<mon>(?i:" + _MONTH + r"))" + _YEAR_AFTER,
          _say_month_year),
    _rule(r"(?<![\w])FY\s?'?(?P<a>\d{4}|\d{2})(?:\s?[-–/]\s?'?(?P<b>\d{4}|\d{2}))?(?!\d|[.,]\d)", _say_fy),
    _rule(_START + r"(?P<a>\d{4})\s?[-–/]\s?(?P<b>\d{2})(?!\d|[.,]\d)", _say_year_pair),
    _rule(_START + r"(?P<y>\d{4})-(?P<m>\d{2})(?![\d-]|[.,]\d)", _say_year_month),
    _rule(r"(?<![\w])Q(?P<a>[1-4])(?![\w])", _say_quarter),
    _rule(_START + r"(?P<a>\d+(?:\.\d+)?)/(?P<b>\d+(?:\.\d+)?)(?![\w/%]|[.,]\d|\s?" + _UNIT + r")",
          _say_fraction),
    # A range shares its scale: "₹1–2 Cr", "1.2–1.5 Cr". Only when the ends are written alike, so
    # a "₹" before the second end needs one before the first: in "HC05: 4 – ₹1.2 Cr" and "from
    # rank 3 to ₹3.4 Cr" the first number is a count, and was read as crores.
    _rule(_START + r"(?:(?P<cur>" + _CURRENCY + r")\s?)?(?:(?P<sa>" + _SIGN + r")\s?)?(?P<a>" + _N + r")" + _DASH
          + r"(?(cur)(?:" + _CURRENCY + r")?)\s?(?P<sb>" + _SIGN + r")?\s?(?P<b>" + _N + r")\s?(?P<scale>"
          + _MONEY_SCALE + r")", _say_money_range),
    # A sign before the rupee sign touches it ("-₹1.2 Cr"), or place_signs joined it ("was -
    # ₹1.20 L"): "KR - ₹3.12 Cr" is a name, a list's dash and an amount, read with a pause.
    _rule(r"(?:(?<![\w.)])(?P<pre>[-−]))?" + _CURRENCY + r"\s?(?P<sign>" + _SIGN + r")?\s?(?P<a>" + _N
          + r")(?:\s?(?P<scale>" + _MONEY_SCALE + r"))?", _say_money),
    _rule(r"(?:(?<![\w.)])(?P<sign>" + _SIGN + r"))?" + _START + r"(?P<a>" + _N + r")\s?(?P<scale>"
          + _BARE_SCALE + r")", _say_bare_scaled),
    _rule(r"(?:(?<![\w.)])(?P<sa>" + _SIGN + r"))?" + _START + r"(?P<a>" + _N + r")\s?(?P<ua>" + _UNIT
          + r")?" + _DASH + r"(?P<sb>" + _SIGN + r")?(?P<b>" + _N + r")\s?(?P<ub>" + _UNIT + r")",
          _say_quantity_range),
    _rule(r"(?:(?<![\w.)])(?P<sign>" + _SIGN + r"))?" + _START + r"(?P<a>" + _N + r")\s?(?P<u>" + _UNIT + r")",
          _say_quantity),
    _rule(_START + r"(?P<a>\d+)(?:st|nd|rd|th)(?![\w])", _say_ordinal),
    _rule(r"(?<![\w])[A-Za-z]+\d[A-Za-z\d]*(?![\w])", _say_code),
    _rule(r"(?:(?<![\w.)])(?P<sa>" + _SIGN + r"))?" + _START + r"(?P<a>" + _N + r")\s*[–—]\s*(?P<sb>"
          + _SIGN + r")?(?P<b>" + _N + r")", _say_number_range),
    _rule(r"(?:(?<![\w.)])(?P<sign>[-−]))?" + _START + r"(?P<a>" + _N + r")", _say_number),
)

_ABBREVIATION = re.compile(
    r"(?<![\w.])(?:" + "|".join(re.escape(k) for k in sorted(ABBREVIATIONS, key=len, reverse=True))
    + r")(?![\w])")
_PLAIN_MONTH = re.compile(r"(?<![\w])(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.?(?![\w])")
_SHORT_CAPS = re.compile(r"(?<![\w-])([A-Z]{2,3})(s?)(?![\w-])")
_LONG_CAPS = re.compile(r"(?<![\w])[A-Z]{5,}(?![\w])")
_DASH_ONLY = re.compile(r"^\s*(?:[-–—…]|\.\.\.)\s*$")
_SYMBOLS = (
    ("&", " and "), ("→", " to "), ("->", " to "), ("≈", " about "), ("~", " about "),
    ("×", " times "), ("=", " equals "), ("+", " plus "), ("−", " minus "), ("@", " at "), ("#", " number "),
    ("₹", " rupees "), ("%", " percent "), ("—", ", "), ("–", ", "), ("…", ", "),
    ("(", ", "), (")", ", "), ("[", ", "), ("]", ", "), ("_", " "), ("*", ""), ("`", ""),
    ('"', ""), ("“", ""), ("”", ""), ("|", ", "),
)


def place_signs(text: str) -> str:
    """`text` with each spaced sign before a figure joined to it, or UNREAD in its place, as
    _SPACED_SIGN's comment says; a list's dash and a dash after a figure are left as written."""
    out, at = [], 0
    for m in _SPACED_SIGN.finditer(text):
        before = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
        if before[-1:] not in ("", " ", "\t") and before[-1:] not in _SIGN_AFTER:
            continue                                   # "out- 5": a dash glued to a word
        stripped = before.rstrip()
        last = stripped.split()[-1] if stripped else ""
        if not stripped or any(ch.isdigit() for ch in last) or last.endswith("%"):
            continue                                   # a bullet, or a dash after a figure
        if stripped[-1] in _SIGN_AFTER or last.lower() in _INTO_FIGURE:
            said = m.group(0)[0]
        else:
            name = _LIST_MARK.sub("", _NAME_START.split(stripped)[-1]).split()
            if (0 < len(name) <= _LIST_NAME_WORDS and not any(w.lower() in _NOT_A_NAME for w in name)
                    and name[-1].lower() not in _CHANGE_LABELS):
                continue                               # "KR - ₹3.12 Cr": a list's pause
            said = UNREAD + " "
        out.append(text[at:m.start()] + said)
        at = m.end()
    return "".join(out) + text[at:]


def _speak_plain(text: str) -> str:
    """Words between figures: abbreviations, months and symbols in words."""
    text = _ABBREVIATION.sub(lambda m: ABBREVIATIONS[m.group(0)], text)
    text = _PLAIN_MONTH.sub(lambda m: _month(m.group(1)), text)
    text = _SHORT_CAPS.sub(lambda m: " ".join(m.group(1)) + m.group(2), text)
    text = _LONG_CAPS.sub(lambda m: m.group(0).capitalize(), text)
    text = re.sub(r"(?<=\w)/(?=\w)", " or ", text)
    text = text.replace("/", " ")
    text = re.sub(r"(?<!\w)-+|-+(?!\w)", ", ", text)    # a dash that joins no words is a pause
    for symbol, words in _SYMBOLS:
        text = text.replace(symbol, words)
    return text


def _figure_kind(rule: _Rule, m: re.Match) -> str:
    """"rupees" for an amount of money, "unit" for a figure written with its unit ("2GM",
    "0.5 MG", "98%"), else ""."""
    if rule.say is _say_money or (rule.say is _say_money_range and m["cur"]):
        return "rupees"
    return "unit" if m.groupdict().get("u") or m.groupdict().get("ub") else ""


def _pieces(text: str) -> list[tuple[bool, str, str]]:
    """The text cut into (is_figure, spoken words, kind) pieces, figures already in words.
    `kind` is _figure_kind's, "" for the words between figures."""
    pieces: list[tuple[bool, str, str]] = []
    plain: list[str] = []
    i = 0
    while i < len(text):
        for rule in _RULES:
            m = rule.pattern.match(text, i)
            said = rule.say(m) if m and m.end() > i else None
            if said is not None:
                if plain:
                    pieces.append((False, "".join(plain), ""))
                    plain = []
                pieces.append((True, said, _figure_kind(rule, m)))
                i = m.end()
                break
        else:
            plain.append(text[i])
            i += 1
    if plain:
        pieces.append((False, "".join(plain), ""))
    return pieces


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r",(?=[A-Za-z])", ", ", text)
    text = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", text)
    text = re.sub(r"[,;:]\s*([.!?])", r"\1", text)
    return text.strip(" ,;")


def speak(text: str) -> str:
    """Plain text (no markdown) as words a voice reads right: every figure and abbreviation
    spelt out, no digit, "₹" or "%" left. A slash between two figures that are neither a
    fraction nor a strength (24/7, 26/08) is left as "/": no reading of it is safe, so the
    turn is not spoken (see _UNSPEAKABLE)."""
    out: list[str] = []
    pieces = _pieces(place_signs(text))
    for k, (is_figure, said, _kind) in enumerate(pieces):
        before = k > 0 and pieces[k - 1][0]
        after = k + 1 < len(pieces) and pieces[k + 1][0]
        if is_figure:
            # two figures side by side get a pause, or "Q3 1,234" would be heard as one number
            out.append(f", {said} " if before else f" {said} ")
            continue
        if before and after and not said.strip():
            out.append(", ")
            continue
        if before and after and _DASH_ONLY.match(said):
            # Dec 2025–May 2026 is a range. "HC05: 4 – ₹1.2 Cr" is a count, then an amount:
            # a range never runs from a plain number to rupees, so that dash is a pause.
            alike = (pieces[k - 1][2] == "rupees") == (pieces[k + 1][2] == "rupees")
            out.append(" to " if alike else ", ")
            continue
        if before and after and said.strip() == "/":
            # 2GM/0.5MG is a strength: "and". Between bare numbers "and" changed the meaning
            # ("3/4 hospitals" was "three and four hospitals"); fractions are read by
            # _say_fraction, and what is left keeps its slash.
            out.append(" and " if pieces[k - 1][2] == pieces[k + 1][2] == "unit" else "/")
            continue
        if before and said.startswith("/"):
            said = " per " + said[1:]               # ₹2,269/unit
        out.append(_speak_plain(said))
    # nothing reaches the voice as a digit: anything no rule read is read digit by digit
    return _tidy(re.sub(r"\d", lambda m: f" {_ONES[int(m.group(0))]} ", "".join(out)))


class FigureMatch(NamedTuple):
    """A figure speak() reads: where it starts and ends, the reader of the rule that read it
    (_say_money, _say_quantity, _say_quarter ...: which kind of figure it is), and the rule's
    match, for its parts."""
    start: int
    end: int
    family_rule: Callable[[re.Match], Optional[str]]
    match: re.Match


def figure_matches(text: str) -> list[FigureMatch]:
    """Each figure speak() reads in plain `text`, found by the same rules in the same order. Read
    on the text as given: call place_signs first, as speak() does, for a spaced sign to be joined
    to its figure."""
    found: list[FigureMatch] = []
    i = 0
    while i < len(text):
        for rule in _RULES:
            m = rule.pattern.match(text, i)
            if m and m.end() > i and rule.say(m) is not None:
                found.append(FigureMatch(i, m.end(), rule.say, m))
                i = m.end()
                break
        else:
            i += 1
    return found


# The rules that read an amount (money, a percent, a quantity, a count), not a date, a period, a
# quarter, an ordinal or a code. A bare whole number from YEAR_FIRST to YEAR_LAST is a year.
_AMOUNT_SAYS = frozenset({_say_fraction, _say_money_range, _say_money, _say_bare_scaled, _say_quantity_range,
                          _say_quantity, _say_number_range, _say_number})
YEAR_FIRST, YEAR_LAST = 1900, 2099


def _amount_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each amount in plain `text` (_AMOUNT_SAYS), a bare year left out."""
    out = []
    for start, end, say, _m in figure_matches(text):
        written = text[start:end].strip()
        if say not in _AMOUNT_SAYS or (written.isdigit() and YEAR_FIRST <= int(written) <= YEAR_LAST):
            continue
        out.append((start, end))
    return out


def _amount_values(text: str) -> set[Decimal]:
    """The value, at its full scale, of each amount in plain `text` (_amount_spans)."""
    return {value for start, end in _amount_spans(text) for value in source_numbers(text[start:end])}


# ---------------------------------------------------------------------------------------------
# For the ear: what a listener does not need
# ---------------------------------------------------------------------------------------------

# a. A plant code said beside its own hospital's name. The words that may join them: "(hospital
# code HC05)", "(plant HC22)", ", code: HC05".
_CODE_LINK = r"(?:(?i:hospital|plant|unit|site|code)\s*:?\s*)"
# Each form an answer writes, as (what stands between the name and the code, what must follow
# the code): "Name (CODE)", "Name (hospital code CODE)", "Name, hospital code CODE" (a comma
# straight after the code goes too, so "Name, hospital code HC22, had" is "Name had"),
# "Name - CODE" and "Name – CODE". All of it, from the name's end, is left out.
_NAME_THEN_CODE: tuple[tuple[re.Pattern, re.Pattern], ...] = (
    (re.compile(r"\s*\(\s*" + _CODE_LINK + r"*"), re.compile(r"\s*\)")),
    (re.compile(r",\s*" + _CODE_LINK + r"+"), re.compile(r",?")),
    (re.compile(r"\s+[-–]\s+"), re.compile(r"")),
)
# "CODE (Name)" is said "Name".
_OPEN_PAREN = re.compile(r"\s*\(\s*")
_CLOSE_PAREN = re.compile(r"\s*\)")
# "HCG" written before a hospital's name is part of that name ("HCG KR, Bangalore").
_GROUP_BEFORE = re.compile(r"(?<![A-Za-z])HCG[\s,-]*\Z")


def _without_codes(text: str) -> str:
    """`text` without each plant code said right beside its own hospital's name, in the forms
    _NAME_THEN_CODE and "CODE (Name)" list. A code with no name beside it, beside another
    hospital, or beside a city of several hospitals (hospitals.named gives it more than one
    code) is kept: then it is what tells the hospitals apart."""
    known = hospitals.plant_codes()
    mentions = []                              # (start, end, codes, is a code)
    for start, end, codes in hospitals.named(text):
        is_code = text[start:end] in known
        group = None if is_code else _GROUP_BEFORE.search(text, 0, start)
        mentions.append((group.start() if group else start, end, codes, is_code))
    cuts: list[tuple[int, int, str]] = []      # (start, end, said instead)
    for k, (start, end, codes, is_code) in enumerate(mentions):
        if not is_code:
            continue
        before = mentions[k - 1] if k else None
        if before and not before[3] and before[2] == codes:
            close = None
            for link, tail in _NAME_THEN_CODE:
                close = tail.match(text, end) if link.fullmatch(text, before[1], start) else None
                if close:
                    cuts.append((before[1], close.end(), ""))
                    break
            if close:
                continue
        after = mentions[k + 1] if k + 1 < len(mentions) else None
        if after and not after[3] and after[2] == codes and _OPEN_PAREN.fullmatch(text, end, after[0]):
            close = _CLOSE_PAREN.match(text, after[1])
            if close:
                cuts.append((start, close.end(), text[after[0]:after[1]]))
    out, at = [], 0
    for start, end, said in sorted(cuts):
        if start >= at:
            out.append(text[at:start] + said)
            at = end
    return "".join(out) + text[at:]


# b. A product said as its brand word. A drug strength glued to its number, as product names
# write it ("2GM", "0.5MG", "100ML"); "%" is no strength, so "KR 98.42%" is never a product.
_STRENGTH = r"\d+(?:\.\d+)?(?i:mcg|mg|gm|g|ml|iu)(?![A-Za-z])"
# The words of a pack after its strength.
_FORM_WORDS = (r"(?i:inj|injection|tabs?|tablets?|caps?|capsules?|syp|syrup|vials?|amp|ampoule|pfs|susp|inf"
               r"|infusion|bag|kit|sol|soln|solution|cream|gel|pen|cartridge|sachet)\.?(?![A-Za-z])")
# A strength with any "/strength" parts ("2GM/0.5MG", "/10ML"). One followed by another "/"
# ("50MG/ML") is not read as part of a pack.
_STRENGTHS = _STRENGTH + r"(?:/" + _STRENGTH + r")*(?![/\w])"
# A pack: its strengths, one or more written apart ("ALBUMIN 20G 100ML INJ" is 20 grams in
# 100 millilitres), then its form words.
_PACK = re.compile(r"(?<![\w./])" + _STRENGTHS + r"(?:[^\S\n]+" + _STRENGTHS + r")*(?:[^\S\n]+" + _FORM_WORDS + r")*")
# A brand word just before a pack or another brand word: all capitals, three letters or more,
# whole (a word with a hyphen or a digit ends the brand name, so nothing is shortened for it).
_BRAND_WORD_BEFORE = re.compile(r"(?<![A-Za-z0-9'’-])([A-Z]{3,})[^\S\n]+\Z")
# For number slots only (product_names(for_slots=True)): a strength written apart from its unit
# ("100 MG") or as a percent ("20%"), then a glued strength or a form word: "KEYTRUDA 100 MG INJ",
# "ALBUMIN 20% 100ML INJ". Without what follows it, "HCG 98.42%" would be a product.
_LOOSE_STRENGTH = r"\d+(?:\.\d+)?(?:[^\S\n](?i:mcg|mg|gm|g|ml|iu)|%)(?![A-Za-z])"
_LOOSE_PACK = re.compile(r"(?<![\w./])(?:" + _LOOSE_STRENGTH + r"[^\S\n]+)+(?:" + _STRENGTHS + r"(?:[^\S\n]+"
                         + _STRENGTHS + r")*(?:[^\S\n]+" + _FORM_WORDS + r")*|" + _FORM_WORDS + r"(?:[^\S\n]+"
                         + _FORM_WORDS + r")*)")
# The most words a brand name is read back over from its pack.
_BRAND_WORDS = 3
# Words that are never part of a brand name: a month in any form.
_MONTH_WORDS = frozenset(MONTHS) | {m.lower() for m in _MONTH_NAMES} | {"sept"}


class _Product(NamedTuple):
    """A product name in a text: where it starts, where its brand words end, where its pack
    starts and ends, its brand words (as written) and its pack (_pack_key)."""
    start: int
    stem_end: int
    pack_start: int
    pack_end: int
    stem: str
    pack: str


def _pack_key(pack: str) -> str:
    """A pack as compared: upper case, no spaces, no full stop after a form word."""
    return re.sub(r"(?<=[A-Za-z])\.", "", re.sub(r"\s+", "", pack)).upper()


def product_names(text: str, for_slots: bool = False) -> list[_Product]:
    """Every product name in `text`, in order: a pack, and the brand words right before it (up to
    _BRAND_WORDS of them; never an ABBREVIATIONS word, a month or a word of a hospital name).
    With `for_slots`, a pack may also open with strengths written apart or as a percent
    (_LOOSE_PACK): the digits of a name never become number slots."""
    taken = [(s, e) for s, e, _codes in hospitals.named(text)]
    packs = [(m.start(), m.end(), m.group(0)) for m in _PACK.finditer(text)]
    if for_slots:
        loose = [(m.start(), m.end(), m.group(0)) for m in _LOOSE_PACK.finditer(text)]
        packs = sorted(loose + [p for p in packs if not any(s <= p[0] < e for s, e, _g in loose)])
    out = []
    for pack_start, pack_end, pack in packs:
        words: list[str] = []
        at = stem_end = pack_start
        while len(words) < _BRAND_WORDS:
            w = _BRAND_WORD_BEFORE.search(text, 0, at)
            if (not w or w.group(1) in ABBREVIATIONS or w.group(1).lower() in _MONTH_WORDS
                    or any(s < w.end(1) and w.start(1) < e for s, e in taken)):
                break
            if not words:
                stem_end = w.end(1)
            words.insert(0, w.group(1))
            at = w.start(1)
        if words:
            out.append(_Product(at, stem_end, pack_start, pack_end, " ".join(words), _pack_key(pack)))
    return out


@lru_cache(maxsize=64)
def _brands(source: str) -> tuple[dict[str, frozenset[str]], frozenset[str]]:
    """(products, ambiguous stems) of `source`: see products(); a stem is ambiguous when it does not
    name one product in `source` on its own: written with more than one pack, or with its first
    word written anywhere (in any case) that does not start that same product name ("KEYTRUDA
    100MG INJ ... KEYTRUDA (PEMBROLIZUMAB) INJ"). Such a name is always said in full."""
    found = product_names(source)
    packs: dict[str, set[str]] = {}
    for p in found:
        packs.setdefault(p.stem.upper(), set()).add(p.pack)
    starts = {(p.stem.upper(), p.start) for p in found}
    ambiguous = set()
    for stem, its_packs in packs.items():
        first = stem.split()[0]
        if len(its_packs) > 1 or any(
                (stem, m.start()) not in starts
                for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(first) + r"(?![A-Za-z0-9])", source, re.I)):
            ambiguous.add(stem)
    return {stem: frozenset(p) for stem, p in packs.items()}, frozenset(ambiguous)


def products(source: str) -> dict[str, frozenset[str]]:
    """Each product name's brand words in `source` (upper case) and the distinct packs written
    after them (upper case, spaces removed): "ZAVIEDGE 2GM/0.5MG INJ VIAL" is
    {"ZAVIEDGE": {"2GM/0.5MGINJVIAL"}}."""
    return dict(_brands(source or "")[0])


def _short_brands(text: str, source: str) -> str:
    """`text` with each product name said as its brand words, its pack left out, when those
    words name that one product in `source` (written there with this pack and no other, and
    never elsewhere without it). If unsure, the full name is kept."""
    packs, ambiguous = _brands(source or "")
    out, at = [], 0
    for p in product_names(text):
        stem = p.stem.upper()
        if stem in ambiguous or packs.get(stem) != frozenset({p.pack}):
            continue
        # A full stop after a form word may end the sentence too ("... DURAFEN 100MG TAB."): kept.
        out.append(text[at:p.stem_end] + ("." if text[p.pack_start:p.pack_end].endswith(".") else ""))
        at = p.pack_end
    return "".join(out) + text[at:]


def for_the_ear(text: str, source: str) -> str:
    """Plain `text` as a listener needs it, before speak(): a plant code beside its own hospital's
    name left out, and a product's strength and pack left out when its brand words name that
    one product in `source` (the answer the text is about). "HCG Hospitals, Bhavnagar
    (hospital code HC22)" is "HCG Hospitals, Bhavnagar"; "ZAVIEDGE 2GM/0.5MG INJ VIAL: ₹5.39 L"
    is "ZAVIEDGE: ₹5.39 L". It only removes words: no figure is added or changed."""
    return _short_brands(_without_codes(text or ""), source or "")


# ---------------------------------------------------------------------------------------------
# Markdown to sentences
# ---------------------------------------------------------------------------------------------

_FENCE = re.compile(r"^\s*(```|~~~)")
_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$|^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_HEADING = re.compile(r"^\s*#{1,6}\s")
_RULE_LINE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_QUOTE = re.compile(r"^\s*>\s?")
_BULLET = re.compile(r"^\s*(?:[-*+•▪◦]|\d{1,2}[.)])\s+")
_INLINE = (
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), ""),                     # images
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),                 # links -> their words
    (re.compile(r"<[^>]+>"), " "),                                 # html tags
    (re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1"), r"\2"),         # bold
    (re.compile(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])"), r"\1"),   # italic *x*
    (re.compile(r"(?<![\w])_(?=\S)(.+?)(?<=\S)_(?![\w])"), r"\1"),       # italic _x_
    (re.compile(r"~~(.+?)~~"), r"\1"),                             # strike-through
    (re.compile(r"`([^`]*)`"), r"\1"),                             # inline code
)
# Words that end in a full stop without ending the sentence.
_NOT_AN_END = frozenset({"e.g.", "i.e.", "vs.", "approx.", "rs.", "dr.", "mr.", "mrs.", "ms.",
                         "no.", "st.", "inc.", "ltd.", "co.", "pvt.", "etc."})
_SENTENCE_END = re.compile(r"[.!?]+[\"”’)]*\s+")


def _no_symbols(text: str) -> str:
    # emoji and pictographs (the ⚠️ banner) have no spoken form; ₹ is a currency sign, kept
    return "".join(ch for ch in text if unicodedata.category(ch) not in ("So", "Cf", "Mn"))


def _split_sentences(line: str) -> list[str]:
    parts, start = [], 0
    for m in _SENTENCE_END.finditer(line):
        words = line[:m.start() + 1].rsplit(None, 2)
        last_word = words[-1].lower()
        next_char = line[m.end():m.end() + 1]
        # A letter after a figure is its scale, not an initial: "₹62.0 K. The total ..." ends there.
        scale = len(words) > 1 and words[-2][-1:].isdigit()
        if last_word in _NOT_AN_END or (re.fullmatch(r"[a-z]\.", last_word) and not scale):
            continue   # "vs. last month", "Dr. A. Rao"
        if next_char and not (next_char.isupper() or next_char.isdigit() or next_char in "₹\"“('"):
            continue
        parts.append(line[start:m.end()].strip())
        start = m.end()
    tail = line[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _prose_lines(text: str) -> list[tuple[str, bool]]:
    """(line, follows) for each prose line of a markdown answer, markdown removed; headings,
    rules, code and tables dropped. `follows` is True when only blank lines stand between the
    line and the one before it, so nothing was dropped in between."""
    out: list[tuple[str, bool]] = []
    in_code = follows = False
    for raw in (text or "").splitlines():
        if not raw.strip():
            continue
        if _FENCE.match(raw):
            in_code, follows = not in_code, False
            continue
        if in_code or _TABLE_LINE.match(raw) or _HEADING.match(raw) or _RULE_LINE.match(raw):
            follows = False
            continue
        line = _BULLET.sub("", _QUOTE.sub("", raw))
        for pattern, repl in _INLINE:
            line = pattern.sub(repl, line)
        line = re.sub(r"\s+", " ", _no_symbols(line)).strip()
        if line:
            out.append((line, follows))
            follows = True
    return out


def sentences(text: str) -> list[str]:
    """The prose of a markdown answer as sentences: one per bullet or sentence, headings, rules,
    code and tables dropped (they are what the screen is for)."""
    return [s for line, _follows in _prose_lines(text) for s in _split_sentences(line)]


def has_table(text: str) -> bool:
    """True when a markdown answer holds a table."""
    return any(_TABLE_LINE.match(line) for line in (text or "").splitlines())


# ---------------------------------------------------------------------------------------------
# Reading numbers back out of words (the check)
# ---------------------------------------------------------------------------------------------

_UNIT_WORDS = {w: i for i, w in enumerate(_ONES[:10])}
_TEEN_WORDS = {w: i for i, w in enumerate(_ONES) if i >= 10}
_TENS_WORDS = {w: 10 * i for i, w in enumerate(_TENS) if w}
_ORDINAL_UNITS = {_ordinal_words(i): i for i in range(1, 10)}
_ORDINAL_TEENS = {_ordinal_words(i): i for i in range(10, 20)}
_ORDINAL_TENS = {_ordinal_words(10 * i): 10 * i for i in range(2, 10)}
# the scales as the speaker spells them (never "cr" or "mn")
_SCALE_NUMBER_WORDS = {w: _SCALE_VALUE[_SCALE_WORDS[w]]
                       for w in ("thousand", "lakh", "lakhs", "crore", "crores", "million", "billion")}
_STARTS = set(_UNIT_WORDS) | set(_TEEN_WORDS) | set(_TENS_WORDS) | set(_ORDINAL_UNITS) \
    | set(_ORDINAL_TEENS) | set(_ORDINAL_TENS)


_WORD_TOKEN = re.compile(r"[a-z]+|[^\sa-z]")


def _word_token_spans(text: str) -> list[tuple[str, int, int]]:
    """(token, start, end) of each word and each other mark of `text`, lower case, a hyphen
    between letters read as a space. Lowered one character at a time, so the places are the
    text's own."""
    low = "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in (text or ""))
    low = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", low)
    return [(m.group(0), m.start(), m.end()) for m in _WORD_TOKEN.finditer(low)]


def _word_tokens(text: str) -> list[str]:
    return [token for token, _start, _end in _word_token_spans(text)]


def _two_digits(toks: list[str], k: int) -> Optional[tuple[int, int]]:
    """A ten-to-ninety-nine at toks[k] ("sixteen", "twenty six"): (value, next index)."""
    if k >= len(toks):
        return None
    if toks[k] in _TEEN_WORDS:
        return _TEEN_WORDS[toks[k]], k + 1
    if toks[k] in _TENS_WORDS:
        if k + 1 < len(toks) and toks[k + 1] in _UNIT_WORDS and toks[k + 1] != "zero":
            return _TENS_WORDS[toks[k]] + _UNIT_WORDS[toks[k + 1]], k + 2
        return _TENS_WORDS[toks[k]], k + 1
    return None


def _read_number(toks: list[str], i: int) -> Optional[tuple[Decimal, int]]:
    """The number spelt out from toks[i], if one starts there: (value, next index)."""
    n, k, negative = len(toks), i, False
    if toks[k] in ("minus", "negative") and k + 1 < n and toks[k + 1] in _STARTS:
        negative, k = True, k + 1
    if toks[k] not in _STARTS:
        return None
    sign = -1 if negative else 1

    # a code read digit by digit: "zero five", "one zero zero zero two three four"
    if toks[k] in _UNIT_WORDS and k + 1 < n and toks[k + 1] in _UNIT_WORDS:
        j = k
        while j < n and toks[j] in _UNIT_WORDS:
            j += 1
        return sign * Decimal("".join(str(_UNIT_WORDS[t]) for t in toks[k:j])), j

    # a year: "twenty twenty-six", "nineteen ninety-nine", "nineteen oh five"
    first = _two_digits(toks, k)
    if first:
        high, j = first
        if j + 1 < n and toks[j] == "oh" and toks[j + 1] in _UNIT_WORDS:
            return sign * Decimal(high * 100 + _UNIT_WORDS[toks[j + 1]]), j + 2
        second = _two_digits(toks, j)
        if second and second[0] >= 10:
            return sign * Decimal(high * 100 + second[0]), second[1]

    # a cardinal: units, teens and tens, then hundreds and scales; it may end in an ordinal
    total, current, last_scale, prev, j = Decimal(0), 0, None, None, k
    while j < n:
        w = toks[j]
        if w in _UNIT_WORDS or w in _ORDINAL_UNITS:
            if prev in ("unit", "teen"):
                break
            current += _UNIT_WORDS.get(w, _ORDINAL_UNITS.get(w, 0))
            prev, j = "unit", j + 1
            if w in _ORDINAL_UNITS:
                break
        elif w in _TEEN_WORDS or w in _ORDINAL_TEENS:
            if prev in ("unit", "teen", "tens"):
                break
            current += _TEEN_WORDS.get(w, _ORDINAL_TEENS.get(w, 0))
            prev, j = "teen", j + 1
            if w in _ORDINAL_TEENS:
                break
        elif w in _TENS_WORDS or w in _ORDINAL_TENS:
            if prev in ("unit", "teen", "tens"):
                break
            current += _TENS_WORDS.get(w, _ORDINAL_TENS.get(w, 0))
            prev, j = "tens", j + 1
            if w in _ORDINAL_TENS:
                break
        elif w == "hundred":
            if prev not in ("unit", "teen", "tens") or current % 100 == 0 or current >= 100:
                break
            current *= 100
            prev, j = "hundred", j + 1
        elif w in _SCALE_NUMBER_WORDS:
            size = _SCALE_NUMBER_WORDS[w]
            if prev is None or (prev == "scale" and (last_scale is None or size <= last_scale)):
                break
            if last_scale is not None and size > last_scale:
                total = (total + current) * size     # "two thousand crore"
            else:
                total += current * size
            current, last_scale, prev, j = 0, size, "scale", j + 1
        else:
            break
    if prev is None:
        return None
    value = total + current

    # decimals, read digit by digit, and a scale after them: "forty-three point six nine crore"
    if j + 1 < n and toks[j] == "point" and toks[j + 1] in _UNIT_WORDS:
        j += 1
        digits = ""
        while j < n and toks[j] in _UNIT_WORDS:
            digits += str(_UNIT_WORDS[toks[j]])
            j += 1
        value = Decimal(f"{int(value)}.{digits}")
        while j < n and toks[j] in _SCALE_NUMBER_WORDS:
            value *= _SCALE_NUMBER_WORDS[toks[j]]
            j += 1
    return sign * value, j


def _scan(toks: list[str]) -> list[tuple[Decimal, int, int]]:
    """(value, first token, next token) of every number spelt out in toks. A "minus" straight
    after a figure is a subtraction, not the sign of the number after it."""
    out: list[tuple[Decimal, int, int]] = []
    i, after_figure = 0, False
    while i < len(toks):
        if after_figure and toks[i] == "minus":
            i += 1
        got = _read_number(toks, i) if i < len(toks) else None
        if got:
            out.append((got[0], i, got[1]))
            i, after_figure = got[1], True
        elif i < len(toks):
            # the figure's own words ("rupees", "percent", a unit) and the pause between two
            # figures keep it straight after the figure; any other word does not
            after_figure = after_figure and (toks[i] == "," or _in_figure(toks[i]))
            i += 1
    return out


def spoken_numbers(text: str) -> list[Decimal]:
    """Every number written in words in `text`, at its full scale ("sixteen point three nine
    lakh" is 1,639,000). A "minus" straight after a figure is a subtraction, not the sign of the
    number after it: "one point two minus zero point five" is 1.2 and 0.5, as source_numbers
    reads "1.2 − 0.5"."""
    return [value for value, _start, _end in _scan(_word_tokens(text))]


# Words that read as a number but say none: "first" and "last" place things in order ("the first
# month"), and "one" as a pronoun ("one of the hospitals", "the one with ...", "the other one").
_NOT_NUMBER_WORDS = frozenset({"first", "last"})
_PRONOUN_ONE = re.compile(r"(?<![A-Za-z])(?:one\s+of|(?:the|this|that|each|any|every|no|which|first|last|other)\s+one)"
                          r"(?![A-Za-z])", re.I)


def number_word_spans(text: str) -> list[tuple[int, int, Decimal]]:
    """(start, end, value) of each number written in words in `text`, read as spoken_numbers reads
    them ("twenty-six", "sixteen point three nine lakh", "second"), except a lone "first" or "last"
    and the pronoun "one" (_PRONOUN_ONE)."""
    spans = _word_token_spans(text)
    pronouns = [(m.start(), m.end()) for m in _PRONOUN_ONE.finditer(text or "")]
    out = []
    for value, first, after in _scan([token for token, _s, _e in spans]):
        words = [token for token, _s, _e in spans[first:after]]
        start, end = spans[first][1], spans[after - 1][2]
        if words == ["one"] and any(s <= start and end <= e for s, e in pronouns):
            continue
        if len(words) == 1 and words[0] in _NOT_NUMBER_WORDS:
            continue
        out.append((start, end, value))
    return out


# The source side reads digits independently of the rules that wrote the words, so a slip in
# one is caught by the other rather than repeated.
# A sign touches its number, or the rupee sign before it ("-₹1.2 Cr", "-5%"), once place_signs
# has joined a spaced one that is a sign ("was - ₹1.20 L"). A list's spaced dash is not a sign:
# in "KR - ₹3.12 Cr" it separates a name from its amount, and in
# "₹1.2 Cr − ₹0.5 Cr" it is a subtraction; speak() reads neither as a negative figure.
_SOURCE_FIGURE = re.compile(
    r"(?P<neg>(?<![\w.)])[-−])?"                                       # -₹1.2 Cr, -5%
    r"(?:(?P<cur>" + _CURRENCY + r")\s?(?P<neg2>[-−]\s?)?)?"                # ₹-1.20 Cr
    r"(?P<a>" + NUMBER + r")"
    r"(?:\s*(?:–|—|-|to)\s*(?(cur)(?:" + _CURRENCY + r")?)\s?(?P<negb>[-−]\s?)?(?P<b>" + NUMBER + r"))?"
    r"(?:\s?(?P<scale>" + _MONEY_SCALE + r"))?")
_SOURCE_YEARS = (
    # FY26, FY 26-27, FY2026-27: two-digit years in the 2000s
    (re.compile(r"FY\s?'?(\d{2})(?!\d)"), lambda m: 2000 + int(m.group(1))),
    (re.compile(r"FY\s?'?\d{2,4}\s?[-–/]\s?'?(\d{2})(?!\d)"), lambda m: 2000 + int(m.group(1))),
    # 2026-27: the second year in the century of the first
    (re.compile(r"(\d{2})\d{2}\s?[-–/]\s?(\d{2})(?!\d)"), lambda m: int(m.group(1)) * 100 + int(m.group(2))),
    # Aug-26, Aug'26
    (re.compile(r"(?i:" + _MONTH + r")\s?[-'’]\s?(\d{2})(?!\d)"), lambda m: 2000 + int(m.group(1))),
)


def source_numbers(text: str) -> set[Decimal]:
    """Every number the source text states, each at its full scale: "₹43.69 Cr" is 436,900,000,
    "₹1–2 lakh" is 100,000 and 200,000, "98.42%" is 98.42, "Aug-26" is 2026. Numbers it
    writes in words ("the four hospitals") count too."""
    values: set[Decimal] = set()
    text = place_signs(text or "")
    for m in _SOURCE_FIGURE.finditer(text):
        scale_word = m["scale"]
        scale = _scale(scale_word, money=bool(m["cur"])) if scale_word else None
        size = _SCALE_VALUE[scale] if scale else Decimal(1)
        # A sign that touches its number is the number's own, after a figure too ("1.2 −0.5",
        # "92% -3%"), so a voice that drops it or reads it "to" fails the check.
        sign = -1 if m["neg"] or m["neg2"] else 1
        values.add(sign * Decimal(m["a"].replace(",", "")) * size)
        if m["b"]:
            values.add((-1 if m["negb"] else 1) * Decimal(m["b"].replace(",", "")) * size)
    for pattern, year in _SOURCE_YEARS:
        values.update(Decimal(year(m)) for m in pattern.finditer(text))
    values.update(spoken_numbers(text))
    return values


def check_figures(spoken: str, source: str) -> bool:
    """True when every number in the spoken words is a number the source states, at the same
    scale. A spoken text with no numbers passes."""
    stated = source_numbers(source)
    return all(value in stated for value in spoken_numbers(spoken))


# ---------------------------------------------------------------------------------------------
# The turn result, spoken
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TurnResult:
    """The final result of a chat turn, as much of it as the voice needs.

    kind      "answer" | "clarify" | "error"
    text      the answer, question or error text (an answer without the orchestrator's ⚠️
              banner, which the caller takes off: voice_reply.without_caveat)
    options   a clarify's choices (an answer's follow-up chips are not spoken)

    The badge and the charts and table do not change what is said: every answer is spoken the
    same way, and nothing points at the screen.
    """
    kind: str = "answer"
    text: str = ""
    options: tuple[str, ...] = ()

    @classmethod
    def from_reply(cls, reply: Mapping[str, Any]) -> "TurnResult":
        """From the reply chat_service saves: {"text", "options", "kind", ...}; its other keys
        ("verified", "chart", "table", ...) are not read."""
        return cls(kind=str(reply.get("kind") or "answer"), text=str(reply.get("text") or ""),
                   options=tuple(str(o) for o in (reply.get("options") or []) if str(o).strip()))


# What speak() leaves when it cannot read a figure: a digit, "₹", "%", the slash of a pair of
# numbers it would not guess at, or a sign it could not place (UNREAD). Any other character of a
# number (a vulgar fraction "½", a superscript "²", a Roman numeral "Ⅻ") is never read either:
# _number_char.
_UNSPEAKABLE = re.compile(r"[\d₹%/" + UNREAD + r"]")


def _number_char(text: str) -> bool:
    """True when `text` holds a character of Unicode's number categories (N*)."""
    return any(unicodedata.category(ch)[0] == "N" for ch in text)


# A count's own number, as a slot holds it: a whole number, grouped or not, with its sign.
_COUNT = re.compile(r"(?P<sign>[-−])?(?P<a>" + NUMBER + r")")
_ORDINAL_DIGITS = re.compile(r"\d+")


def say_slot(text: str, family: str) -> str:
    """One number slot's figure (app/ai/voice_slots.py), said on its own, never next to the words
    around it: speak(text), except that a count reads a four-digit number as a number ("1950
    invoices" is "one thousand nine hundred fifty", never a year) and a rank cell of a table as
    an ordinal ("1" is "first")."""
    if family.startswith("count"):
        m = _COUNT.fullmatch(text)
        if m:
            return _signed(m["sign"], _number_words(m["a"]))
    if family == "ordinal" and _ORDINAL_DIGITS.fullmatch(text):
        return _ordinal_words(int(text))
    return speak(text)


def _words(text: str) -> int:
    return len(text.split())


def _end(text: str) -> str:
    text = text.rstrip(" ,;:—–-")
    return text if text.endswith((".", "!", "?")) else text + "."


# Words that belong to a spoken figure: a cut must not fall between them.
_FIGURE_WORDS = _STARTS | set(_SCALE_NUMBER_WORDS) | {
    "hundred", "point", "minus", "plus", "oh", "rupees", "rupee", "percent"} | {
    w for pair in UNITS.values() for one in pair for w in one.split()}


def _in_figure(word: str) -> bool:
    return all(part in _FIGURE_WORDS for part in word.strip(",.;:").lower().split("-"))


def _says_qualifying(text: str) -> bool:
    return any(term.search(text) for term in _QUALIFYING)


def _shorten(said: str, limit: int) -> Optional[str]:
    """A spoken sentence cut to `limit` words: at the last comma that fits, else at a word that
    is not inside a figure. None when what the cut drops says a qualifying word (_QUALIFYING:
    ", excluding returns and credit notes ..."): the cut sentence would state more than the
    answer does."""
    clauses = said.split(", ")
    kept: list[str] = []
    for clause in clauses:
        if _words(", ".join(kept + [clause])) > limit:
            break
        kept.append(clause)
    if kept:
        return None if _says_qualifying(", ".join(clauses[len(kept):])) else _end(", ".join(kept))
    words = said.split()
    cut = limit
    while cut > 0 and _in_figure(words[cut - 1]) and _in_figure(words[cut]):
        cut -= 1
    cut = cut or limit
    return None if _says_qualifying(" ".join(words[cut:])) else _end(" ".join(words[:cut]))


# A sentence that only says more follows ("Here's the breakdown:"). Said alone it is a
# promise the voice does not keep, so it is not said.
_FILLER = re.compile(
    r"^(?:(?:here(?:'s|’s|\s+is|\s+are)|below\s+(?:is|are))\s+(?:the|a|an)\s+)?(?:quick\s+|full\s+)?"
    r"(?:breakdown|details|summary|figures|numbers|split|list|overview)\s*[.:!]?$", re.I)
# A lead-in that ends on a word that needs what follows it ("... by margin missed are:").
# Said as a sentence of its own it was "... by margin missed are."
_UNFINISHED = re.compile(r"\b(?:are|is|was|were|include|includes|including|follows|following|below"
                         r"|these|of|to|by|for|with|and|or|the|a|an)\s*:$", re.I)


def _statements(text: str) -> list[tuple[str, str]]:
    """An answer's sentences for the voice, as (sentence, lead): fillers left out, and an
    unfinished lead-in joined to the line straight after it, its list's first item ("... are:
    ZAVIEDGE 2GM/0.5MG INJ VIAL: ₹5.39 L missed"); `lead` is that lead-in, else "". With
    nothing straight after it (a table came next) the lead-in is left out too."""
    out: list[tuple[str, str]] = []
    lead = ""
    for line, follows in _prose_lines(text):
        found = [s for s in _split_sentences(line) if not _FILLER.match(s)]
        if lead and follows and found:
            out.append((f"{lead} {found.pop(0)}", lead))
        lead = ""
        if found and _UNFINISHED.search(found[-1]):
            lead = found.pop()
        out.extend((s, "") for s in found)
    return out


def _said_statements(text: str) -> list[str]:
    """The statements (_statements) the code reading may say, in order. A closing "Would you
    like to explore…?" is an invitation for the screen, not the answer."""
    found = [sentence for sentence, _lead in _statements(text)]
    return [sentence for sentence in found if not sentence.endswith("?")] or found


def _reading(text: str) -> tuple[list[str], bool]:
    """The spoken sentences of an answer's code reading, and whether the answer was cut: it has
    a table, or more statements or words than MAX_SENTENCES / MAX_WORDS hold. Each sentence is
    read for_the_ear, so the limits count the words that are said. An answer that is cut is
    said as its first statement only (_speak_answer), so nothing is read past the cut. A first
    statement past MAX_WORDS is cut (_shorten), or said whole up to MAX_UNCUT_WORDS when its cut
    would drop a qualifying clause; past that, nothing is said ([], True)."""
    spoken: list[str] = []
    cut = has_table(text)
    for sentence in _said_statements(text):
        said = _end(speak(for_the_ear(sentence, text)))
        if not spoken:
            if _words(said) > MAX_WORDS:
                cut = True
                short = _shorten(said, MAX_WORDS)
                if short is None and _words(said) > MAX_UNCUT_WORDS:
                    return [], cut                 # no safe cut and too long whole: CANT_READ
                said = short or said
            spoken.append(said)
            continue
        if len(spoken) < MAX_SENTENCES and _words(said) <= MAX_WORDS - _words(" ".join(spoken)):
            spoken.append(said)
            continue
        cut = True
        break
    return spoken, cut


def needs_summary(text: str) -> bool:
    """True when the code reading of an answer leaves part of it unsaid (a table, a list past
    the second statement, prose past MAX_SENTENCES or MAX_WORDS of words said for the ear). A
    shorter answer is already what a colleague would say aloud."""
    return _reading(text)[1]


# Where a clause of a statement ends, for _qualifies.
_QUALIFIED_CLAUSE_BREAK = re.compile(r"[,;:]\s+")


def _qualifies(first: str, second: str) -> bool:
    """True when an answer's `second` statement may change what its `first` means: its opening
    clause says a _QUALIFYING word before any amount ("However, this figure is provisional.",
    "Excluding returns, it was ₹8.40 Cr.", "The figures exclude returns."), or a clause of it
    that says an amount of the first again says one ("The 96.84% is provisional."). One after an
    amount of its own qualifies that amount, not the first ("Spend was ₹8.40 Cr after returns."),
    and one in a later clause says more about its own subject ("These items represent high
    spend, with ZAVIEDGE alone accounting for 5.63%")."""
    amounts = _amount_spans(second)
    opening = _QUALIFIED_CLAUSE_BREAK.split(second[:amounts[0][0]] if amounts else second)[0]
    if _says_qualifying(opening):
        return True
    again = _amount_values(first)
    return any(_amount_values(clause) & again and _says_qualifying(clause)
               for clause in _QUALIFIED_CLAUSE_BREAK.split(second))


def _speak_answer(text: str) -> str:
    """The code reading of an answer: a short answer whole, a long one (the reading cut it) as
    its first statement only (LONG_ANSWER_SENTENCES), unless its second statement qualifies the
    first (_qualifies): then both when the reading holds both, else CANT_READ. CANT_READ too when
    it has no statement to say."""
    spoken, cut = _reading(text)
    if cut and spoken:
        statements = _said_statements(text)
        if len(statements) > 1 and _qualifies(statements[0], statements[1]):
            return " ".join(spoken[:2]) if len(spoken) > 1 else CANT_READ
        spoken = spoken[:LONG_ANSWER_SENTENCES]
    return " ".join(spoken) if spoken else CANT_READ


def _join_choices(choices: Sequence[str]) -> str:
    if len(choices) == 1:
        return choices[0]
    return ", ".join(choices[:-1]) + (", or " if len(choices) > 2 else " or ") + choices[-1]


def _speak_clarify(question: str, options: Sequence[str]) -> str:
    source = "\n".join([question, *options])
    said = " ".join(_end(speak(for_the_ear(s, source))) for s in sentences(question)) or CLARIFY_FALLBACK
    choices = [c for c in (_end(speak(for_the_ear(" ".join(sentences(o)), source))).rstrip(".!?")
                           for o in options[:MAX_OPTIONS]) if c]
    if choices:
        said += f" The choices are {_join_choices(choices)}."
    return said


def speakable(said: str, source: str) -> bool:
    """True when spoken words hold no digit, "₹", "%", number slash, UNREAD or other number
    character, and every number in them is one `source` states, at the same scale."""
    return not _UNSPEAKABLE.search(said) and not _number_char(said) and check_figures(said, source)


def build_speech(result: Union[TurnResult, Mapping[str, Any]], summary: Optional[str] = None) -> str:
    """The words the voice says for one finished chat turn. See the module docstring for the
    rules; every figure spoken is one the answer states, or none is spoken.

    `summary` is a spoken summary of the answer (app/ai/voice_summary.from_analysis, in words). It
    is said in place of the code reading, as it is, when it is not blank and passes speakable()
    against the answer; without it, a long answer is said as its first statement only
    (LONG_ANSWER_SENTENCES). It is ignored for a clarify and an error. A checked and an unchecked
    answer are spoken alike (the caller passes the answer without its ⚠️ banner); when neither
    the summary nor the reading can be said, CANT_READ is."""
    turn = result if isinstance(result, TurnResult) else TurnResult.from_reply(result)
    if turn.kind == "error":
        return ERROR
    if turn.kind == "clarify":
        said = _speak_clarify(turn.text, turn.options)
        return said if speakable(said, "\n".join([turn.text, *turn.options])) else CLARIFY_FALLBACK
    if summary and summary.strip() and speakable(summary, turn.text):
        return _end(summary.strip())
    said = _speak_answer(turn.text)
    return said if speakable(said, turn.text) else CANT_READ
