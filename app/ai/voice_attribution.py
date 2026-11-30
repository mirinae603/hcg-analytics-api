"""Who, what and when each slot of a spoken summary is said of, and the contradictions code can prove.

The spoken summary is written with number slots (app/ai/voice_slots.py), so its figures are the
answer's own by construction. What is left to check is what each figure is said WITH: a slot put
with a hospital, an item, a segment, a period or a measure the answer does not give it, a rise or
fall its values or the answer contradict, a rank the answer does not state. Only a provable
contradiction rejects a reply: when the answer is ambiguous nothing is proven and the reply
passes. The answer is read as leniently as its wording allows (read_answer: each slot's source),
the reply as a listener hears it (read_reply: what each slot use is said of).

Both sides are read on their token text (slots as "{F1}") in units (a prose sentence, a list
line, a table body row) cut into clauses (at ", ", "; ", ": ", a dash, " and ", " while ",
" whereas ", " but ", " before ", " then ", a comparison's "versus", the ends of a "from {F1} ...
to {F2}" movement and brackets; never inside a name, a token, a month span, a coordinated list,
a bracket of names only or a period length's bracket). Five attributes are read: hospital
(hospitals.named), item (product names, the item keys of the answer's list leads and table rows
and the capitalised subjects of its figures' clauses), segment (SEGMENTS), period (P slots,
month words and spans, "this period", "the latest month"; a quarter or financial year of
unknown months by its text) and measure (Measure: base, scope, aggregate, share; the words of a
clause belong to the slot they follow or lead to, _owner).

A source value is ANY (unknown: no conflict possible), GROUP (no single subject's: an average,
the rest, a total across the answer's subjects), RANKED (the answer's "top 5 brands" as a
group), Together (the group of items or hospitals a list gives: "Together they cost ..."), a
frozenset of values (more than one is ambiguous: any of them passes), and for a segment WHOLE
(a figure of no segment beside the same measure's for a segment). The reply side may also say
OTHER(v) ("the other hospital"), RANKED ("the top {N1} brands") or Several (names a listener
cannot tie to the slot: never any one source's).

The checks: mismatched_pair (attribution), direction (rise, fall, improve, worsen, narrow,
widen, ease, steady, comparatives, and a movement said with no direction word), rank (highest,
lowest, top, led, cheapest ...), repeated_figure (one value said twice of one subject and
period), each with the plain-words rules of its function.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, NamedTuple, Optional

from app.ai import hospitals, speech, voice_slots
from app.ai.voice_slots import FIGURE, PERIOD, RANK, TOKEN, _W, _forms, _month_number, _terms

ANY = "any"
GROUP = "group"
HOSPITAL, ITEM, SEGMENT, WHEN, MEASURE = "hospital", "item", "segment", "period", "measure"
NAMED = (HOSPITAL, ITEM, SEGMENT)
# The most words a line lead may hold ("HCG KR Bangalore: ...", "Out-of-formulary cost: ...").
MAX_LEAD_WORDS = 6


class Period(NamedTuple):
    """A period: its months as (year or None, month), and whether it is a window of more than
    one month as written (a range, a year, a financial year, a period length)."""
    months: frozenset[tuple[Optional[int], int]]
    window: bool


class Measure(NamedTuple):
    """What a figure measures: its base (spend, compliance, margin missed ...), scope (oof,
    formulary, all), aggregate (total, average, rate:<period>) and, for a share, the (base,
    scope) it is a share of. None on an axis: unknown."""
    base: Optional[str] = None
    scope: Optional[str] = None
    aggregate: Optional[str] = None
    share: Optional[tuple[Optional[str], Optional[str]]] = None


class Other(NamedTuple):
    """A reply's "the other hospital", "another brand", "the rest", or an answer's "the other
    hospitals" after it leaves one out ("Excluding HCG KR Bangalore, ..."): anything but `value`."""
    value: frozenset


class Together(NamedTuple):
    """An answer's figure for a group of the items or hospitals it lists ("Together they cost
    ...", "these 5 hospitals account for ..."): no one member's, nor everyone's when the list is
    a ranking (`ranked`: "the top 3 brands"). `members`: each listed one's values."""
    members: frozenset[frozenset]
    ranked: bool


# A reply's "the top {N1} brands" (or hospitals): the answer's ranked list as a group.
RANKED = "ranked"
# The segment of a figure the answer gives for the whole when it also gives one for a segment
# ("formulary compliance ... 84.10%. Oncology compliance ... 70.00%"): said as a segment's, it
# conflicts.
WHOLE = frozenset({"whole"})


class Several(NamedTuple):
    """A reply's slot heard with several names of one kind and nothing that ties one of them to
    it ("HCG Jaipur and HCG Indore had {F1}", "it" after a pair): a listener cannot tell whose it
    is, so it is no one source's."""
    values: frozenset


def _values(value: Any) -> frozenset:
    """The names a reply's said value holds (Several's or a set's own)."""
    return value.values if isinstance(value, Several) else value


NO_MEASURE = Measure()


# ---------------------------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------------------------

_MONTH_FORMS: dict[str, str] = {
    **{abbr: full.lower() for abbr, full in speech.MONTHS.items()},
    **{full.lower(): full.lower() for full in speech.MONTHS.values()},
    "sept": "september",
}
_MONTH_ALTERNATION = "|".join(sorted(_MONTH_FORMS, key=len, reverse=True))
_MONTH_AT = re.compile(r"(?<![A-Za-z])(" + _MONTH_ALTERNATION + r")\.?(?![A-Za-z])", re.I)
_MONTH_WORD = r"(?:" + _MONTH_ALTERNATION + r")\.?"
_MONTH_YEAR = r"(?:[\s'’-]*\d{2}(?:\d{2})?)?"          # Jun-26, June 2026
_MONTH_SPAN = re.compile(
    r"(?<![A-Za-z])(?:between\s+(" + _MONTH_WORD + r")" + _MONTH_YEAR + r"\s+and\s+(" + _MONTH_WORD + r")"
    r"|(" + _MONTH_WORD + r")" + _MONTH_YEAR + r"\s*(?:–|—|-|to|through|till|until)\s*(" + _MONTH_WORD
    + r"))(?![A-Za-z])", re.I)


def _month_key(word: str) -> Optional[str]:
    """A month as written ("Jun", "June.", "AUG") to its full name in lower case. "may" in lower
    case is the verb."""
    word = word.rstrip(".")
    return None if word == "may" else _MONTH_FORMS.get(word.lower())


def _months(text: str) -> set[str]:
    """The months a text names, by full name in lower case (capitalised words only)."""
    return {_MONTH_FORMS[w.lower()] for w in re.findall(r"[A-Za-z]+", text or "")
            if w[0].isupper() and w.lower() in _MONTH_FORMS}


SEGMENTS: dict[str, re.Pattern] = {
    "non-onco": re.compile(_W + r"non[\s-]*onco(?:logy)?(?![A-Za-z])", re.I),
    "onco": re.compile(_W + r"(?:onco(?:logy)?|cancer\s+drugs?)(?![A-Za-z])", re.I),
    "inpatient": re.compile(_W + r"(?:in[\s-]*patients?|IP)(?![A-Za-z])"),
    "outpatient": re.compile(_W + r"(?:out[\s-]*patients?|OP)(?![A-Za-z])"),
    "generic": re.compile(_W + r"generics?(?![A-Za-z])", re.I),
    "branded": re.compile(_W + r"branded(?![A-Za-z])", re.I),
}

# Measures: the most specific base wins (margin missed > margin loss > potential margin >
# non-compliance > out-of-formulary rate > compliance > saving > purchase, revenue, sales,
# consumption > spend > a base the code does not know); "drug cost", "spend" and "expenditure"
# are one. "missed" is the margin missed, with or without "margin" ("missed {F11} in margin").
# Non-compliance and the out-of-formulary rate or share are bases of their own, never compliance:
# "non-compliance was {F4}" is not the compliance figure.
_MISSED = re.compile(_W + r"miss\w*", re.I)
_MEASURE_BASES: tuple[tuple[str, re.Pattern], ...] = (
    ("margin loss", re.compile(_W + r"(?:margin\s+loss|lost\s+margin|margin\s+lost)(?![A-Za-z])", re.I)),
    ("potential margin", re.compile(_W + r"potential\s+margin", re.I)),
    ("non-compliance", re.compile(_W + r"(?:non|un)[\s-]*complian\w*", re.I)),
    ("oof rate", re.compile(_W + r"(?:out[\s-]+of[\s-]+formulary|non[\s-]*formulary|OOF)\s+(?:rate|share|percentage"
                            r"|proportion)s?(?![A-Za-z])", re.I)),
    ("compliance", re.compile(_W + r"complian\w*", re.I)),
    ("saving", re.compile(_W + r"sav(?:e|es|ed|ing|ings)(?![A-Za-z])", re.I)),
    ("purchase", re.compile(_W + r"purchas\w*", re.I)),
    ("revenue", re.compile(_W + r"revenues?(?![A-Za-z])", re.I)),
    ("sales", re.compile(_W + r"(?:sales|sold)(?![A-Za-z])", re.I)),
    ("consumption", re.compile(_W + r"consum\w*", re.I)),
    ("spend", re.compile(_W + r"(?:spend|spends|spent|spending|costs?|expenditures?)(?![A-Za-z])", re.I)),
)
# Words that name a measure none of the bases is ("profit", "a shortfall", "the margin gap",
# "generic use"): a base of its own ("other:<word>"), so a slot said as one conflicts with a
# known measure.
_OTHER_BASES: tuple[tuple[str, re.Pattern], ...] = tuple(
    (name, re.compile(_W + r"(?:" + words + r")(?![A-Za-z])", re.I)) for name, words in (
        ("profit", r"profits?"), ("loss", r"loss(?:es)?"), ("shortfall", r"shortfalls?"), ("gap", r"gaps?"),
        ("deficit", r"deficits?"), ("surplus", r"surplus(?:es)?"),
        ("use", r"usage|utili[sz]ation|(?<=generic\s)use|(?<=drug\s)use|(?<=formulary\s)use"), ("rate", r"rates?")))
_OTHER = "other:"
_SPECIFIC = ("margin missed",) + tuple(base for base, _p in _MEASURE_BASES)
# Out of formulary; "non-compliance" before a cost is its scope too ("non-compliance cost {F1}").
_OOF = re.compile(_W + r"(?:out[\s-]+of[\s-]+formulary|non[\s-]*formulary|OOF|(?:non|un)[\s-]*complian\w*)"
                  r"(?![A-Za-z])", re.I)
_FORMULARY = re.compile(r"(?<![A-Za-z-])(?:(?:on|in)-)?(?<!of\s)formulary(?![A-Za-z-])", re.I)
# "spent {F2} on drugs": all drugs, when nothing says out of formulary or formulary.
_ALL_DRUGS_AFTER = re.compile(r"\s*(?:\{F\d+\}\s+)?(?:on|for)\s+(?:all\s+)?(?:the\s+)?(?:drugs|medicines)(?![A-Za-z])"
                              r"(?!\s+(?:outside|off|not))", re.I)
_ALL_SCOPE = re.compile(_W + r"(?:(?:total|overall)\s+(?:(?:drug|purchase|pharmacy)\s+)?$|all\s+drugs)", re.I)
_SCOPES = (("oof", _OOF), ("formulary", _FORMULARY))
# What calls a figure a total: "in total", "combined", "summed to", "cumulatively", "the
# aggregate", "for the quarter", "quarterly", "the whole quarter's".
_TOTAL_WORDS = (r"in\s+total|in\s+all|combined|altogether|total(?:led|ed|ling|ing)?|cumulative(?:ly)?"
                r"|sum(?:s|med|ming)?\s+(?:to|up)|aggregate|quarterly|for\s+the\s+(?:whole\s+|entire\s+)?"
                r"(?:quarter|period|year|window)|the\s+(?:whole|entire)\s+(?:quarter|period|year|window)")
_AGGREGATES: tuple[tuple[str, re.Pattern], ...] = (
    ("total", re.compile(_W + r"(?:" + _TOTAL_WORDS + r")(?![A-Za-z])", re.I)),
    ("average", re.compile(_W + r"(?:averag\w*|mean)(?![A-Za-z])", re.I)),
    ("rate:day", re.compile(_W + r"(?:(?:a|per|each|every)\s+day|daily)(?![A-Za-z])", re.I)),
    ("rate:week", re.compile(_W + r"(?:(?:a|per|each|every)\s+week|weekly)(?![A-Za-z])", re.I)),
    ("rate:month", re.compile(_W + r"(?:(?:a|per|each|every)\s+month|monthly)(?![A-Za-z])", re.I)),
    ("rate:year", re.compile(_W + r"(?:(?:a|per|each|every)\s+year|yearly|annual(?:ly)?)(?![A-Za-z])", re.I)),
)
# A reply's markers that call a figure everyone's or the whole period's (7.1e).
_TOTAL_MARKER = re.compile(_W + r"(?:total|overall|averag\w*|" + _TOTAL_WORDS + r")(?![A-Za-z])", re.I)
# An answer clause with one of these takes the answer's opening window as its period.
_AGGREGATE_PERIOD = re.compile(_W + r"(?:total|averag\w*|mean|overall|across|in\s+all|combined|during|over)"
                               r"(?![A-Za-z])", re.I)
# Words that say a figure belongs to no single subject (when the answer names two or more).
_GROUP_WORDS = re.compile(_W + r"(?:average|averaging|mean|median|target|benchmark|goal|rest|others?|another"
                          r"|remaining|all|every|each|group|network|overall|in\s+all|across\s+all|combined|together"
                          r"|total)(?![A-Za-z])", re.I)
_EXPLICIT_GROUP: dict[str, re.Pattern] = {
    HOSPITAL: re.compile(_W + r"(?:all\s+(?:HCG\s+)?hospitals|every\s+hospital|across\s+the\s+network|the\s+network"
                         r"|across\s+HCG)(?![A-Za-z])", re.I),
    ITEM: re.compile(_W + r"(?:all\s+(?:the\s+)?(?:brands|products|items))(?![A-Za-z])", re.I),
}
_RELATIVE_PERIOD = _terms(r"(?:previous|prior|preceding|earlier)\b", r"ago\b", r"YoY\b",
                          r"(?:last|same)\s+(?:month|quarter|year)\s+(?:before|earlier)\b")
_THIS_PERIOD = re.compile(_W + r"(?:(?:during|across|over|in)\s+)?(?:this|the\s+same)\s+period(?![A-Za-z])", re.I)
_LATEST_MONTH = re.compile(_W + r"the\s+(?:latest|most\s+recent|final|last)\s+month(?![A-Za-z])", re.I)
_FIRST_MONTH = re.compile(_W + r"the\s+first\s+month(?![A-Za-z])", re.I)
# What may open a clause before its back reference: a joining word ("and it", "but its").
_JOINER = r"^\W*(?:(?:and|but|while|whereas|with|though|although|yet|so)\s+)?"
_BACK_REFERENCE: dict[str, re.Pattern] = {
    HOSPITAL: re.compile(_JOINER + r"(?:this|that|the|its|their)\s+(?:hospital|site|unit)(?![A-Za-z])", re.I),
    ITEM: re.compile(_JOINER + r"(?:this|that|the|its)\s+(?:brand|product|drug|item|molecule)(?![A-Za-z])", re.I),
}
_PRONOUN = re.compile(_JOINER + r"(?:it|its|they|their|these|this|that|which)(?![A-Za-z])", re.I)
# A relative pronoun points back inside its own sentence ("..., which is {F12} of ...").
_RELATIVE = re.compile(r"^\W*(?:which|that|who)(?![A-Za-z])", re.I)
_FORMER_LATTER = re.compile(_JOINER + r"the\s+(former|latter)(?![A-Za-z])", re.I)
_OTHER_REF: dict[str, re.Pattern] = {
    HOSPITAL: re.compile(_W + r"(?:the\s+other\s+(?:hospital|site|unit)s?|another\s+(?:hospital|site|unit))"
                         r"(?![A-Za-z])", re.I),
    ITEM: re.compile(_W + r"(?:the\s+other\s+(?:brand|product|drug|item)s?|another\s+(?:brand|product|drug|item))"
                     r"(?![A-Za-z])", re.I),
}
_REST = re.compile(_W + r"(?:the\s+rest|others)(?![A-Za-z])", re.I)
# Words right before a hospital or item that leave it out of the statement ("Excluding HCG KR
# Bangalore, ...", "hospitals other than HCG KR Bangalore"): voice_summary._EXCLUSION's words.
_EXCLUDED = re.compile(_W + r"(?:exclud\w*|except(?:\s+for)?|apart\s+from|other\s+than"
                       r"|(?:leave|leaves|leaving|left)\s+out)\s+\Z", re.I)
# Words that make a figure the listed items' together ("Together they cost", "these 5 hospitals").
_TOGETHER = re.compile(_W + r"(?:they|their|these|those|together|combined|collectively|between\s+them)(?![A-Za-z])",
                       re.I)
_RANKED_PHRASE = re.compile(_W + r"(?:top|bottom)\s+\{(N\d+)\}", re.I)
_RANKED_KIND = {"hospital": HOSPITAL}            # what a ranking of a noun ranks; any other noun ranks items
# Before a name on a comparison's second side, which a later "it" does not point to, and which is
# not the subject of a figure before it ("its compliance was {F5} below HCG KR Bangalore's").
_SECOND_SIDE = re.compile(_W + r"(?:ahead\s+of|followed\s+by|behind|than|compared\s+(?:with|to)|versus|vs\.?|against"
                          r"|trail\w*|below|above)(?![A-Za-z])", re.I)
# A part of a reply that says an extreme or an end within its lead-in's window ("over {P2},
# spend peaked at {F5}", "rose to {F5}"): the window is where, not what, the figure is.
_WITHIN = re.compile(_W + r"(?:to|reach\w*|hit\w*)\s+\{F\d+\}", re.I)

# Where a clause ends, and what joins coordinated names.
_COMPARE_BREAK = re.compile(r"\s+(?:versus|vs\.?|compared\s+(?:with|to)|as\s+against|against)\s+", re.I)
_CLAUSE_BREAK = re.compile(r",\s+|;\s+|:\s+|\s*—\s*|\s+–\s+|\s+(?:and|while|whereas|but|before|then|after\s+which)\s+",
                           re.I)
_FROM = re.compile(_W + r"from\s+", re.I)
_TO = re.compile(r"\s+to\s+", re.I)
_LIST_JOIN = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+")
_PARENS = re.compile(r"\(([^()]*)\)")
_GROUP_BEFORE = re.compile(r"(?<![A-Za-z])HCG(?:[\s,]+Hospitals?)?[\s,-]*\Z")
_LEAD = re.compile(r"^(?:-\s+)?(?P<lead>[^:()\n]+?)(?::\s|\s[-–—]\s|\s\()")
_SENTENCE_END = re.compile(r"[.!?]+[\"”’)]*\s+(?=[A-Z{₹\"“(\d])")

# Directions (7.2) and ranks (7.3): each set's words. Never "made up", "up to", "broken down",
# "fell short" or "declined to/by" (refused).
_NOT_MADE = r"(?<!make\s)(?<!makes\s)(?<!made\s)(?<!making\s)"
_NOT_REFUSED = r"(?!\s+(?:to|by)\s+(?!\{)[A-Za-z])"
_FALL_WORDS = r"(?:fall|falls|fell|fallen|falling)"
_DIRECTION_SETS: dict[str, tuple[re.Pattern, ...]] = {
    "rise": _terms(r"increas", r"(?:rise|rises|rose|risen|rising)(?![A-Za-z])", r"grow", r"grew(?![A-Za-z])",
                   r"growth(?![A-Za-z])", _NOT_MADE + r"up\s+(?:from|by|on)(?![A-Za-z])",
                   r"(?:went|gone|go|goes|going)\s+up(?![A-Za-z])", r"upwards?(?![A-Za-z])(?!\s+of)", r"climb",
                   r"jump", r"gain(?:s|ed)?(?![A-Za-z])", r"soar", r"surg(?:e|es|ed|ing)(?![A-Za-z])", r"spik",
                   r"skyrocket", r"balloon", r"(?:swell|swollen)", r"escalat", r"upswing", r"uptick",
                   r"rebound"),
    "fall": _terms(r"decreas", _FALL_WORDS + r"(?![A-Za-z])(?!\s+short)", r"drop",
                   r"(?:decline|declines|declined|declining)(?![A-Za-z])" + _NOT_REFUSED,
                   r"down\s+(?:from|by|on)(?![A-Za-z])", r"(?:went|gone|go|goes|going)\s+down(?![A-Za-z])",
                   r"downwards?(?![A-Za-z])", r"dip", r"slip", r"(?:shr[iu]nk|shrank)", r"reduc", r"plung", r"tumbl",
                   r"slump", r"plummet", r"(?:sink|sinks|sank|sunk|sinking)(?![A-Za-z])", r"downturn", r"downswing",
                   r"downtick", r"(?:slid|slide|slides|sliding)(?![A-Za-z])"),
    "improve": _terms(r"improv"),
    "worsen": _terms(r"worsen", r"deteriorat"),
    "narrow": _terms(r"narrow(?:s|ed|ing)?(?![A-Za-z])"),
    "widen": _terms(r"widen"),
    "ease": _terms(r"eas(?:e|es|ed|ing)(?![A-Za-z])"),
    "steady": _terms(r"(?:steady|stable|flat|unchanged|constant)(?![A-Za-z])",
                     r"held\s+steady(?![A-Za-z])"),
}
_OPPOSITE = {"rise": "fall", "fall": "rise"}
_COMPARATIVES: dict[str, tuple[re.Pattern, ...]] = {
    "more": _terms(r"higher(?![A-Za-z])", r"more\s+than(?![A-Za-z])", r"above(?![A-Za-z])", r"exceed\w*",
                   r"ahead(?![A-Za-z])", r"greater(?![A-Za-z])", r"larger(?![A-Za-z])", r"bigger(?![A-Za-z])",
                   r"outstrip", r"outspen", r"outpac", r"(?:beat|beats|beating)(?![A-Za-z])"),
    "less": _terms(r"lower(?![A-Za-z])", r"less\s+than(?![A-Za-z])", r"below(?![A-Za-z])", r"behind(?![A-Za-z])",
                   r"smaller(?![A-Za-z])", r"fewer(?![A-Za-z])", r"trail", r"(?:lag|lags|lagged|lagging)(?![A-Za-z])"),
}
# The comparatives that are adjectives: their second side may come after a slot of their own
# ("higher at {F5} than ...") or not at all ("even higher at {F4}").
_ADJECTIVE_COMPARATIVE = re.compile(r"(?:higher|lower|greater|larger|bigger|smaller|fewer)", re.I)
_RANK_SETS: dict[str, tuple[re.Pattern, ...]] = {
    "high": _terms(r"highest(?![A-Za-z])", r"top(?![A-Za-z])(?!\s+\{N)", r"top(?:s|ped|ping)(?![A-Za-z])",
                   r"the\s+most(?![A-Za-z])(?!\s+of)", r"largest(?![A-Za-z])", r"biggest(?![A-Za-z])",
                   r"greatest(?![A-Za-z])", r"costliest(?![A-Za-z])", r"dearest(?![A-Za-z])", r"priciest(?![A-Za-z])",
                   r"maximum(?![A-Za-z])", r"peak(?:ed|s)?(?![A-Za-z])", r"leading(?![A-Za-z])",
                   r"(?:lead|leads|led)(?![A-Za-z])(?!\s+to(?![A-Za-z]))", r"dominat", r"the\s+bulk(?![A-Za-z])",
                   r"(?:ranked|came)\s+first(?![A-Za-z])", r"a\s+high\s+of(?![A-Za-z])",
                   r"(?:new|record|all[\s-]+time)\s+highs?(?![A-Za-z])", r"a\s+record(?![A-Za-z])"),
    "low": _terms(r"lowest(?![A-Za-z])", r"bottom(?![A-Za-z])(?!\s+\{N)", r"the\s+least(?![A-Za-z])",
                  r"smallest(?![A-Za-z])", r"cheapest(?![A-Za-z])", r"fewest(?![A-Za-z])", r"minimum(?![A-Za-z])",
                  r"(?:ranked|came)\s+last(?![A-Za-z])", r"a\s+low\s+of(?![A-Za-z])",
                  r"(?:new|record|all[\s-]+time)\s+lows?(?![A-Za-z])"),
}
_NOT_RANK = re.compile(_W + r"(?:at\s+least|at\s+most|most\s+of)(?![A-Za-z])", re.I)
_CHANGE_SLOT = re.compile(r"(?:(?<![A-Za-z])by\s+|(?:increase|rise|growth|gain|jump|decrease|drop|fall|decline"
                          r"|reduction|dip|change)\s+of\s+)(\{F\d+\})", re.I)


# ---------------------------------------------------------------------------------------------
# Reading a text: mentions, units, clauses
# ---------------------------------------------------------------------------------------------

class _Mention(NamedTuple):
    kind: str
    start: int
    end: int
    values: frozenset
    window: bool = False
    excluded: bool = False       # left out by the words before it ("Excluding HCG KR Bangalore")


class _Clause(NamedTuple):
    start: int
    end: int
    role: Optional[str]          # "move0" / "move1" (a movement's ends), "side0" / "side1" (a comparison's)
    group: int                   # which movement or comparison
    parent: Optional[int]        # a bracket's clause: the clause it opens in


class _Unit(NamedTuple):
    start: int
    end: int
    kind: str                    # "sentence", "bullet", "row", "header"
    line: int
    sentence: int                # its index among the text's units
    clauses: tuple[_Clause, ...]


class _Doc:
    """One text read once: its mentions of each kind, units and clauses, and the slot tokens."""

    def __init__(self, text: str, slotted: voice_slots.Slotted, item_keys: frozenset[str],
                 line_starts: Optional[list[int]] = None, kinds: Optional[list[str]] = None) -> None:
        self.text = text
        self.slotted = slotted
        self.tokens = [(m.group(1) + m.group(2), m.start(), m.end()) for m in TOKEN.finditer(text)]
        self.mentions = _mentions(text, slotted, item_keys)
        self.code_conflicts = _code_conflicts(text)
        self.units = _units(self, line_starts or [0], kinds or [voice_slots.PROSE])

    def of(self, kind: str, start: int, end: int) -> list[_Mention]:
        """The names of `kind` between start and end that their clause is about: never one it
        leaves out ("Excluding HCG KR Bangalore, ..."), which only "the other hospitals" points
        back to."""
        return [m for m in self.mentions if m.kind == kind and start <= m.start and m.end <= end and not m.excluded]

    def values(self, kind: str, start: int, end: int) -> Optional[frozenset]:
        """What the text states of `kind` between start and end: the union of its names' values,
        a set of Periods for the period, None when it states none."""
        return _stated_by(kind, self.of(kind, start, end))

    def tokens_in(self, start: int, end: int) -> list[tuple[str, int, int]]:
        return [t for t in self.tokens if start <= t[1] and t[2] <= end]

    def locate(self, at: int) -> tuple[int, _Unit, int, _Clause]:
        """(unit index, unit, clause index, clause) of the place `at`: the unit and clause it is
        in, else the last ones that start before it."""
        u = max((k for k, unit in enumerate(self.units) if unit.start <= at), default=0)
        unit = self.units[u]
        c = max((k for k, clause in enumerate(unit.clauses) if clause.start <= at), default=0)
        return u, unit, c, unit.clauses[c]


def _stated_by(kind: str, found: list[_Mention]) -> Optional[frozenset]:
    """What names state of `kind`: the union of their values, a set of Periods for the period,
    None when there are none."""
    if not found:
        return None
    if kind == WHEN:
        return frozenset(Period(m.values, m.window) for m in found)
    return frozenset().union(*(m.values for m in found))


def _hospital_mentions(text: str) -> list[_Mention]:
    """Each place `text` names a hospital (hospitals.named), "HCG" or "HCG Hospitals," before the
    name part of it."""
    out = []
    for start, end, codes in hospitals.named(text):
        group = _GROUP_BEFORE.search(text, 0, start)
        out.append(_Mention(HOSPITAL, group.start() if group else start, end, frozenset(codes)))
    return out


def _code_conflicts(text: str) -> list[tuple[int, int]]:
    """Where a hospital's name is followed by the bracketed code of another hospital ("HCG Indore
    (HC31)" when HC31 is Jaipur)."""
    known = hospitals.plant_codes()
    found = hospitals.named(text)
    out = []
    for (s1, e1, c1), (s2, e2, c2) in zip(found, found[1:]):
        if text[s1:e1] not in known and text[s2:e2] in known and re.fullmatch(
                r"\s*\(\s*(?:(?i:hospital|plant|unit|site)\s+)?(?:(?i:code)\s*:?\s*)?", text[e1:s2]) \
                and not set(c1) & set(c2):
            out.append((s1, e2))
    return out


def item_key(stem: str, strengths: str = "") -> tuple[str, str]:
    """A product as compared: its brand words in capitals and its strengths ("" when unsaid)."""
    return stem.upper(), strengths


def _mentions(text: str, slotted: voice_slots.Slotted, item_keys: frozenset[str]) -> list[_Mention]:
    """Every hospital, item, segment and period a text names, in order: hospitals; product names
    and an answer product's brand word said alone; the answer's item keys; segments (non-onco
    before onco); P slots with their months; month spans in words; month words."""
    mentions = _hospital_mentions(text)
    taken = [(m.start, m.end) for m in mentions]
    products = speech.product_names(text, for_slots=True)
    for p in products:
        mentions.append(_Mention(ITEM, p.start, p.pack_end,
                                 frozenset({item_key(p.stem, voice_slots._strengths(text[p.pack_start:p.pack_end]))})))
        taken.append((p.start, p.pack_end))
    stems = {stem for stem, _strengths in slotted.products}
    for stem in stems:
        first = stem.split()[0]
        for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(first) + r"(?![A-Za-z0-9])", text, re.I):
            if not any(s <= m.start() < e for s, e in taken):
                mentions.append(_Mention(ITEM, m.start(), m.end(), frozenset({item_key(stem)})))
    for key in item_keys:
        for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(key) + r"(?![A-Za-z0-9])", text, re.I):
            if not any(s <= m.start() < e for s, e in taken):
                mentions.append(_Mention(ITEM, m.start(), m.end(), frozenset({("key", key.lower())})))
                taken.append((m.start(), m.end()))
    seg_taken: list[tuple[int, int]] = []
    for name, pattern in SEGMENTS.items():
        for m in pattern.finditer(text):
            if not any(s <= m.start() < e for s, e in seg_taken + taken):
                mentions.append(_Mention(SEGMENT, m.start(), m.end(), frozenset({name})))
                seg_taken.append((m.start(), m.end()))
    token_spans = []
    labels, joined = _period_labels(slotted)
    previous: Optional[re.Match] = None
    for m in TOKEN.finditer(text):
        token_spans.append((m.start(), m.end()))
        slot_id = m.group(1) + m.group(2)
        slot = slotted.slot(slot_id)
        after_quarter = previous is not None and joined.get(slot_id) == previous.group(1) + previous.group(2) \
            and _FY_JOIN.fullmatch(text, previous.end(), m.start())
        previous = m
        if slot is not None and slot.kind == PERIOD and slot.months:
            window = len(slot.months) > 1 or slot.family in ("window", "fy", "year", "quarter", "half") \
                or slot.family.startswith("length:")
            mentions.append(_Mention(WHEN, m.start(), m.end(), slot.months, window))
        elif slot_id in labels and not after_quarter:
            mentions.append(_Mention(WHEN, m.start(), m.end(), frozenset({(_LABEL_YEAR, labels[slot_id])}), True))
    spans = []
    for m in _MONTH_SPAN.finditer(text):
        first, last = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        a, b = _month_key(first), _month_key(last)
        if a and b and not any(s <= m.start() < e for s, e in token_spans):
            months = voice_slots._span(_month_number(a), _month_number(b), None)
            mentions.append(_Mention(WHEN, m.start(), m.end(), months, True))
            spans.append((m.start(), m.end()))
    for m in _MONTH_AT.finditer(text):
        name = _month_key(m.group(1))
        if name and not any(s <= m.start() < e for s, e in token_spans + spans):
            mentions.append(_Mention(WHEN, m.start(), m.end(), frozenset({(None, _month_number(name))})))
    mentions = [m._replace(excluded=True) if m.kind in (HOSPITAL, ITEM) and _EXCLUDED.search(text, 0, m.start) else m
                for m in mentions]
    return sorted(mentions, key=lambda m: (m.start, m.end))


# A quarter, a half or a financial year whose months are unknown ("Q1 FY27": FY27 may be 2025-26
# or 2026-27) is compared by its text, as one "month" (_LABEL_YEAR, its text): "Q1 FY27" is never
# "Q2 FY27". A quarter's financial year written right after it is part of its text.
_LABEL_YEAR = -1
_FY_JOIN = re.compile(r"[^\S\n]?")
_LABELLED = ("quarter", "half", "fy")


def _period_labels(slotted: voice_slots.Slotted) -> tuple[dict[str, str], dict[str, str]]:
    """The text of each period slot of unknown months (_LABELLED), a quarter's or half's with its
    financial year ("Q1FY27"), and which financial-year slots are part of the quarter before
    them (fy slot id: the quarter's id)."""
    labels: dict[str, str] = {}
    joined: dict[str, str] = {}
    for line in slotted.lines:
        tokens = [t for t in line.tokens if slotted.slot(t[0]).kind == PERIOD]
        for k, (slot_id, _s, end) in enumerate(tokens):
            slot = slotted.slot(slot_id)
            if slot.months or slot.family not in _LABELLED:
                continue
            label = slot.text
            nxt = tokens[k + 1] if k + 1 < len(tokens) else None
            if slot.family != "fy" and nxt and slotted.slot(nxt[0]).family == "fy" and not slotted.slot(nxt[0]).months \
                    and _FY_JOIN.fullmatch(line.text, end, nxt[1]):
                label += slotted.slot(nxt[0]).text
                joined[nxt[0]] = slot_id
            labels[slot_id] = re.sub(r"\s+", "", label).upper()
    return labels, joined


def _protected(doc: _Doc, start: int, end: int) -> list[tuple[int, int]]:
    """Spans a clause is never cut inside: names, tokens, month spans, coordinated name lists."""
    spans = [(m.start, m.end) for m in doc.mentions if start <= m.start < end]
    spans += [(s, e) for _id, s, e in doc.tokens if start <= s < end]
    spans += [(s, e) for _kind, s, e, _values in _coordinated(doc, start, end)]
    return spans


def _coordinated(doc: _Doc, start: int, end: int) -> list[tuple[str, int, int, list[frozenset]]]:
    """Runs of two or more names of one kind, or periods, joined only by "and" or ", " ("HCG
    Jaipur and HCG Indore", "ALPHAMAB 100MG INJ and BETAMAB 50MG INJ", "{P1} and {P3}"): (kind,
    start, end, each one's value in order, as doc.values gives it)."""
    out = []
    for kind in NAMED + (WHEN,):
        names = [m for m in doc.mentions if m.kind == kind and start <= m.start and m.end <= end]
        run: list[_Mention] = []
        for m in names + [None]:
            if m is not None and run and _LIST_JOIN.fullmatch(doc.text[run[-1].end:m.start]):
                run.append(m)
                continue
            if len(run) >= 2:
                out.append((kind, run[0].start, run[-1].end, [doc.values(kind, r.start, r.end) for r in run]))
            run = [m] if m is not None else []
    return out


class Paired(NamedTuple):
    """A coordinated list's value for one slot: the k-th name (`in_order`), or the whole list
    when the counts differ."""
    value: frozenset
    in_order: bool


def _paired(doc: _Doc, kind: str, unit: _Unit, at: int) -> Optional[Paired]:
    """A coordinated list's value for the F slot at `at`, read in order as English reads it, with
    or without "respectively": the k-th name for the k-th slot when the list has as many names as
    the slots it reaches, else the whole list. A list reaches the slots after it in its clause
    and the next one (before the next name of its kind; "A and B had {F1} and {F3}"), or, when
    none follow it, the slots before it in its clause and the one before, back to the last name
    of its kind ("{F1} and {F3} at A and B respectively"). None when no list reaches the slot."""
    for k, start, end, values in _coordinated(doc, unit.start, unit.end):
        if k != kind:
            continue
        c = next((n for n, x in enumerate(unit.clauses) if x.start <= start < x.end), 0)
        stop = unit.clauses[min(c + 1, len(unit.clauses) - 1)].end
        later = [m.start for m in doc.mentions if m.kind == kind and end <= m.start < stop]
        stop = min([stop] + later)
        slots = [s for slot_id, s, _e in doc.tokens_in(end, stop) if slot_id.startswith(FIGURE)]
        if at >= end:
            if c + 1 < len(unit.clauses) and at >= unit.clauses[c].end and _refers(
                    doc.text[unit.clauses[c + 1].start:unit.clauses[c + 1].end], kind):
                continue                     # "...; the latter had {F1}": its own reference
        elif not slots:
            low = max(c - 1, 0)
            while low < c and doc.of(kind, unit.clauses[low].start, unit.clauses[low].end):
                low += 1                     # a clause that names its own
            begin = unit.clauses[low].start
            if doc.of(kind, begin, start):
                continue
            slots = [s for slot_id, s, _e in doc.tokens_in(begin, start) if slot_id.startswith(FIGURE)]
        else:
            continue
        if at in slots:
            if len(slots) == len(values):
                return Paired(values[slots.index(at)], True)
            return Paired(frozenset().union(*values), False)
    return None


def _refers(body: str, kind: str) -> bool:
    """True when a clause opens with a back reference to an earlier name ("it", "this hospital",
    "the latter", "the other brand")."""
    own, other = _BACK_REFERENCE.get(kind), _OTHER_REF.get(kind)
    return bool(_PRONOUN.search(body) or _FORMER_LATTER.search(body) or (own and own.search(body))
                or (other and other.search(body)))


# A capitalised word or two that is the subject of a clause with a figure ("Pembrolizumab had an
# out-of-formulary cost of {F1}"): an item the answer names in prose, read like a list lead.
_SUBJECT = re.compile(r"(?:^|[,;:]\s+|\.\s+|(?<![A-Za-z])and\s+)(?:-\s+)?(?P<s>[A-Z][a-z]{3,}(?:\s+[A-Z][a-z]{3,})?)"
                      r"\s+(?:had|has|was|were|cost|costs|spent|accounted|made|used|recorded|showed|saw|reached"
                      r"|stood|came|missed)(?![A-Za-z])")
_NOT_SUBJECTS = frozenset({"the", "this", "that", "these", "those", "there", "here", "which", "each", "every",
                           "both", "most", "other", "another", "overall", "total", "hospital", "hospitals", "brand",
                           "brands", "item", "items", "product", "products", "drug", "drugs", "network", "none"})


def _ranked_list(slotted: voice_slots.Slotted, text: str, kind: str, start: int, end: int) -> bool:
    """True when the token text between start and end says a ranked list of `kind` ("the top
    {N1} brands", "the top {N1} hospitals"): a group of its first N, never one of them nor all."""
    if kind == SEGMENT:
        return False
    for m in _RANKED_PHRASE.finditer(text, start, end):
        slot = slotted.slot(m.group(1))
        if slot is not None and _RANKED_KIND.get(slot.noun or "", ITEM) == kind:
            return True
    return False


def _subjects(text: str) -> set[str]:
    """The item keys a line of token text gives in prose (_SUBJECT): each subject whose clause
    holds an F slot and that is no hospital, month, segment, measure, product, group word or
    pronoun, in lower case."""
    out = set()
    for m in _SUBJECT.finditer(text):
        word = m.group("s")
        rest = re.split(r"[,;.]\s|\sand\s", text[m.end("s"):], maxsplit=1)[0]
        if "{F" not in rest or any(w.lower() in _NOT_SUBJECTS for w in word.split()) or _phrases(
                text, m.start("s"), m.end()):
            continue                         # "Margin missed was ...": a measure, no item
        if (hospitals.named(word) or _MONTH_AT.search(word) or any(p.search(word) for p in SEGMENTS.values())
                or _phrases(word, 0, len(word)) or _GROUP_WORDS.search(word) or _PRONOUN.search(word)
                or speech.product_names(word, for_slots=True)):
            continue
        out.add(word.lower())
    return out


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """(start, end) of each sentence of one prose line of token text: it ends at ".", "!" or "?"
    before a capital, a token, a rupee sign, a quote or a digit, never after an abbreviation or an
    initial (speech._NOT_AN_END)."""
    out, at = [], start
    for m in _SENTENCE_END.finditer(text, start, end):
        words = text[at:m.start() + 1].rsplit(None, 1)
        last = words[-1].lower() if words else ""
        if last in speech._NOT_AN_END or re.fullmatch(r"[a-z]\.", last):
            continue
        out.append((at, m.start() + 1))
        at = m.end()
    if text[at:end].strip():
        out.append((at, end))
    return out


def _units(doc: _Doc, line_starts: list[int], kinds: list[str]) -> list[_Unit]:
    """A text's units, in order: each prose or heading sentence, each list line, each table row
    (its cells its clauses; a table's first row is its header)."""
    units: list[_Unit] = []
    text = doc.text
    header_done = False
    for k, (start, kind) in enumerate(zip(line_starts, kinds)):
        end = line_starts[k + 1] - 1 if k + 1 < len(line_starts) else len(text)
        if kind == voice_slots.RULE:
            header_done = True
            continue
        if kind == voice_slots.TABLE:
            row_kind = "row" if header_done else "header"
            cells = [(start + s, start + e) for s, e in voice_slots._table_cells(text[start:end])] or [(start, end)]
            units.append(_Unit(start, end, row_kind, k, len(units),
                               tuple(_Clause(s, e, None, 0, None) for s, e in cells)))
            continue
        header_done = False
        if kind == voice_slots.BULLET:
            spans = [(start, end)]
        else:
            spans = _sentence_spans(text, start, end)
        for s, e in spans:
            units.append(_Unit(s, e, "bullet" if kind == voice_slots.BULLET else "sentence", k, len(units),
                               tuple(_cut(doc, s, e))))
    return units


def _cut(doc: _Doc, start: int, end: int) -> list[_Clause]:
    """The clauses of one unit (see the module docstring)."""
    text = doc.text
    protected = _protected(doc, start, end)

    def free(at: int) -> bool:
        return not any(s <= at < e for s, e in protected)

    cuts: list[tuple[int, int, str]] = []        # (start, end, what)
    for m in _CLAUSE_BREAK.finditer(text, start, end):
        if free(m.start()) and free(m.end() - 1):
            cuts.append((m.start(), m.end(), "break"))
    for m in _COMPARE_BREAK.finditer(text, start, end):
        if free(m.start()):
            cuts.append((m.start(), m.end(), "compare"))
    # a movement: "from {Fa} ... to {Fb}", cut at its "to"
    for m in _FROM.finditer(text, start, end):
        first = next(((s, e) for _id, s, e in doc.tokens if m.end() <= s < end and _id.startswith(FIGURE)), None)
        if not first or any(c[0] < first[0] and c[0] >= m.start() for c in cuts):
            continue
        to = _TO.search(text, first[1], end)
        if to and not any(first[1] <= c[0] < to.start() for c in cuts) and any(
                to.end() <= s < end and _id.startswith(FIGURE) for _id, s, _e in doc.tokens):
            cuts.append((to.start(), to.end(), "move"))
    # brackets: cuts of their own, unless they hold only names or follow a period length's noun
    for m in _PARENS.finditer(text, start, end):
        inner = text[m.start(1):m.end(1)]
        names_only = not TOKEN.search(inner) and all(
            any(x.start <= m.start(1) + w.start() < x.end for x in doc.mentions if x.kind == HOSPITAL)
            or re.fullmatch(r"(?i:hospital|plant|unit|site|code)", w.group(0)) for w in re.finditer(r"\S+", inner))
        before = text[start:m.start()]
        length = re.search(r"\{P(\d+)\}\s+[A-Za-z]+\s*$", before)
        slot = doc.slotted.slot(f"P{length.group(1)}") if length else None
        if names_only or (slot is not None and slot.family.startswith("length:")):
            continue
        cuts.append((m.start(), m.start() + 1, "open"))
        cuts.append((m.end() - 1, m.end(), "close"))
    cuts.sort()
    clauses: list[_Clause] = []
    at, role_next, group = start, None, 0
    parent: Optional[int] = None                 # inside a bracket: the clause it opens in
    for s, e, what in cuts:
        if s < at:
            continue
        if s > at and text[at:s].strip():
            clauses.append(_Clause(at, s, role_next, group, parent))
        role_next = None
        if what == "open":
            parent = len(clauses) - 1 if clauses else None
        elif what == "close":
            parent = None
        elif what in ("move", "compare") and clauses:
            group += 1
            first, second = ("move0", "move1") if what == "move" else ("side0", "side1")
            clauses[-1] = clauses[-1]._replace(role=first, group=group)
            role_next = second
        at = e
    if text[at:end].strip():
        clauses.append(_Clause(at, end, role_next, group, parent))
    return clauses or [_Clause(start, end, None, 0, None)]


# ---------------------------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------------------------

class _Phrase(NamedTuple):
    base: str
    start: int
    end: int
    scope: Optional[str]


def _phrases(text: str, start: int, end: int) -> list[_Phrase]:
    """The measure phrases between start and end: each base word with its scope, read from the
    words around it ("out-of-formulary drug cost", "spent on out-of-formulary drugs", "total drug
    cost", "formulary compliance"); a word of _OTHER_BASES only where no base is."""
    out = []
    taken: list[tuple[int, int]] = []
    m = _MISSED.search(text, start, end)
    if m:
        out.append(_Phrase("margin missed", m.start(), m.end(), _scope(text, m.start(), m.end(), start, end)))
    for base, pattern in _MEASURE_BASES:
        for m in pattern.finditer(text, start, end):
            if any(s <= m.start() < e for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            out.append(_Phrase(base, m.start(), m.end(), _scope(text, m.start(), m.end(), start, end)))
    for name, pattern in () if out else _OTHER_BASES:     # "compliance rate" is compliance
        for m in pattern.finditer(text, start, end):
            out.append(_Phrase(_OTHER + name, m.start(), m.end(), None))
    return sorted(out, key=lambda p: p.start)


def _scope(text: str, a: int, b: int, start: int, end: int) -> Optional[str]:
    """The scope of the base word at [a, b) within [start, end): "all" for "total" or "overall"
    right before it (with no out-of-formulary word), "oof" or "formulary" for such a word in the
    four words before it, or after it past a slot and "on", "for" or "of" ("spent on
    out-of-formulary drugs", "spent {F2} on formulary drugs"), "all" for "spent {F2} on drugs";
    else None."""
    before = text[max(start, a - 40):a]
    words_before = " ".join(before.split()[-4:])
    after = " ".join(text[b:min(end, b + 40)].split()[:4])
    if _ALL_SCOPE.search(before) and not _OOF.search(words_before):
        return "all"
    for name, pattern in _SCOPES:
        if pattern.search(words_before):
            return name
    if _SCOPE_AFTER.match(text, b, end):
        for name, pattern in _SCOPES:
            if pattern.search(after):
                return name
        if _ALL_DRUGS_AFTER.match(text, b, end):
            return "all"
    return None


# What may stand between a base word and the scope after it: a slot, then "on", "for" or "of".
_SCOPE_AFTER = re.compile(r"\s*(?:\{F\d+\}\s+)?(?:on|for|of)\s", re.I)


def _aggregates(text: str, start: int, end: int) -> list[tuple[str, int, int]]:
    """The aggregate words between start and end, in _AGGREGATES order: (name, start, end).
    "total" right before a measure is its scope, no aggregate ("total drug cost", "total
    out-of-formulary spend"); "a total of", "in total", "average", a rate ("a month", "monthly")."""
    out = []
    for name, pattern in _AGGREGATES:
        for m in pattern.finditer(text, start, end):
            if name == "total" and m.group(0).lower() == "total":
                rest = text[m.end():end]
                if any(p.start == m.end() + (len(rest) - len(rest.lstrip())) for p in _phrases(text, m.end(), end)) \
                        or re.match(r"\s+(?:(?:out[\s-]+of[\s-]+formulary|non[\s-]*formulary|formulary|drug|purchase"
                                    r"|pharmacy)\s+)+", rest, re.I):
                    continue
            out.append((name, m.start(), m.end()))
    return out


def _aggregate(text: str, start: int, end: int) -> Optional[str]:
    """A clause's aggregate: the first of _aggregates."""
    found = _aggregates(text, start, end)
    return found[0][0] if found else None


def _owner(text: str, figures: list[tuple[int, int]], a: int, b: int) -> Optional[int]:
    """Which F slot of a clause the words at [a, b) belong to (an index into `figures`, their
    (start, end) in order): the slot they come right after (one word may stand between: "{F1}
    spent on ...", "{F2} margin missed", "{F8} a month"), else the next slot after them ("a cost
    of {F2}"), else the last slot before them ("{F1} of out-of-formulary spend"). So in "at {F1}
    with an out-of-formulary drug cost of {F2}" the cost is F2's, never F1's."""
    for k, (_s, e) in enumerate(figures):
        if e <= a <= _WORD_AFTER.match(text, e, b).end() + 1:
            return k
    after = [k for k, (s, _e) in enumerate(figures) if s >= b]
    if after:
        return after[0]
    before = [k for k, (_s, e) in enumerate(figures) if e <= a]
    return before[-1] if before else None


def _measure_at(doc: _Doc, clause: _Clause, at: int, end_at: int, share_target: Optional[Measure] = None) -> Measure:
    """The measure a clause gives the slot at [at, end_at) (a clause's own measure when at ==
    end_at). A percent, percentage-point or basis-point slot may be a share: followed by "of
    (its|the|their)" and a measure phrase ("{F2} of its total drug cost") or another slot ("{F12}
    of {F3}"), or after "share of", "proportion of" a measure ("the generic share of purchase
    value was {F1}"). Otherwise the phrases and aggregate words of the clause that belong to the
    slot (_owner), the most specific; a rupee or count figure "of" a measure has that measure
    ("{F12} of out-of-formulary spend")."""
    text = doc.text
    phrases = everything = _phrases(text, clause.start, clause.end)
    aggregates = _aggregates(text, clause.start, clause.end)
    slot = doc.slotted.slot(text[at + 1:end_at - 1]) if end_at > at else None
    if slot is not None and slot.kind == FIGURE:
        figures = [(s, e) for i, s, e in doc.tokens_in(clause.start, clause.end) if i.startswith(FIGURE)]
        mine = figures.index((at, end_at)) if (at, end_at) in figures else None
        phrases = [p for p in phrases if _owner(text, figures, p.start, p.end) == mine]
        aggregates = [x for x in aggregates if _owner(text, figures, x[1], x[2]) == mine]
    aggregate = aggregates[0][0] if aggregates else None
    if slot is not None and slot.family == "rupees" and not phrases and _SPENT_ON.match(text, end_at, clause.end):
        return Measure("spend", _scope(text, end_at, end_at, clause.start, clause.end), aggregate)
    if slot is not None and _family(slot.family) in _SHARE_FAMILIES:
        share = _SHARE_OF.match(text, end_at, clause.end)
        if share and _TOKEN_NEXT.match(text, share.end(), clause.end):
            return Measure(share=(share_target.base, share_target.scope) if share_target else (None, None))
        # the phrase a share is of may also be the next slot's ("{F2} of its total drug cost of {F3}")
        near = [p for p in everything if share and 0 <= p.start - share.end() <= _SHARE_REACH]
        near += [p for p in phrases if _SHARE_WORD.search(text, max(clause.start, p.start - _SHARE_REACH), p.start)]
        if near:
            return Measure(aggregate=aggregate, share=(near[0].base, near[0].scope))
    if not phrases:
        return Measure(aggregate=aggregate)
    best = _most_specific(phrases)
    return Measure(best.base, best.scope or _clause_scope(phrases), aggregate)


def _family(family: str) -> str:
    return family[len("range:"):] if family.startswith("range:") else family


# A share is a percent, percentage-point or basis-point figure: the slot followed by "of
# (its|the|their)" and a measure phrase within _SHARE_REACH characters ("{F2} of its total drug
# cost"), another slot ("{F12} of {F3}"), or a measure phrase after "share of" ("the generic
# share of purchase value"). A rupee figure "of" a measure is that measure.
_SHARE_FAMILIES = frozenset({"percent", "pp", "bps"})
# An amount right before "on" or "for" some drugs is spent on them ("{F3} on out-of-formulary drugs").
_SPENT_ON = re.compile(r"\s+(?:on|for)\s+(?:[\w-]+\s+){0,2}(?:drugs|items|medicines|brands)(?![A-Za-z])", re.I)
_SHARE_OF = re.compile(r"\s+of\s+(?:its\s+|the\s+|their\s+)?")
_SHARE_WORD = re.compile(r"(?<![A-Za-z])(?:share|proportion|percentage)\s+of\s+(?:[\w-]+\s+){0,3}$", re.I)
_SHARE_REACH = 30
_TOKEN_NEXT = re.compile(r"\{F\d+\}")
# Words right after a slot may follow one word ("{F1} spent on ...", "{F1} margin missed", "{F2}
# compliance", "{F8} a month").
_WORD_AFTER = re.compile(r"\s*(?:\w+\s+)?")


def _most_specific(phrases: list[_Phrase]) -> _Phrase:
    """The most specific phrase (_SPECIFIC); a base the code does not know comes last."""
    return min(phrases, key=lambda p: _SPECIFIC.index(p.base) if p.base in _SPECIFIC else len(_SPECIFIC))


def _clause_scope(phrases: list[_Phrase]) -> Optional[str]:
    scopes = {p.scope for p in phrases if p.scope}
    return scopes.pop() if len(scopes) == 1 else None


def _clause_measure(doc: _Doc, clause: _Clause) -> Measure:
    """A clause's own measure: its most specific base, with its scope and aggregate."""
    phrases = _phrases(doc.text, clause.start, clause.end)
    if not phrases:
        return Measure(None, None, _aggregate(doc.text, clause.start, clause.end))
    best = _most_specific(phrases)
    return Measure(best.base, best.scope or _clause_scope(phrases), _aggregate(doc.text, clause.start, clause.end))


def _merge(primary: Measure, fallback: Measure) -> Measure:
    """`primary`, each unknown axis taken from `fallback`."""
    return Measure(primary.base if primary.base is not None else fallback.base,
                   primary.scope if primary.scope is not None else fallback.scope,
                   primary.aggregate if primary.aggregate is not None else fallback.aggregate,
                   primary.share if primary.share is not None else fallback.share)


# ---------------------------------------------------------------------------------------------
# Reading the answer
# ---------------------------------------------------------------------------------------------

class Source(NamedTuple):
    """Where a slot comes from, as the answer gives it: each named kind and the period as ANY,
    GROUP or a frozenset of values; its Measure; the list or table block it is in (-1: prose);
    its unit's index; whether the answer's words before it call it a total or overall figure
    ("The total out-of-formulary drug cost was {F3}", where "total" is the measure's scope)."""
    hospital: Any
    item: Any
    segment: Any
    period: Any
    measure: Measure
    block: int
    unit: int
    total_marker: bool = False


class Statement(NamedTuple):
    """An answer clause that states a direction, a comparative or a rank: its sets, its
    resolved subjects (per kind, as a Source has them), its measure, and the slots in it."""
    sets: frozenset[str]
    attrs: dict
    measure: Measure
    slots: tuple[str, ...]
    unit: int
    text: str


@dataclass(frozen=True, eq=False)
class AnswerReading:
    """read_answer's result: each slot's Source, how many distinct values of each kind the whole
    answer names, its clauses that state a direction, comparative, rank or multiple, the
    answer's opening window, its plain text (offers dropped) and the bounds it writes before a
    slot ("over {F4}") for the claim checks, and its item keys for reading the reply."""
    slotted: voice_slots.Slotted
    sources: dict[str, Source]
    populations: dict[str, int]
    statements: tuple[Statement, ...]
    opening_window: Optional[frozenset]
    plain: str
    bounds: frozenset[tuple[str, str]]
    item_keys: frozenset[str]


@lru_cache(maxsize=voice_slots.READINGS_CACHED)
def read_answer(slotted: voice_slots.Slotted) -> AnswerReading:
    """The answer read once (cached per slotted answer): see AnswerReading."""
    return _Answer(slotted).reading()


class _Answer:
    """The whole normalised answer (hidden lines too, offers dropped) as one token text, read
    once: its mentions, units and clauses, how many values of each kind it names, its lists and
    tables (blocks) with their lead-ins, and the window its opening states. Resolves each slot's
    source (6.3, 6.4) leniently: an ambiguous source is a set or ANY."""

    def __init__(self, slotted: voice_slots.Slotted) -> None:
        self.slotted = slotted
        texts, starts, kinds, at = [], [], [], 0
        for line in slotted.lines:
            starts.append(at)
            kinds.append(line.kind)
            texts.append(line.text)
            at += len(line.text) + 1
        self.text = "\n".join(texts)
        self.item_keys = self._item_keys(slotted)
        self.doc = _Doc(self.text, slotted, self.item_keys, starts, kinds)
        self.line_starts = starts
        self.kinds = kinds
        self.populations = self._populations()
        self.blocks = self._blocks()
        self.opening = self._opening_window()

    @staticmethod
    def _item_keys(slotted: voice_slots.Slotted) -> frozenset[str]:
        """The answer's item keys: a list line's lead or a table row's first cell that is no
        hospital, period, segment or measure, and no product (products are read by their names)."""
        keys = set()
        rule_seen = False
        for line in slotted.lines:
            cell = None
            if line.kind == voice_slots.RULE:
                rule_seen = True
                continue
            if line.kind == voice_slots.TABLE:
                if rule_seen:
                    cells = [line.text[s:e] for s, e in voice_slots._table_cells(line.text)]
                    cell = next((c for c in cells if c and not c.isdigit()), None)
            else:
                rule_seen = False
                if line.kind == voice_slots.BULLET:
                    lead = _LEAD.match(line.text)
                    cell = lead.group("lead").strip() if lead else None
            if line.kind in (voice_slots.PROSE, voice_slots.BULLET, voice_slots.HEADING):
                keys |= _subjects(line.text)
            if not cell or TOKEN.search(cell) or len(cell.split()) > MAX_LEAD_WORDS:
                continue
            if (hospitals.named(cell) or _MONTH_AT.search(cell) or any(p.search(cell) for p in SEGMENTS.values())
                    or _phrases(cell, 0, len(cell)) or speech.product_names(cell, for_slots=True)):
                continue
            keys.add(cell.strip(" *").lower())
        return frozenset(k for k in keys if k)

    def _populations(self) -> dict[str, int]:
        """How many distinct hospitals, items (by brand), segments and periods the answer names."""
        out = {}
        for kind in NAMED:
            values = set()
            for m in self.doc.mentions:
                if m.kind != kind:
                    continue
                if kind == ITEM:
                    values |= {v[0] if v[0] != "key" else v for v in m.values}
                else:
                    values.add(m.values)
            if kind == HOSPITAL:
                values = {v for v in values if not any(v < w for w in values)}   # a city's codes hold its hospital's
            out[kind] = len(values)
        periods = {(m.values, m.window) for m in self.doc.mentions if m.kind == WHEN}
        out[WHEN] = len(periods)
        return out

    def _blocks(self) -> dict[int, tuple[int, Optional[int]]]:
        """For each line in a list or a table: (its block id, the prose line right before the
        block or None)."""
        out: dict[int, tuple[int, Optional[int]]] = {}
        block = -1
        previous_kind = None
        for k, kind in enumerate(self.kinds):
            in_block = kind in (voice_slots.BULLET, voice_slots.TABLE, voice_slots.RULE)
            if in_block:
                if previous_kind not in (voice_slots.BULLET, voice_slots.TABLE, voice_slots.RULE) or (
                        (kind == voice_slots.BULLET) != (previous_kind == voice_slots.BULLET)):
                    block += 1
                    lead_in = k - 1 if k > 0 and self.kinds[k - 1] in (voice_slots.PROSE, voice_slots.HEADING) else None
                    out[k] = (block, lead_in)
                else:
                    out[k] = (block, out[k - 1][1])
            previous_kind = kind
        return out

    def _opening_window(self) -> Optional[frozenset]:
        """The window the answer's opening statement covers, when it states one."""
        for unit in self.doc.units[:1]:
            windows = [m for m in self.doc.of(WHEN, unit.start, unit.end) if m.window]
            if windows:
                return windows[0].values
        return None

    # ---- resolving one slot ----
    def _own(self, kind: str, unit: _Unit, c: int, at: int) -> Optional[frozenset]:
        """What the slot's own clause states of `kind`: a coordinated list's paired name, the
        clause's names, or, for a bracket's clause, the names of the clause it opens in."""
        clause = unit.clauses[c]
        paired = _paired(self.doc, kind, unit, at)
        if paired is not None:
            return paired.value
        slot = _TOKEN_NEXT.match(self.text, at)
        own = _stated_by(kind, [m for m in self.doc.of(kind, clause.start, clause.end) if not (
            slot and slot.end() <= m.start and _SECOND_SIDE.search(self.text, slot.end(), m.start))])
        if own is None and clause.parent is not None and 0 <= clause.parent < len(unit.clauses):
            parent = unit.clauses[clause.parent]
            own = self.doc.values(kind, parent.start, parent.end)
        return own

    def _back_reference(self, kind: str, u: int, unit: _Unit, c: int) -> Optional[frozenset]:
        """A back reference ("this hospital", "it", "which") in the slot's clause resolves to the
        values its sentence states before it; one that opens the sentence, to the nearest earlier
        unit that states the kind (a list's items are passed back over to their lead-in). A
        segment is no referent: "Its total drug spend" after "... on oncology drugs and ... on
        non-oncology drugs" is the hospital's."""
        if kind == SEGMENT:
            return None
        clause = unit.clauses[c]
        body, opening = self.text[clause.start:clause.end], self.text[unit.start:unit.end]
        own = _BACK_REFERENCE.get(kind)
        # the patterns are anchored at the start: matched on the clause's or the unit's own text
        if c > 0 and ((own and own.search(body)) or _PRONOUN.search(body)):
            return self.doc.values(kind, unit.start, clause.start)
        if not ((own and own.search(opening)) or _PRONOUN.search(opening)):
            return None
        for back in range(u - 1, -1, -1):
            other = self.doc.units[back]
            if other.kind == "bullet" and self.blocks.get(other.line, (None, None))[1] is not None:
                lead_in = self.blocks[other.line][1]
                start = self.line_starts[lead_in]
                found = self.doc.values(kind, start, start + len(self.slotted.lines[lead_in].text))
            else:
                found = self.doc.values(kind, other.start, other.end)
            if found:
                return found
        return None

    def _carry(self, kind: str, unit: _Unit, c: int) -> Optional[frozenset]:
        found: set = set()
        for clause in unit.clauses[:c]:
            if clause.role is not None:
                continue
            values = self.doc.values(kind, clause.start, clause.end)
            if values:
                found |= values
        return frozenset(found) if found else None

    def _lead(self, kind: str, unit: _Unit) -> Optional[frozenset]:
        line_start = self.line_starts[unit.line]
        line_text = self.slotted.lines[unit.line].text
        lead = _LEAD.match(line_text)
        if not lead or len(lead.group("lead").split()) > MAX_LEAD_WORDS or "{F" in lead.group("lead"):
            return None
        return self.doc.values(kind, line_start + lead.start("lead"), line_start + lead.end("lead"))

    def _row(self, kind: str, unit: _Unit) -> Optional[frozenset]:
        if unit.kind != "row":
            return None
        for clause in unit.clauses:
            cell = self.text[clause.start:clause.end]
            if cell.strip().isdigit() or TOKEN.fullmatch(cell.strip()) and self.slotted.slot(
                    cell.strip()[1:-1]).family == "ordinal":
                continue
            return self.doc.values(kind, clause.start, clause.end)
        return None

    def _header(self, kind: str, unit: _Unit, column: int) -> Optional[Any]:
        """The header cell of a table row's column: its values of `kind`, or its measure."""
        line = unit.line
        while line > 0 and self.kinds[line - 1] in (voice_slots.TABLE, voice_slots.RULE):
            line -= 1
        header = next((x for x in self.doc.units if x.line == line and x.kind == "header"), None)
        if header is None or column >= len(header.clauses):
            return None
        cell = header.clauses[column]
        return _clause_measure(self.doc, cell) if kind == MEASURE else self.doc.values(kind, cell.start, cell.end)

    def _lead_in(self, kind: str, unit: _Unit) -> Optional[Any]:
        """The prose line right before a list or table gives its items and rows what they do not
        state: its values of `kind`, or its last known measure."""
        block = self.blocks.get(unit.line)
        if not block or block[1] is None:
            return None
        start = self.line_starts[block[1]]
        end = start + len(self.slotted.lines[block[1]].text)
        if kind == MEASURE:
            measures = [_clause_measure(self.doc, cl) for x in self.doc.units if x.line == block[1] for cl in x.clauses]
            known = [m for m in measures if m.base]
            return known[-1] if known else None
        return self.doc.values(kind, start, end)

    def resolve(self, kind: str, at: int) -> Any:
        """The source of a hospital, item or segment for the slot (or clause) at `at` (6.3): the
        first rule that applies. A clause whose sentence calls its figure the listed items'
        together ("Together they cost {F4}, {F5} of ...") is Together, before a back reference."""
        u, unit, c, clause = self.doc.locate(at)
        own = self._own(kind, unit, c, at)
        if own is not None:
            return own
        if _names_group(self.text, kind, clause, at):
            return GROUP                     # "..., which is {F5} of the network's drug cost of {F6}": F6
        other = _OTHER_REF.get(kind)
        if other and any(other.search(self.text, x.start, x.end) for x in unit.clauses[:c + 1]
                         if x is clause or not self.doc.tokens_in(x.start, x.end)):
            left_out = [m for m in self.doc.mentions if m.kind == kind and m.excluded and m.end <= clause.start]
            if left_out:                     # "Excluding KR, ... Across the other hospitals, the total was {F3}"
                return Other(left_out[-1].values)
        if _ranked_list(self.slotted, self.text, kind, unit.start, clause.end):
            return RANKED                    # "In total, the top 5 brands missed {F3}"
        together = self._together(kind, unit, clause)
        if together is not None:
            return together
        back = self._back_reference(kind, u, unit, c)
        if back is not None:
            return back
        if self.populations[kind] >= 2 and _GROUP_WORDS.search(self.text, clause.start, clause.end):
            return GROUP
        if clause.role in ("move1", "side1"):
            first = next((x for x in unit.clauses if x.group == clause.group and x.role in ("move0", "side0")), None)
            if first is not None:
                values = self.doc.values(kind, first.start, first.end)
                if values:
                    return values
        carried = self._carry(kind, unit, c)
        if carried is not None:
            return carried
        for found in (self._lead(kind, unit), self._row(kind, unit), self._lead_in(kind, unit)):
            if found:
                return found
        if self.populations[kind] == 1 and (kind != SEGMENT or self.doc.of(kind, self.doc.units[0].start,
                                                                             self.doc.units[0].end)):
            everywhere = self.doc.values(kind, 0, len(self.text))   # a segment only when the opening names it
            if everywhere is not None:       # None: the one name is left out ("Excluding KR, ...")
                return everywhere
        return ANY

    def _together(self, kind: str, unit: _Unit, clause: _Clause) -> Optional[Together]:
        """Together(the names of `kind` of the nearest list or table before the unit) when the
        unit, up to the clause, says they, these, together or combined and that list names two or
        more; ranked when the list's lead-in ranks it ("the top 3 brands")."""
        if kind == SEGMENT or not _TOGETHER.search(self.text, unit.start, clause.end) or unit.kind != "sentence":
            return None
        lines = [k for k in self.blocks if k < unit.line]
        if not lines:
            return None
        block, lead_in = self.blocks[max(lines)]
        members: set = set()
        for item in self.doc.units:
            if item.kind in ("bullet", "row") and self.blocks.get(item.line, (None,))[0] == block:
                found = self.doc.values(kind, item.start, item.end)
                if found:
                    members.add(found)
        if len(members) < 2:
            return None
        ranked = lead_in is not None and bool(_RANKED_PHRASE.search(self.slotted.lines[lead_in].text))
        return Together(frozenset(members), ranked)

    def resolve_period(self, at: int) -> Any:
        """The source period of the slot (or clause) at `at` (6.3): its own clause (a movement's
        end and a comparison's side are clauses of their own); "this period" or "the latest month";
        a back reference; a relative period (unknown); the sentence's earlier clauses; the line
        lead, table row or column, block lead-in; the answer's single period; for an aggregate
        clause the opening window."""
        u, unit, c, clause = self.doc.locate(at)
        own = self._own(WHEN, unit, c, at)
        if own is not None:
            return own
        named = self._named_period(clause)
        if named is not None:
            return named
        back = self._back_reference(WHEN, u, unit, c)
        if back is not None:
            return back
        if any(t.search(self.text, clause.start, clause.end) for t in _RELATIVE_PERIOD):
            return ANY
        carried = self._carry(WHEN, unit, c)
        if carried is not None:
            return carried
        column = self._header(WHEN, unit, c) if unit.kind == "row" else None
        for found in (self._lead(WHEN, unit), self._row(WHEN, unit), column, self._lead_in(WHEN, unit)):
            if found:
                return found
        periods = {(m.values, m.window) for m in self.doc.mentions if m.kind == WHEN}
        if len(periods) == 1:
            ((months, window),) = periods
            if not window:
                return frozenset({Period(months, False)})
        if self.opening is not None and _AGGREGATE_PERIOD.search(self.text, clause.start, clause.end):
            return frozenset({Period(self.opening, True)})
        return ANY

    def _named_period(self, clause: _Clause) -> Optional[frozenset]:
        """"this period" or "the same period" (the opening window), "the latest month" or "the
        first month" (that month of the opening window)."""
        window = self.opening
        if window is None:
            return None
        if _THIS_PERIOD.search(self.text, clause.start, clause.end):
            return frozenset({Period(window, True)})
        ordered = sorted(window, key=lambda ym: (ym[0] or 0, ym[1]))
        if len(ordered) > 1 and _LATEST_MONTH.search(self.text, clause.start, clause.end):
            return frozenset({Period(frozenset({ordered[-1]}), False)})
        if len(ordered) > 1 and _FIRST_MONTH.search(self.text, clause.start, clause.end):
            return frozenset({Period(frozenset({ordered[0]}), False)})
        return None

    def measure(self, at: int, end_at: int, share_target: Optional[Measure] = None) -> Measure:
        """The source measure of the slot at [at, end_at) (6.4): a phrase right after it, the share
        it is, its clause's; a qualifier-only clause ("and {F4} on out-of-formulary drugs") the
        base of the nearest earlier clause with one; the previous clause's when that has no slot
        or one of the same family; then the line lead, the row's first cell, the column's
        header, the block lead-in. Any axis still unset is unknown."""
        u, unit, c, clause = self.doc.locate(at)
        found = _measure_at(self.doc, clause, at, end_at, share_target)
        if found.base is None and found.share is None and _phrases_scope_only(self.doc, clause):
            base = _earlier_base(self.doc, unit, c, self.slotted.slot(self.text[at + 1:end_at - 1]))
            if base:
                found = _merge(found, Measure(base))
        if found.base is None and found.share is None and c > 0:
            previous = unit.clauses[c - 1]
            if clause.parent is not None and previous.parent != clause.parent:
                previous = unit.clauses[clause.parent]   # a bracket's first clause: the clause it opens in
            own = self.slotted.slot(self.text[at + 1:end_at - 1]) if end_at > at else None
            slots = self.doc.tokens_in(previous.start, previous.end)
            if not slots or (own and any(self.slotted.slot(i).family == own.family for i, _s, _e in slots)):
                found = _merge(found, _clause_measure(self.doc, previous))
        if found.base is None and found.share is None:
            for fallback in (self._lead_measure(unit), self._row_measure(unit),
                             self._header(MEASURE, unit, c) if unit.kind == "row" else None,
                             self._lead_in(MEASURE, unit)):
                if fallback and fallback.base:
                    found = _merge(found, fallback)
                    break
        return found

    def _row_measure(self, unit: _Unit) -> Optional[Measure]:
        """A table row whose first cell names a measure ("| Compliance | 97.35% |"): that measure."""
        if unit.kind != "row" or not unit.clauses:
            return None
        first = unit.clauses[0]
        found = _clause_measure(self.doc, first)
        return found if found.base else None

    def _lead_measure(self, unit: _Unit) -> Optional[Measure]:
        """A line lead that names a measure ("Out-of-formulary cost: {F2}"): that measure."""
        line_text = self.slotted.lines[unit.line].text
        lead = _LEAD.match(line_text)
        if not lead or len(lead.group("lead").split()) > MAX_LEAD_WORDS or "{F" in lead.group("lead"):
            return None
        start = self.line_starts[unit.line]
        phrases = _phrases(self.text, start + lead.start("lead"), start + lead.end("lead"))
        if not phrases:
            return None
        best = _most_specific(phrases)
        return Measure(best.base, best.scope)

    @staticmethod
    def _wholes(sources: dict[str, Source]) -> dict[str, Source]:
        """Each figure of no segment whose measure the answer also gives for a segment is the
        whole's (WHOLE): "formulary compliance was 84.10%" beside "oncology compliance was 70.00%"."""
        segmented = [s.measure for s in sources.values() if _specific(s.segment) and s.measure.base]
        out = {}
        for slot_id, source in sources.items():
            if source.segment == ANY and source.measure.base and any(
                    m.base == source.measure.base and not _measure_conflict(m, source.measure) for m in segmented):
                source = source._replace(segment=WHOLE)
            out[slot_id] = source
        return out

    # ---- the whole answer ----
    def reading(self) -> AnswerReading:
        sources: dict[str, Source] = {}
        figures = [(slot_id, start, end) for slot_id, start, end in self.doc.tokens
                   if self.slotted.slot(slot_id).kind != PERIOD]
        measures = {slot_id: self.measure(start, end) for slot_id, start, end in figures}
        for slot_id, start, end in figures:
            share = _SHARE_SLOT.match(self.text, end)
            if share:                            # "{F12} of {F3}": a share of F3's measure
                measures[slot_id] = self.measure(start, end, measures.get(share.group(1)))
            u, unit, c, _clause = self.doc.locate(start)
            sources[slot_id] = Source(self.resolve(HOSPITAL, start), self.resolve(ITEM, start),
                                      self.resolve(SEGMENT, start), self.resolve_period(start), measures[slot_id],
                                      self.blocks.get(unit.line, (-1, None))[0], u,
                                      _total_marker(self.doc, unit, c, start))
        sources = self._wholes(sources)
        statements = []
        for u, unit in enumerate(self.doc.units):
            for clause in unit.clauses:
                sets = _sets(self.text[clause.start:clause.end])
                if not sets:
                    continue
                attrs = {kind: self.resolve(kind, clause.start) for kind in NAMED}
                attrs[WHEN] = self.resolve_period(clause.start)
                slots = tuple(i for i, _s, _e in self.doc.tokens_in(clause.start, clause.end))
                span = _movement_span(self.doc, unit, clause) if clause.role == "move0" else None
                if span is not None:             # "fell from {F1} in {P1} to {F2} in {P2}": over both months
                    end = _movement_end(unit, clause)
                    attrs[WHEN] = frozenset({Period(span, True)})
                    slots += tuple(i for i, _s, _e in self.doc.tokens_in(end.start, end.end))
                measure = _clause_measure(self.doc, clause)
                if measure.base is None:         # of the figure it states, else as a slot there would be
                    figure = next((i for i in slots if i in sources), None)
                    measure = sources[figure].measure if figure else self.measure(clause.start, clause.start)
                statements.append(Statement(frozenset(sets), attrs, measure, slots, u,
                                            self.text[clause.start:clause.end]))
        plain = "\n".join(line.plain for line in self.slotted.lines)
        bounds = frozenset((" ".join(m.group(1).lower().split()), m.group(2)[1:-1]) for m in BOUND.finditer(self.text))
        return AnswerReading(self.slotted, sources, self.populations, tuple(statements), self.opening, plain, bounds,
                             self.item_keys)


_SHARE_SLOT = re.compile(r"\s+of\s+(?:its\s+|the\s+|their\s+)?\{(F\d+)\}")
_BOUND_WORDS = (r"over|under|above|below|more\s+than|less\s+than|at\s+least|at\s+most|up\s+to|exceeding|beyond"
                r"|just\s+over|just\s+under|(?:north|south)\s+of|well\s+(?:over|under|above|below)|greater\s+than"
                r"|no\s+(?:more|less)\s+than")
BOUND = re.compile(r"(?<![A-Za-z])(" + _BOUND_WORDS + r")\s+(\{F\d+\})", re.I)


_RANKED_LIST = {"high": re.compile(_W + r"top\s+\{N\d+\}", re.I), "low": re.compile(_W + r"bottom\s+\{N\d+\}", re.I)}


def _sets(text: str) -> set[str]:
    """The direction, comparative, rank and multiple sets an answer clause states. Its "top
    {N1} brands" states a rank (of the items its list gives); a reply's is only a label."""
    out = {name for name, pattern in _RANKED_LIST.items() if pattern.search(text)}
    for name, terms in _DIRECTION_SETS.items():
        if any(t.search(text) for t in terms):
            out.add(name)
    for name, terms in _COMPARATIVES.items():
        if any(t.search(text) for t in terms):
            out.add(name)
    cleaned = _NOT_RANK.sub(" ", text)
    for name, terms in _RANK_SETS.items():
        if any(t.search(cleaned) for t in terms):
            out.add(name)
    for m in voice_slots.MULTIPLE_WORDS.finditer(text):
        out.add("x:" + sorted(_forms(m.group(0)))[0])
    return out


# ---------------------------------------------------------------------------------------------
# Reading the reply
# ---------------------------------------------------------------------------------------------

class Said(NamedTuple):
    """What one slot use of the reply is said with, as a listener hears it: each named kind and
    the period (None: nothing said; a frozenset; GROUP; Other), where the period comes from
    ("own", "aggregate", "leadin"), the Measure, whether the slot carries a total marker, and its
    sentence, clause and position."""
    id: str
    start: int
    hospital: Any
    item: Any
    segment: Any
    period: Any
    period_from: Optional[str]
    measure: Measure
    total_marker: bool
    sentence: int
    clause: int


class ReplyReading(NamedTuple):
    uses: tuple[Said, ...]
    doc: Any
    sentence_names: dict


def read_reply(text: str, answer: AnswerReading) -> ReplyReading:
    """Each slot use of a parsed reply's `text`, as a listener hears it (6.5)."""
    doc = _Doc(text, answer.slotted, answer.item_keys)
    reader = _ReplyReader(doc, answer)
    return ReplyReading(tuple(reader.said(slot_id, start, end) for slot_id, start, end in doc.tokens), doc,
                        reader.sentence_names)


class _ReplyReader:
    def __init__(self, doc: _Doc, answer: AnswerReading) -> None:
        self.doc = doc
        self.answer = answer
        self.sentence_names = {u: {kind: bool(doc.of(kind, unit.start, unit.end)) for kind in NAMED}
                               for u, unit in enumerate(doc.units)}

    def _named(self, kind: str, unit: _Unit, c: int, at: int) -> Any:
        """What the slot (or clause) at `at` is said of, of `kind`, as a listener hears it: the
        first that applies of (1) its own clause; (2) a back reference; (3) a movement's second
        end or a comparison's second side, the first's; (4) a run of slots after a sentence part
        that names as many, in order; (5) the nearest earlier clause of the sentence that names
        one (a total, only a part that holds no slot of its own). Several names with no order
        that ties one to the slot are Several: a listener cannot tell which is its own."""
        clause = unit.clauses[c]
        text = self.doc.text
        # 1. own clause: a coordinated list paired in order, one name, or several read in order
        paired = _paired(self.doc, kind, unit, at)
        if paired is not None:
            return paired.value if paired.in_order else Several(paired.value)
        holder = clause
        if not self.doc.of(kind, clause.start, clause.end) and clause.parent is not None:
            holder = unit.clauses[clause.parent]
        mentions = self.doc.of(kind, holder.start, holder.end)
        if mentions:
            return self._among(mentions, holder, at)
        group = _EXPLICIT_GROUP.get(kind)
        if _names_group(text, kind, clause, at):
            return GROUP
        if self._ranked(kind, clause.start, clause.end):
            return RANKED
        # 2. back references
        body = text[clause.start:clause.end]
        other = _OTHER_REF.get(kind)
        if (other and other.search(body)) or (kind in (HOSPITAL, ITEM) and _REST.search(body)):
            nearest = self._nearest(kind, clause.start)
            return Other(_values(nearest)) if nearest else None
        fl = _FORMER_LATTER.search(body)
        if fl:
            last_two = self._last_two(kind, clause.start)
            if last_two:
                return last_two[0] if fl.group(1).lower() == "former" else last_two[1]
        own_ref = _BACK_REFERENCE.get(kind)
        nearest = None
        if _RELATIVE.search(body):
            nearest = self._nearest(kind, clause.start, unit.start)
        elif (own_ref and own_ref.search(body)) or _PRONOUN.search(body) or (
                c == 0 and ((own_ref and own_ref.search(text[unit.start:unit.end])) or _PRONOUN.search(
                    text[unit.start:unit.end]))):
            nearest = self._nearest(kind, clause.start)
        if nearest is not None:
            if isinstance(nearest, Several):
                return self._run(kind, unit, c, at) or nearest   # "their spend was {F2} and {F4}"
            return nearest
        # 3. a movement's second end or a comparison's second side
        if clause.role in ("move1", "side1"):
            first = next((x for x in unit.clauses if x.group == clause.group and x.role in ("move0", "side0")), None)
            if first is not None:
                values = self.doc.values(kind, first.start, first.end)
                if values:
                    return values
        # 4. a run of slots after the names, read in order
        run = self._run(kind, unit, c, at)
        if run is not None:
            return run
        # 5. carried by recency within the sentence; a total from its lead-in only ("..., and the
        # total margin missed was {F11}" is the whole, never the last brand's)
        total = bool(_TOTAL_MARKER.search(text, clause.start, clause.end)) or \
            _clause_measure(self.doc, clause).scope == "all"
        for earlier in reversed(unit.clauses[:c]):
            if total and any(i.startswith(FIGURE) for i, _s, _e in self.doc.tokens_in(earlier.start, earlier.end)):
                continue
            found = self.doc.of(kind, earlier.start, earlier.end)
            if found:
                return self._among(found, earlier, None)
            if kind != SEGMENT and _refers(text[earlier.start:earlier.end], kind) and not _OTHER_REF.get(
                    kind, _REST).search(text, earlier.start, earlier.end):
                nearest = self._nearest(kind, earlier.start)   # "and it also had ..., at {F3}"
                if nearest is not None:
                    return nearest
            if group and group.search(text, earlier.start, earlier.end):
                return GROUP
            if self._ranked(kind, earlier.start, earlier.end):
                return RANKED
        return None

    def _ranked(self, kind: str, start: int, end: int) -> bool:
        return _ranked_list(self.answer.slotted, self.doc.text, kind, start, end)

    def _among(self, mentions: list[_Mention], clause: _Clause, at: Optional[int]) -> Any:
        """The value a clause's names give the slot at `at` (None: the clause itself): one name's;
        with several, the k-th for the k-th of as many slots, else the nearest before the slot,
        else Several."""
        distinct: list[frozenset] = []
        for m in mentions:
            if m.values not in distinct:
                distinct.append(m.values)
        if len(distinct) == 1:
            return distinct[0]
        figures = [s for i, s, _e in self.doc.tokens_in(clause.start, clause.end) if i.startswith(FIGURE)]
        if at in figures and len(figures) == len(distinct):
            return distinct[figures.index(at)]
        before = [m for m in mentions if at is not None and m.end <= at]
        return before[-1].values if before else Several(frozenset().union(*distinct))

    def _run(self, kind: str, unit: _Unit, c: int, at: int) -> Optional[frozenset]:
        """The slot at `at` in a run of clauses that each hold a slot and name no `kind` ("..., while
        out-of-formulary spend was {F4} and {F6} respectively"; "on compliance, {F3} against
        {F1}"): the k-th name of the sentence before the run for its k-th slot, when the two
        counts match. None otherwise."""
        clauses = unit.clauses

        def bare(x: _Clause) -> bool:
            return (any(i.startswith(FIGURE) for i, _s, _e in self.doc.tokens_in(x.start, x.end))
                    and not self.doc.of(kind, x.start, x.end))

        if not bare(clauses[c]):
            return None
        low, high = c, c
        while low > 0 and bare(clauses[low - 1]):
            low -= 1
        while high + 1 < len(clauses) and bare(clauses[high + 1]):
            high += 1
        slots = [s for i, s, _e in self.doc.tokens_in(clauses[low].start, clauses[high].end) if i.startswith(FIGURE)]
        if at not in slots or len(slots) < 2:
            return None
        names: list[frozenset] = []
        for m in self.doc.of(kind, unit.start, clauses[low].start):
            if m.values not in names:
                names.append(m.values)
        return names[slots.index(at)] if len(names) == len(slots) else None

    def _nearest(self, kind: str, before: int, since: int = 0) -> Any:
        """The mention of `kind` between `since` and `before` that a reference ("it", "its",
        "which", "this hospital") points to, as a listener hears it: the nearest, passing over one
        on a comparison's second side ("ahead of HCG Ranchi", "than HCG Ongole's", "compared with
        {F2} at HCG Ongole"), so the reference falls back to the subject; a coordinated pair is
        Several."""
        found = [m for m in self.doc.mentions if m.kind == kind and since <= m.start and m.end <= before
                 and not self._second_side(m)]
        if not found:
            return None
        last = found[-1]
        for k, s, e, values in _coordinated(self.doc, since, before):
            if k == kind and s <= last.start < e:
                return Several(frozenset().union(*values))
        return last.values

    def _second_side(self, mention: _Mention) -> bool:
        _u, unit, _c, clause = self.doc.locate(mention.start)
        return clause.role == "side1" or bool(_SECOND_SIDE.search(self.doc.text, clause.start, mention.start))

    def _last_two(self, kind: str, before: int) -> Optional[tuple[frozenset, frozenset]]:
        """The last two different names of `kind` before `before`, in order: what "the former" and
        "the latter" point to."""
        distinct: list[frozenset] = []
        for m in reversed([m for m in self.doc.mentions if m.kind == kind and m.end <= before]):
            if m.values not in distinct:
                distinct.append(m.values)
            if len(distinct) == 2:
                return distinct[1], distinct[0]
        return None

    def _period(self, unit: _Unit, c: int, at: Optional[int] = None) -> tuple[Any, Optional[str]]:
        """The period the slot (or clause) is said with and where it comes from: its own clause
        (a coordinated list of periods read in order; "this period"; "the latest month"), a total
        or average part's window ("aggregate"), else the sentence's lead-in ("leadin"). A
        movement's end and a comparison's side take only their own."""
        clause = unit.clauses[c]
        text = self.doc.text
        paired = _paired(self.doc, WHEN, unit, at) if at is not None else None
        if paired is not None:
            return (paired.value if paired.in_order else Several(paired.value)), "own"
        own = self.doc.values(WHEN, clause.start, clause.end)
        if own is None and clause.parent is not None:
            parent = unit.clauses[clause.parent]
            own = self.doc.values(WHEN, parent.start, parent.end)
        if own is not None:
            return own, "own"
        window = self.answer.opening_window
        if _THIS_PERIOD.search(text, clause.start, clause.end) and window:
            return frozenset({Period(window, True)}), "own"
        if window and len(window) > 1:
            ordered = sorted(window, key=lambda ym: (ym[0] or 0, ym[1]))
            if _LATEST_MONTH.search(text, clause.start, clause.end):
                return frozenset({Period(frozenset({ordered[-1]}), False)}), "own"
            if _FIRST_MONTH.search(text, clause.start, clause.end):
                return frozenset({Period(frozenset({ordered[0]}), False)}), "own"
        if clause.role is not None:
            return None, None                # a movement's end or a comparison's side: only its own
        if _TOTAL_MARKER.search(text, clause.start, clause.end):
            windows = [m for m in self.doc.of(WHEN, unit.start, unit.end) if m.window]
            return (frozenset({Period(windows[0].values, True)}), "aggregate") if windows else (None, None)
        for earlier in reversed(unit.clauses[:c]):
            if earlier.role is not None:
                continue
            values = self.doc.values(WHEN, earlier.start, earlier.end)
            if values:
                aggregate = _TOTAL_MARKER.search(text, earlier.start, earlier.end)
                return values, "aggregate" if aggregate else "leadin"
        return None, None

    def _measure(self, unit: _Unit, c: int, at: int, end_at: int) -> Measure:
        """The measure the reply says the slot at [at, end_at) with (6.5): its clause's, a share of
        another slot's source measure ("{F12} of {F3}"); a second end or side takes the first's;
        a qualifier-only clause the base of the nearest earlier clause with one."""
        clause = unit.clauses[c]
        share = _SHARE_SLOT.match(self.doc.text, end_at) if end_at > at else None
        target = self.answer.sources.get(share.group(1)) if share else None
        found = _measure_at(self.doc, clause, at, end_at, target.measure if target else None)
        if found.base is not None or found.share is not None:
            return found
        if clause.role in ("move1", "side1"):
            first = next((x for x in unit.clauses if x.group == clause.group and x.role in ("move0", "side0")), None)
            if first is not None:
                return _merge(found, _clause_measure(self.doc, first))
        if _phrases_scope_only(self.doc, clause):
            base = _earlier_base(self.doc, unit, c, self.answer.slotted.slot(self.doc.text[at + 1:end_at - 1]))
            if base:
                return _merge(found, Measure(base))
        if c > 0 and _BARE.fullmatch(self.doc.text, clause.start, clause.end):
            previous = unit.clauses[c - 1]       # "the highest formulary compliance, at {F3}"
            if not any(i.startswith(FIGURE) for i, _s, _e in self.doc.tokens_in(previous.start, previous.end)):
                return _merge(found, _clause_measure(self.doc, previous))
        return found

    def said(self, slot_id: str, start: int, end: int) -> Said:
        u, unit, c, clause = self.doc.locate(start)
        period, how = self._period(unit, c, start)
        if clause.role == "move1" and how == "leadin":
            period, how = None, None
        body = self.doc.text[clause.start:clause.end]
        if how == "leadin" and (_WITHIN.search(body) or _sets(body) & set(_RANK_SETS)):
            how = "within"
        values = {kind: self._named(kind, unit, c, start) for kind in NAMED}
        return Said(slot_id, start, values[HOSPITAL], values[ITEM], values[SEGMENT], period, how,
                    self._measure(unit, c, start, end), _total_marker(self.doc, unit, c, clause.end), u, c)


def _total_marker(doc: _Doc, unit: _Unit, c: int, until: int) -> bool:
    """True when a total or overall word (_TOTAL_MARKER) is in clause `c` before `until`, or in an
    earlier clause of the unit that holds no figure. The reply reads its slot's whole clause; the
    answer only the words before its slot, so "{F1} of the total" does not make {F1} a total."""
    clause = unit.clauses[c]
    return any(_TOTAL_MARKER.search(doc.text, x.start, until if x is clause else x.end) for x in unit.clauses[:c + 1]
               if x is clause or not any(i.startswith(FIGURE) for i, _s, _e in doc.tokens_in(x.start, x.end)))


def _names_group(text: str, kind: str, clause: _Clause, at: int) -> bool:
    """True when `clause` names the whole group of `kind` ("the network", "all hospitals") for the
    slot at `at` (or for the clause itself, when no slot starts there). A group named only right
    after the slot and "of" is its share's base, not its subject ("{F5} of the network's drug
    cost": F5 is the listed hospitals' share). Read alike in the answer and the reply."""
    group = _EXPLICIT_GROUP.get(kind)
    if group is None:
        return False
    slot = _TOKEN_NEXT.match(text, at)
    return any(slot is None or not _SHARE_BASE.fullmatch(text, slot.end(), m.start())
               for m in group.finditer(text, clause.start, clause.end))


# What stands between a share and its base ("{F5} of the network's ...").
_SHARE_BASE = re.compile(r"\s+of\s+", re.I)


def _earlier_base(doc: _Doc, unit: _Unit, c: int, slot: Optional[voice_slots.Slot]) -> Optional[str]:
    """The base of the nearest earlier clause of the unit that has one and holds no figure of
    another family than `slot`'s ("..., with {F2} spent on formulary drugs, and {F4} on
    out-of-formulary drugs": spend; never the compliance percent's base for an amount)."""
    for earlier in reversed(unit.clauses[:c]):
        found = _clause_measure(doc, earlier)
        if not found.base:
            continue
        families = {doc.slotted.slot(i).family for i, _s, _e in doc.tokens_in(earlier.start, earlier.end)
                    if i.startswith(FIGURE) and doc.slotted.slot(i) is not None}
        if slot is None or not families or slot.family in families:
            return found.base
    return None


# A part of a reply that is only a slot ("..., at {F3}."): it completes the part before it.
_BARE = re.compile(r"\W*(?:(?:at|of|with|was|is|to|by|reaching|standing\s+at)\s+)?\{F\d+\}\W*", re.I)


def _phrases_scope_only(doc: _Doc, clause: _Clause) -> bool:
    """True for a clause that names a scope but no base ("and {F4} on out-of-formulary drugs")."""
    body = doc.text[clause.start:clause.end]
    return bool(_OOF.search(body) or _FORMULARY.search(body)) and not _phrases(doc.text, clause.start, clause.end)


# ---------------------------------------------------------------------------------------------
# Compatibility
# ---------------------------------------------------------------------------------------------

def _items_meet(a: tuple, b: tuple) -> bool:
    if a[0] == "key" or b[0] == "key":
        return a == b
    if a[0] != b[0] and a[0].split()[0] != b[0].split()[0]:
        return False
    return not a[1] or not b[1] or a[1] == b[1]


def _meet(kind: str, said: frozenset, source: frozenset) -> bool:
    if kind == ITEM:
        return any(_items_meet(a, b) for a in said for b in source)
    return bool(said & source)


def _months_meet(a: frozenset, b: frozenset) -> bool:
    return any(ma == mb and (ya is None or yb is None or ya == yb) for ya, ma in a for yb, mb in b)


def _period_conflict(said: Any, how: Optional[str], source: Any) -> bool:
    if isinstance(said, Several):
        return isinstance(source, frozenset)
    if not isinstance(said, frozenset) or not isinstance(source, frozenset):
        return False
    return not any(_period_fits(s, how, c) for s in said for c in source)


def _period_fits(said: Period, how: Optional[str], source: Period) -> bool:
    """True when a period said fits a source period: they share a month; one month is never a
    window's figure; a window said in the slot's own part, as a total's or as the sentence's
    lead-in is never one month's (only a part that says an extreme or an end within it,
    "within", may be); two windows of more than one month are the same months ("the last 3
    months" is not "the last 6 months")."""
    if not _months_meet(said.months, source.months):
        return False
    if how == "span":                        # a movement's months: all inside the stated period
        return _within(said.months, source.months)
    if how == "within":                      # an extreme or an end inside a window, or the other way
        return _within(said.months, source.months) or _within(source.months, said.months)
    one_said, one_source = len(said.months) == 1 and not said.window, len(source.months) == 1
    if one_said and len(source.months) > 1:
        return False
    if said.window and len(said.months) > 1 and how in ("own", "aggregate", "leadin") and one_source:
        return False
    if len(said.months) > 1 and len(source.months) > 1:
        return _within(said.months, source.months) and _within(source.months, said.months)
    return True


def _within(a: frozenset, b: frozenset) -> bool:
    """True when every month of `a` is one of `b` (a month with no year matches any year)."""
    return all(_months_meet(frozenset({month}), b) for month in a)


def _measure_conflict(said: Measure, source: Measure) -> bool:
    """True when two measures differ on an axis both know (base, scope, aggregate), or one is a
    share and the other a known measure that is none, or they are shares of different measures."""
    for a, b in ((said.base, source.base), (said.scope, source.scope)):
        if a and b and a != b:
            return True
    if _aggregates_conflict(said.aggregate, source.aggregate):
        return True
    if said.share is not None and source.share is not None:
        (b1, s1), (b2, s2) = said.share, source.share
        return bool((b1 and b2 and b1 != b2) or (s1 and s2 and s1 != s2))
    if (said.share is None) != (source.share is None):
        return bool((said.share or said.base) and (source.share or source.base))
    return False


def _aggregates_conflict(a: Optional[str], b: Optional[str]) -> bool:
    """Two known aggregates that differ, except an average and a rate: an average a month is a
    monthly rate."""
    if not a or not b or a == b:
        return False
    return not ({a, b} & {"average"} and (a.startswith("rate:") or b.startswith("rate:")))


def _specific(value: Any) -> bool:
    return isinstance(value, frozenset) and len(value) > 0


# ---------------------------------------------------------------------------------------------
# 7.1 Attribution
# ---------------------------------------------------------------------------------------------

def question_hospitals(question: str) -> frozenset[str]:
    """The plant codes of the hospitals a question names."""
    return frozenset(code for _s, _e, codes in hospitals.named(question or "") for code in codes)


def mismatched(reply: ReplyReading, answer: AnswerReading, asked: frozenset[str] = frozenset()) -> list[str]:
    """Each slot use put with a hospital, item, segment, period, measure or total the answer does
    not give it (empty when none): the listener would hear it of the wrong subject. When the
    answer names no hospital and no group of them, its figures are the hospital the question
    asks about (`asked`, its plant codes), and a hospital the reply names that neither names is
    a conflict."""
    out = []
    doc = reply.doc
    for s, e in doc.code_conflicts:
        out.append(doc.text[s:e])
    nameless = answer.populations[HOSPITAL] == 0 and not _EXPLICIT_GROUP[HOSPITAL].search(answer.plain)
    for said in reply.uses:
        slot = answer.slotted.slot(said.id)
        source = answer.sources.get(said.id)
        if source is None or slot.kind == PERIOD:
            continue
        if slot.kind == RANK and slot.family != "ordinal":
            continue
        if nameless:
            if asked:
                source = source._replace(hospital=asked)
            elif _specific(said.hospital) or isinstance(said.hospital, Several):
                out.append("{" + said.id + "}")      # a hospital neither the question nor the answer names
                continue
        kinds = (HOSPITAL, ITEM) if slot.kind == RANK else NAMED
        if _attribution_conflict(said, source, kinds, slot.kind == FIGURE, answer, reply):
            out.append("{" + said.id + "}")
    return out


def _named_conflict(kind: str, s: Any, c: Any, said: Said, answer: AnswerReading, reply: ReplyReading) -> bool:
    """True when what a slot is said with of `kind` (s) conflicts with its source (c): another
    name; one name for a group's figure; a group for one name's; a member, everyone or a bare
    total for a listed group's (Together); "the top {N1} brands" for one name's; several names
    with nothing to tell them apart; "the other" for the one name it is."""
    if isinstance(s, Other):
        return isinstance(c, frozenset) and c == s.value
    if isinstance(c, Other):                 # everyone but the one the answer leaves out
        return s in (GROUP, RANKED) or (_specific(_values(s)) and _meet(kind, _values(s), c.value))
    if isinstance(c, Together):
        if s == RANKED:
            return False
        if s is None:
            names = reply.sentence_names.get(said.sentence, {})
            return c.ranked and bool(said.total_marker or any(names.get(k) for k in (HOSPITAL, ITEM) if k != kind))
        if s == GROUP:
            return c.ranked
        named = _values(s)
        return not all(_meet(kind, member, named) for member in c.members)   # said of all of them only
    if isinstance(s, Several):
        return _specific(c) or c in (GROUP, RANKED)   # heard with several names: the listener cannot tell
    if c == RANKED:                          # the answer's "the top 5 brands missed {F3}"
        if s is None:
            names = reply.sentence_names.get(said.sentence, {})
            return bool(said.total_marker or any(names.get(k) for k in (HOSPITAL, ITEM) if k != kind))
        return s != RANKED
    if s == RANKED:
        return _specific(c) or c == GROUP
    if _specific(s) and c == GROUP:
        return True
    if s == GROUP and _specific(c):
        return True
    return _specific(s) and _specific(c) and not _meet(kind, s, c)


def _attribution_conflict(said: Said, source: Source, kinds: tuple[str, ...], figure: bool,
                          answer: AnswerReading, reply: ReplyReading) -> bool:
    for kind in kinds:
        if _named_conflict(kind, getattr(said, kind), getattr(source, kind), said, answer, reply):
            return True
    if not figure:
        return False
    if _period_conflict(said.period, said.period_from, source.period):
        return True
    if _measure_conflict(said.measure, source.measure):
        return True
    names = reply.sentence_names.get(said.sentence, {})
    if (_specific(source.item) and answer.populations[ITEM] >= 2 and said.item is None
            and (names.get(HOSPITAL) or said.total_marker)):
        return True
    if (_specific(source.hospital) and answer.populations[HOSPITAL] >= 2 and said.hospital is None
            and said.total_marker):
        return True
    if (_specific(source.segment) and len(source.segment) == 1 and source.segment != WHOLE and said.segment is None
            and (answer.populations[SEGMENT] >= 2 or any(
                other.segment == WHOLE and other.measure.base == source.measure.base
                for other in answer.sources.values()))):
        return True                          # one segment's figure ("oncology compliance") said as the whole
    if (isinstance(source.period, frozenset) and all(len(p.months) == 1 for p in source.period)
            and said.total_marker and said.period is None and said.measure.aggregate in ("total", "average")
            and source.measure.aggregate is None and source.measure.scope != "all" and not source.total_marker):
        return True                          # one month's figure said as a total the answer never calls it
    return False


# ---------------------------------------------------------------------------------------------
# 7.2 Direction and 7.3 rank
# ---------------------------------------------------------------------------------------------

def _comparable(a: str, b: str, answer: AnswerReading) -> bool:
    sa, sb = answer.slotted.slot(a), answer.slotted.slot(b)
    ma, mb = answer.sources[a].measure, answer.sources[b].measure
    if sa.family != sb.family or sa.family.startswith(("range", "unreadable")) or sa.value is None or sb.value is None:
        return False
    if _measure_conflict(ma, mb) or ma.aggregate != mb.aggregate:
        return False
    pa, pb = _one_period(answer.sources[a].period), _one_period(answer.sources[b].period)
    if pa is None or pb is None:
        return True
    return len(pa.months) == 1 and len(pb.months) == 1 or len(pa.months) == len(pb.months)


def _one_period(value: Any) -> Optional[Period]:
    if isinstance(value, frozenset) and len(value) == 1:
        (period,) = value
        return period
    return None


def _order(period: Period) -> tuple[int, int]:
    year, month = max(period.months, key=lambda ym: ((ym[0] or 0), ym[1]))
    return year or 0, month


def _disjoint_subjects(a: str, b: str, answer: AnswerReading) -> bool:
    for kind in (HOSPITAL, ITEM):
        ca, cb = getattr(answer.sources[a], kind), getattr(answer.sources[b], kind)
        if _specific(ca) and _specific(cb) and not _meet(kind, ca, cb):
            return True
    return False


def directions(reply: ReplyReading, answer: AnswerReading) -> list[str]:
    """The direction words of the reply that its slot values contradict, or that the answer
    never states for that subject when no slots prove them (empty when none)."""
    doc, out = reply.doc, []
    text = doc.text
    for u, unit in enumerate(doc.units):
        body = text[unit.start:unit.end]
        for name, terms in _DIRECTION_SETS.items():
            for term in terms:
                for m in term.search(body) and term.finditer(body) or ():
                    at = unit.start + m.start()
                    if not _direction_holds(name, at, unit, reply, answer):
                        out.append(m.group(0))
        for name, terms in _COMPARATIVES.items():
            for term in terms:
                for m in term.finditer(body):
                    at = unit.start + m.start()
                    after = text[unit.start + m.end():unit.end]
                    if re.match(r"\s+\{F\d+\}", after) and BOUND.match(text, at):
                        continue                 # a bound before a single slot: the claim check's
                    if not _comparative_holds(name, at, unit.start + m.end(), unit, reply, answer):
                        out.append(m.group(0))
        for a, b, at in _plain_movements(unit, reply):
            if not _plain_movement_holds(a, b, at, unit, reply, answer):
                out.append("{" + a + "} to {" + b + "}")
        for m in _PERIOD_RANGE.finditer(text, unit.start, unit.end):
            pa, pb = (answer.slotted.slot(m.group(k)) for k in (1, 2))
            if pa and pb and pa.months and pb.months and len(pa.months) == len(pb.months) == 1 and _order(
                    Period(pa.months, False)) > _order(Period(pb.months, False)):
                out.append(m.group(0))           # "from {P2} to {P1}": a range out of time order
    return out


_PERIOD_RANGE = re.compile(r"(?<![A-Za-z])from\s+\{(P\d+)\}\s+(?:to|through|till|until)\s+\{(P\d+)\}", re.I)


# A movement said with no direction word: "{Fa} ... and then {Fb}", "started at {Fa} and ended at
# {Fb}", "{Fa} at the start and {Fb} at the end" (and "went from {Fa} to {Fb}", read from the
# clauses' movement ends).
_PLAIN_MOVES = (
    re.compile(r"(?<![A-Za-z])(?:start|began|begin|open)\w*[^.;]*?\{(F\d+)\}[^.;]*?(?<![A-Za-z])(?:end|finish|clos)\w*"
               r"[^.;]*?\{(F\d+)\}", re.I),
    re.compile(r"\{(F\d+)\}[^.;]*?at\s+the\s+(?:start|beginning)[^.;]*?\{(F\d+)\}[^.;]*?at\s+the\s+end", re.I),
    re.compile(r"\{(F\d+)\}[^.;]*?(?<![A-Za-z])(?:then|later|afterwards|subsequently)(?![A-Za-z])[^.;]*?\{(F\d+)\}",
               re.I),
)


def _says_direction(text: str) -> bool:
    return any(t.search(text) for terms in (*_DIRECTION_SETS.values(), *_COMPARATIVES.values()) for t in terms)


def _plain_movements(unit: _Unit, reply: ReplyReading) -> list[tuple[str, str, int]]:
    """The movements a reply sentence says with no direction or comparative word, as (first slot,
    second slot, where): a "from {Fa} ... to {Fb}" movement whose ends and the part before them
    say no direction, and the _PLAIN_MOVES forms."""
    doc, out = reply.doc, []
    for k, clause in enumerate(unit.clauses):
        if clause.role != "move0":
            continue
        second = next((x for x in unit.clauses if x.group == clause.group and x.role == "move1"), None)
        a = [i for i, _s, _e in doc.tokens_in(clause.start, clause.end) if i.startswith(FIGURE)]
        b = [i for i, _s, _e in doc.tokens_in(second.start, second.end) if i.startswith(FIGURE)] if second else []
        begin = unit.clauses[k - 1].start if k > 0 else clause.start
        if a and b and not _says_direction(doc.text[begin:second.end]):
            out.append((a[0], b[0], clause.start))
    for pattern in _PLAIN_MOVES:
        for m in pattern.finditer(doc.text, unit.start, unit.end):
            if not _says_direction(m.group(0)):
                out.append((m.group(1), m.group(2), m.start()))
    return out


def _plain_movement_holds(a: str, b: str, at: int, unit: _Unit, reply: ReplyReading, answer: AnswerReading) -> bool:
    """A movement said with no direction word is heard as going from `a` to `b`: when the two are
    one figure of one subject at two known periods, those must be in time order; with a period
    unknown, the answer must state the way the values go. Two figures that are no movement (not
    comparable, of different subjects, of one period) pass."""
    if not _comparable(a, b, answer) or _disjoint_subjects(a, b, answer):
        return True
    pa, pb = _one_period(answer.sources[a].period), _one_period(answer.sources[b].period)
    if pa is not None and pb is not None:
        return pa.months == pb.months or _order(pa) < _order(pb)
    first, last = answer.slotted.slot(a).value, answer.slotted.slot(b).value
    if first == last:
        return True
    return _stated("rise" if last > first else "fall", at, unit, reply, answer, None)


def _clause_index(unit: _Unit, at: int) -> int:
    return next((c for c, cl in enumerate(unit.clauses) if cl.start <= at < cl.end), 0)


def _movement(unit: _Unit, c: int, reply: ReplyReading, answer: AnswerReading) -> Optional[tuple[str, str]]:
    """The two F slots of a movement the clause at `c` belongs to: ("from" end, "to" end). A
    clause with no slot right before a movement's first end is that movement's ("rose each month
    over {P2}, from {F1} ... to {F5}"); "to {F5}" takes the nearest earlier slot of the sentence
    that is comparable with it, never a figure of another measure."""
    doc = reply.doc
    text = doc.text
    clause = unit.clauses[c]
    if (clause.role is None and c + 1 < len(unit.clauses) and unit.clauses[c + 1].role == "move0"
            and not any(i.startswith(FIGURE) for i, _s, _e in doc.tokens_in(clause.start, clause.end))):
        clause = unit.clauses[c + 1]
    if clause.role in ("move0", "move1"):
        first = next((x for x in unit.clauses if x.group == clause.group and x.role == "move0"), None)
        second = next((x for x in unit.clauses if x.group == clause.group and x.role == "move1"), None)
        if first and second:
            a = [i for i, _s, _e in doc.tokens_in(first.start, first.end) if i.startswith(FIGURE)]
            b = [i for i, _s, _e in doc.tokens_in(second.start, second.end) if i.startswith(FIGURE)]
            if a and b:
                return a[0], b[0]
    body = text[clause.start:clause.end]
    up = re.search(r"\{(F\d+)\}.*?(?:up|down)\s+from\s+\{(F\d+)\}", text[unit.start:unit.end])
    if up:
        return up.group(2), up.group(1)
    to_from = re.search(r"to\s+\{(F\d+)\}.*?from\s+\{(F\d+)\}", body)
    if to_from:
        return to_from.group(2), to_from.group(1)
    to = re.search(r"to\s+\{(F\d+)\}", body)
    if to and c > 0:
        earlier = [i for i, _s, _e in doc.tokens_in(unit.start, unit.clauses[c - 1].end)
                   if i.startswith(FIGURE) and _comparable(i, to.group(1), answer)]
        if earlier:
            return earlier[-1], to.group(1)
    return None


def _to_end(unit: _Unit, c: int, reply: ReplyReading) -> Optional[str]:
    """The F slot a rise or fall ends at in its own clause ("rose to {F5}"), else None."""
    clause = unit.clauses[c]
    to = re.search(r"(?<![A-Za-z])(?:to|reach\w*)\s+\{(F\d+)\}", reply.doc.text[clause.start:clause.end], re.I)
    return to.group(1) if to else None


def _previous_contradicts(name: str, target: str, answer: AnswerReading) -> bool:
    """True when the answer gives the figure of `target`'s subject and measure for the month
    before `target`'s, and the two go the other way ("rose to {F5}" when the month before was
    higher)."""
    period = _one_period(answer.sources[target].period)
    if period is None or len(period.months) != 1:
        return False
    earlier = []
    for other in answer.sources:
        p = _one_period(answer.sources[other].period)
        if (other != target and p is not None and len(p.months) == 1 and _order(p) < _order(period)
                and _comparable(other, target, answer) and not _disjoint_subjects(other, target, answer)):
            earlier.append((_order(p), other))
    if not earlier:
        return False
    before = answer.slotted.slot(max(earlier)[1]).value
    value = answer.slotted.slot(target).value
    return value == before or (value > before) != (name == "rise")


def _direction_holds(name: str, at: int, unit: _Unit, reply: ReplyReading, answer: AnswerReading) -> bool:
    """A direction word (7.2): a rise or fall said of a movement is held by its two slots; one
    said with a change slot ("an increase of {F7}") by that slot's sign and the answer clause it
    comes from; else, and for improve and steady always, by an answer clause that states it for
    a compatible measure and subject (_stated), unless the slot it governs comes from a clause
    that states the other way."""
    c = _clause_index(unit, at)
    if name in _OPPOSITE:
        move = _movement(unit, c, reply, answer)
        if move is not None:
            return _movement_holds(name, *move, at, unit, reply, answer)
        end = _to_end(unit, c, reply)
        if end is not None and _previous_contradicts(name, end, answer):
            return False
        change = _CHANGE_SLOT.search(reply.doc.text, unit.clauses[c].start, unit.clauses[c].end)
        if change:
            slot = answer.slotted.slot(change.group(1)[1:-1])
            if _signed_against(name, slot):
                return False
            stated = _source_sets(slot.id, answer)
            if name in stated or _OPPOSITE[name] in stated:
                return name in stated
    if name == "improve":
        move = _movement(unit, c, reply, answer)
        if move is not None and _comparable(*move, answer) and answer.sources[move[0]].measure.base == "compliance" \
                and answer.slotted.slot(move[1]).value < answer.slotted.slot(move[0]).value:
            return False                     # compliance that went down did not improve
    governed = _governed(unit, c, reply)
    if governed is not None and _OPPOSITE.get(name) in _source_sets(governed, answer):
        return False
    return _stated(name, at, unit, reply, answer, governed)


def _movement_holds(name: str, a: str, b: str, at: int, unit: _Unit, reply: ReplyReading,
                    answer: AnswerReading) -> bool:
    """A rise or fall said of the movement from slot `a` to slot `b`: the two must be comparable
    figures of one subject at two periods in time order, and their values must go that way. With
    a period unknown, or both ends given the one window the answer's own movement spans ("fell
    from {F3} to {F4} over the same period": which end is first is only in its words), the answer
    must also state it (_stated)."""
    if not _comparable(a, b, answer) or _disjoint_subjects(a, b, answer):
        return False
    first, last = answer.slotted.slot(a).value, answer.slotted.slot(b).value
    if first == last or (last > first) != (name == "rise"):
        return False
    pa, pb = _one_period(answer.sources[a].period), _one_period(answer.sources[b].period)
    if pa is not None and pb is not None and not (pa.window and pa == pb):
        return pa.months != pb.months and _order(pa) < _order(pb)
    return _stated(name, at, unit, reply, answer, None)


def _signed_against(name: str, slot: voice_slots.Slot) -> bool:
    """True when a change slot's written sign runs against the direction said of it: "an
    increase of" a negative change, "a drop of" a change written with "+"."""
    if slot.value is None:
        return False
    return (name == "rise" and slot.value < 0) or (name == "fall" and slot.text.lstrip().startswith("+"))


def _source_sets(slot_id: str, answer: AnswerReading) -> frozenset[str]:
    """The direction, comparative and rank sets the answer clause a slot comes from states."""
    for statement in answer.statements:
        if slot_id in statement.slots:
            return statement.sets
    return frozenset()


def _governed(unit: _Unit, c: int, reply: ReplyReading) -> Optional[str]:
    """The F slot a word in clause `c` governs: in its own clause, else the next clause with one."""
    for clause in unit.clauses[c:]:
        found = [i for i, _s, _e in reply.doc.tokens_in(clause.start, clause.end) if i.startswith(FIGURE)]
        if found:
            return found[0]
    return None


def _stated(name: str, at: int, unit: _Unit, reply: ReplyReading, answer: AnswerReading,
            governed: Optional[str]) -> bool:
    """True when an answer clause states the set `name` for a compatible measure and subject."""
    c = _clause_index(unit, at)
    clause = unit.clauses[c]
    reader = _ReplyReader(reply.doc, answer)
    said_measure = _clause_measure(reply.doc, clause)
    if said_measure.base is None:
        said_measure = reader._measure(unit, c, clause.start, clause.start)
    if said_measure.base is None and governed:
        said_measure = answer.sources[governed].measure
    said = {kind: reader._named(kind, unit, c, clause.start) for kind in NAMED}
    said_period, how = reader._period(unit, c)
    span = _span_said(unit, c, reply)
    if span is not None:                     # "improved from {F1} in {P3} to {F5} in {P5}": June to August
        said_period, how = frozenset({Period(span, True)}), "span"
    elif _to_end(unit, c, reply) is not None and said_period is not None and how in ("own", "leadin"):
        how = "within"                       # "(in {P5},) rose to {F5} (in {P5})": the end of a rise the window states
    for statement in answer.statements:
        if name not in statement.sets:
            continue
        if said_measure.base and not statement.measure.base:
            continue                         # "a growing reliance on ...": of no measure, proves none
        if said_measure.base and statement.measure.base and _measure_conflict(
                Measure(said_measure.base, said_measure.scope), Measure(statement.measure.base, statement.measure.scope)):
            continue
        if any(_specific(said[k]) and _specific(statement.attrs[k]) and not _meet(k, said[k], statement.attrs[k])
               for k in NAMED):
            continue
        if _period_conflict(said_period, how, statement.attrs[WHEN]):
            continue
        return True
    return False


def _span_said(unit: _Unit, c: int, reply: ReplyReading) -> Optional[frozenset]:
    """The months from a movement's first end to its second, when the clause at `c` is one of its
    ends (or the part right before it) and each end says one month; else None."""
    clause = unit.clauses[c]
    if clause.role is None and c + 1 < len(unit.clauses) and unit.clauses[c + 1].role == "move0":
        clause = unit.clauses[c + 1]
    return _movement_span(reply.doc, unit, clause)


def _movement_end(unit: _Unit, clause: _Clause) -> Optional[_Clause]:
    """The second end ("to {F2} in {P2}") of the movement whose first end is `clause`."""
    return next((x for x in unit.clauses if x.group == clause.group and x.role == "move1"), None)


def _movement_span(doc: _Doc, unit: _Unit, clause: _Clause) -> Optional[frozenset]:
    """The months from a movement's first end to its second, when `clause` is one of its ends and
    each end says one month; else None. Read alike in the answer and the reply."""
    if clause.role not in ("move0", "move1"):
        return None
    ends = []
    for role in ("move0", "move1"):
        end = next((x for x in unit.clauses if x.group == clause.group and x.role == role), None)
        found = doc.values(WHEN, end.start, end.end) if end else None
        one = _one_period(found) if found else None
        if one is None or len(one.months) != 1:
            return None
        ends.append(next(iter(one.months)))
    (y1, m1), (y2, m2) = ends
    if y1 is None or y2 is None or (y1, m1) > (y2, m2):
        return frozenset(ends)
    months, (y, m) = [], (y1, m1)
    while (y, m) <= (y2, m2):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return frozenset(months)


def _comparative_holds(name: str, at: int, end: int, unit: _Unit, reply: ReplyReading,
                       answer: AnswerReading) -> bool:
    """A comparative ("higher", "less than", "above") at `at`-`end`: with two comparable F slots
    in one period (or both unknown) for its two sides, their values decide; else the answer must
    state it (_stated). The sides are read from where the comparison's second side starts: at a
    verb or a preposition itself ("exceeded", "trailing", "above", "more than"); after an
    adjective ("higher", _ADJECTIVE_COMPARATIVE), at the first _SECOND_SIDE word ("than",
    "compared to") after it, if any:
      - between the first and the second slot after the word ("higher at {Fa} than at {Fb}", "a
        higher rate of {Fa} compared to {Fb}"): {Fa} against {Fb};
      - before the first slot after it ("{Fa} was higher than {Fb}", "{Fa} exceeded {Fb}"): the
        nearest earlier slot of the same kind and measure against {Fb};
      - nowhere ("{Fa}, and even higher at {Fb}", "{Fa}, with non-oncology lower at {Fb}"): {Fb},
        the adjective's own subject, against the nearest earlier slot (live, 2026-11-30: these
        were read the other way round, true ones rejected and false ones said)."""
    text = reply.doc.text
    after = [(i, s) for i, s, _e in reply.doc.tokens_in(end, unit.end) if i.startswith(FIGURE)]
    if _ADJECTIVE_COMPARATIVE.fullmatch(text, at, end):
        side = _SECOND_SIDE.search(text, end, unit.end)
        side_at = side.start() if side else None
    else:
        side_at = at
    pair: Optional[tuple[str, str]] = None
    if after:
        earlier = [i for i, _s, _e in reply.doc.tokens_in(unit.start, at)
                   if i.startswith(FIGURE) and _comparable(i, after[0][0], answer)]
        if side_at is None and earlier:
            pair = (after[0][0], earlier[-1])
        elif side_at is not None and side_at < after[0][1] and earlier:
            pair = (earlier[-1], after[0][0])
        elif side_at is not None and len(after) > 1 and side_at < after[1][1] \
                and _comparable(after[0][0], after[1][0], answer):
            pair = (after[0][0], after[1][0])
    if pair is not None:
        subject, other = pair
        pa, pb = (_one_period(answer.sources[x].period) for x in pair)
        if (pa is None and pb is None) or (pa is not None and pb is not None and pa.months == pb.months):
            first, second = answer.slotted.slot(subject).value, answer.slotted.slot(other).value
            return first != second and (first > second) == (name == "more")
        if pa is not None and pb is not None:
            return False                     # two periods: a movement, said with its own words
    return _stated(name, at, unit, reply, answer, after[0][0] if after else None)


def ranks(reply: ReplyReading, answer: AnswerReading) -> list[str]:
    """The rank words of the reply ("highest", "top", "lowest") that the answer does not state of
    the same subject, or that the slot they govern contradicts (empty when none)."""
    doc, out = reply.doc, []
    text = doc.text
    for unit in doc.units:
        body = _NOT_RANK.sub(lambda m: " " * len(m.group(0)), text[unit.start:unit.end])
        for name, terms in _RANK_SETS.items():
            for term in terms:
                for m in term.finditer(body):
                    at = unit.start + m.start()
                    if not _rank_holds(name, at, unit, reply, answer):
                        out.append(m.group(0))
    return out


def repeated(reply: ReplyReading, answer: AnswerReading) -> list[str]:
    """Each F slot the reply says with the same value as another F slot it says before it
    (voice_slots.same_value: "{F2} repeats {F1}"), unless the answer gives the two different
    hospitals, items, segments or months (₹5 L in June and ₹5 L in July are two figures):
    otherwise a listener hears one value twice, as in "compliance was 98.42%, with 98.42% of the
    drug cost spent on formulary items" (live, 2026-11-30). Two measures of the same value do not
    tell them apart: to the ear it is the same figure. Empty when none."""
    said: list[str] = []
    for use in reply.uses:
        if use.id.startswith(FIGURE) and use.id not in said:
            said.append(use.id)
    return ["{" + later + "} repeats {" + first + "}" for later, first in _repeats(said, answer).items()]


def twins(answer: AnswerReading) -> dict[str, str]:
    """Each visible, readable F slot of the answer that repeats an earlier one, mapped to it, by
    the rule repeated() rejects a reply by: the legend's "(same value as F1)" marks
    (voice_slots.legend). Two hospitals at 100.00%, or June and August at 98.42%, are two figures
    and are not marked."""
    return _repeats([s.id for s in answer.slotted.slots if s.kind == FIGURE and not s.hidden and s.readable],
                    answer)


def _repeats(slot_ids: list[str], answer: AnswerReading) -> dict[str, str]:
    """Each of `slot_ids` with the same value (voice_slots.same_value) as one before it that the
    answer does not tell apart from it (_told_apart), mapped to the first such."""
    out = {}
    for k, later in enumerate(slot_ids):
        value = voice_slots.same_value(answer.slotted.slot(later))
        first = next((earlier for earlier in slot_ids[:k]
                      if voice_slots.same_value(answer.slotted.slot(earlier)) == value
                      and not _told_apart(answer.sources[earlier], answer.sources[later])), None)
        if first is not None:
            out[later] = first
    return out


def _told_apart(a: Source, b: Source) -> bool:
    """True when the answer gives two slots different subjects (a hospital, item or segment each
    names and the two do not share) or different months."""
    for kind in NAMED:
        x, y = getattr(a, kind), getattr(b, kind)
        if _specific(x) and _specific(y) and not _meet(kind, x, y):
            return True
    return (_specific(a.period) and _specific(b.period)
            and not any(p.months == q.months for p in a.period for q in b.period))


def _rank_holds(name: str, at: int, unit: _Unit, reply: ReplyReading, answer: AnswerReading) -> bool:
    c = _clause_index(unit, at)
    governed = _governed(unit, c, reply)
    if governed is not None and not _extreme(governed, name, answer):
        return False
    reader = _ReplyReader(reply.doc, answer)
    said = {kind: reader._named(kind, unit, c, unit.clauses[c].start) for kind in NAMED}
    for kind in NAMED:
        if said[kind] is None:
            values = reply.doc.values(kind, unit.start, unit.end)
            if values:
                said[kind] = values
    said_period, how = reader._period(unit, c)
    if said_period is None:
        said_period = reply.doc.values(WHEN, unit.start, unit.end)
    said_measure = _clause_measure(reply.doc, unit.clauses[c])
    if said_measure.base is None:
        said_measure = Measure(*_unit_measure(reply.doc, unit)[:2])
    for statement in answer.statements:
        if name not in statement.sets:
            continue
        if said_measure.base and statement.measure.base and _measure_conflict(
                Measure(said_measure.base, said_measure.scope), Measure(statement.measure.base, statement.measure.scope)):
            continue
        if _period_conflict(said_period, how or "own", statement.attrs[WHEN]):
            continue
        subjects = _ranked_subjects(statement, answer, _singular(reply.doc.text, unit, at))
        named = [k for k in (HOSPITAL, ITEM) if _specific(said[k])]
        if not named:
            return True
        if all(_specific(subjects.get(k)) and _meet(k, said[k], subjects[k]) for k in named):
            return True
    return False


def _unit_measure(doc: _Doc, unit: _Unit) -> Measure:
    for clause in unit.clauses:
        found = _clause_measure(doc, clause)
        if found.base:
            return found
    return NO_MEASURE


def _singular(text: str, unit: _Unit, at: int) -> bool:
    """True when the reply's rank word ranks one thing ("the top brand", "the highest
    compliance"), not several ("the top brands")."""
    noun = voice_slots.noun_after(text, at + len(re.match(r"\w+", text[at:]).group(0)))
    return not (noun and re.search(r"(?i:" + noun[1] + r")s\b|ies\b", text[at:noun[2]]))


def _ranked_subjects(statement: Statement, answer: AnswerReading, singular: bool) -> dict:
    """Who an answer clause ranks: the names its unit states, or, for a "top {N1}" lead-in, the
    items of the list or table it opens: the first for a singular reply ("the top brand"), all of
    them for a plural one."""
    out = dict(statement.attrs)
    if any(p.search(statement.text) for p in _RANKED_LIST.values()):
        listed: dict[str, list] = {k: [] for k in (HOSPITAL, ITEM)}
        for slot_id in sorted(answer.sources, key=lambda i: (answer.sources[i].unit, i)):
            source = answer.sources[slot_id]
            if source.unit <= statement.unit or source.block < 0:
                continue
            for k in listed:
                value = getattr(source, k)
                if _specific(value) and value not in listed[k]:
                    listed[k].append(value)
        for k, values in listed.items():
            chosen = values[:1] if singular else values
            if chosen:
                out[k] = frozenset().union(*chosen)
    return out


def _extreme(slot_id: str, name: str, answer: AnswerReading) -> bool:
    """False when the slot a rank word governs is not the extreme of its peers: the answer's F
    slots in its block with a comparable measure, family and period, none a GROUP figure."""
    slot = answer.slotted.slot(slot_id)
    source = answer.sources.get(slot_id)
    if slot is None or source is None or slot.value is None:
        return True
    peers = []
    for other_id, other in answer.sources.items():
        other_slot = answer.slotted.slot(other_id)
        if (other_id == slot_id or other.block != source.block or other_slot.family != slot.family
                or other_slot.value is None or {GROUP, RANKED} & {other.hospital, other.item}
                or isinstance(other.hospital, Together) or isinstance(other.item, Together)
                or _measure_conflict(other.measure, source.measure)
                or _period_conflict(other.period, "own", source.period)):
            continue
        peers.append(other_slot.value)
    if source.block < 0:
        return True
    if name == "high":
        return all(slot.value >= v for v in peers)
    return all(slot.value <= v for v in peers)


def multiples_hold(word: str, at: int, reply: ReplyReading, answer: AnswerReading) -> bool:
    """True when an answer clause states the same multiple ("doubled") for a compatible subject."""
    unit = next((x for x in reply.doc.units if x.start <= at < x.end), None)
    if unit is None:
        return False
    return _stated("x:" + sorted(_forms(word))[0], at, unit, reply, answer, None)

