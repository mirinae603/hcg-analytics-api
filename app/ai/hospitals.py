"""Hospital names as people say them, mapped to SAP plant codes.

HCG's own reports call its Bangalore hospitals "KR" and "DR", and everyone says "Nagpur" or
"Cuttack" rather than "HCG NCHRI Oncology LLP, Nagpur". The report tools accepted only a SAP
code (HC05), a HIS code (KABHK) or the full HIS name, so "How much did KR spend on restricted
brands…" failed with "Unknown hospital 'KR'". The model then called again with no hospital
and answered for the WHOLE network without saying so (golden cases fs-kr-*, 10-10-2026: KR's
₹43.47 L came back as the network's ₹3.17 Cr).

This module is that missing vocabulary, and nothing else. It is used three ways:
- resolve(): a plant argument the exact lookups did not recognise ("KR", "North Bangalore").
- mentioned(): hospitals a question names, so the scope guard can refuse a call that left
  the hospital out, and the brief can say which codes the tables use.
- spans(): where in the question each of those names sits, so a city written as part of
  one hospital's name ("HCG KR, Bangalore") is not read as the whole city.
- prompt_line(): the short list given to the model in the get_kpi plant description.
- named(): every hospital a text names, by alias, plant code or a name hospital_map.csv
  gives it, for a check that must notice any hospital ("is this answer about one hospital?").

The list is written out here, not guessed from hospital_map.csv: words such as "City",
"North", "Sun" or "New Town" occur in hospital names and in ordinary questions alike. A test
checks every code below against hospital_map.csv. Only named() reads the map's names, and only
whole names or parts of them ("MNR Cancer Centre", "Milann - HSR"), never a single common word.
"""
from __future__ import annotations

import csv
import os
import re
from functools import lru_cache

# alias -> SAP plant code(s). Several codes = a city with more than one HCG hospital; the
# Jun–Aug report tools pool them, the Dec–May KPIs ask for one call per hospital.
_ALIASES: dict[str, tuple[str, ...]] = {
    "KR": ("HC05",), "HCG KR": ("HC05",), "KR BANGALORE": ("HC05",),
    "DR": ("HC06",), "HCG DR": ("HC06",), "DR BANGALORE": ("HC06",),
    "NORTH BANGALORE": ("HC40",), "NORTH BENGALURU": ("HC40",),
    "BANGALORE": ("HC05", "HC06", "HC40"), "BENGALURU": ("HC05", "HC06", "HC40"),
    "ONGOLE": ("HC26",),
    "VIJAYAWADA": ("HC27",), "CURIE CITY": ("HC27",),
    "VIZAG": ("HC32",), "VISAKHAPATNAM": ("HC32",),
    "AASTHA": ("HM01",),
    "HMS": ("HC16",), "HMS AHMEDABAD": ("HC16",), "HOSPITALS AHMEDABAD": ("HC16",),
    "AHMEDABAD": ("HM01", "HC16"),
    "BHAVNAGAR": ("HC22",),
    "RAJKOT": ("HS01",),
    "VADODARA": ("HO01",), "BARODA": ("HO01",),
    "RANCHI": ("HC17",),
    "GULBARGA": ("HC25",), "KALABURAGI": ("HC25",),
    "SUCHIRAYU": ("SH01",),
    "HUBLI": ("HC24",), "HUBBALLI": ("HC24",),
    "BORIVALI": ("AH01",), "BORIVILI": ("AH01",),
    "KHUBCHANDANI": ("HC33",),
    "MUMBAI": ("AH01", "HC33"),
    "NAGPUR": ("HC38",), "NCHRI": ("HC38",),
    "INDORE": ("HC35",),
    "RATLAM": ("HO02",), "RATHLAM": ("HO02",),
    "CUTTACK": ("HC13",), "PANDA": ("HC13",),
    "JAIPUR": ("HC31",),
    "KOLKATA": ("HE01",),
    "NASHIK UNIT 1": ("HM03",), "NASHIK 1": ("HM03",), "NASIK UNIT 1": ("HM03",),
    "NASHIK UNIT 2": ("HM04",), "NASHIK 2": ("HM04",), "NASIK UNIT 2": ("HM04",),
    "NASHIK": ("HM03", "HM04"), "NASIK": ("HM03", "HM04"),
}
# Two-letter aliases are matched in a question only in capitals: "KR" is the hospital, while
# "Dr" before a name is a doctor.
_CASE_SENSITIVE = {"KR", "DR"}


def _key(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", " ", str(s or "")).strip().upper()
    s = re.sub(r"^HCG\s+(?=\S)", "", s) if s not in ("HCG KR", "HCG DR") else s
    return " ".join(s.split())


# The reference map's names, for named(). A part of a name made only of these words ("HCG
# Hospitals", "Cancer Centre") names no hospital in particular.
_GENERIC_WORDS = frozenset({"hcg", "hospital", "hospitals", "cancer", "centre", "center", "oncology", "llp",
                            "multispeciality", "multispecility", "institute", "clinic", "unit", "health",
                            "care", "solutions"})
# Where a name splits into parts: "HCG MNR Cancer Centre,Ongole", "Milann - HSR", "BACC (JP Nagar)".
_NAME_BREAK = re.compile(r"\s*[,()/]\s*|\s+-\s*|\s*-\s+")
# A one-word part this short ("HSR", "DR") is matched only in capitals, as _CASE_SENSITIVE is.
_SHORT_PART = 3
# A SAP plant code as an answer writes it: HC05, BH06.
_PLANT_CODE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?![A-Za-z0-9])")


def _map_path() -> str:
    from app.core.config import settings
    return os.path.join(settings.REFERENCE_DIR, "hospital_map.csv")


@lru_cache(maxsize=1)
def _rows() -> dict[str, tuple[str, str]]:
    """SAP code -> (HIS location name, HIS code), from the reference map (empty if missing)."""
    out: dict[str, tuple[str, str]] = {}
    try:
        with open(_map_path(), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                code = (r.get("sap_plant") or "").strip()
                if code and code not in out:
                    out[code] = (" ".join((r.get("his_location_name") or code).split()),
                                 (r.get("his_code") or "").strip())
    except OSError:
        pass
    return out


def name(code: str) -> str:
    return _rows().get(code, (code, ""))[0]


def his_code(code: str) -> str:
    """The sales tables' hospital code (KABHK) for a SAP plant (HC05), or ''."""
    return _rows().get(code, ("", ""))[1]


def describe(codes) -> str:
    return ", ".join(f"{c} ({name(c)})" for c in codes)


def resolve(text) -> tuple[str, ...] | None:
    """SAP code(s) for a hospital alias, or None when it is not one. "KR" -> ("HC05",);
    "Bangalore" -> its three hospitals."""
    k = _key(text)
    if not k:
        return None
    if k in _ALIASES:
        return _ALIASES[k]
    k2 = _key("HCG " + str(text))       # "hcg kr" written in lower case
    return _ALIASES.get(k2)


@lru_cache(maxsize=1)
def _patterns() -> list[tuple[re.Pattern, str]]:
    pats = []
    # longest first, so "North Bangalore" wins over "Bangalore" and "HCG KR" over "KR"
    for alias in sorted(_ALIASES, key=len, reverse=True):
        words = r"[\s,\-]+".join(map(re.escape, alias.split()))
        flags = 0 if alias in _CASE_SENSITIVE else re.I
        # "DR." is a doctor's title; "at KR." is the end of a sentence
        tail = r"(?![A-Za-z0-9.])" if alias == "DR" else r"(?![A-Za-z0-9])"
        pats.append((re.compile(rf"(?<![A-Za-z0-9]){words}{tail}", flags), alias))
    return pats


def spans(question: str) -> list[tuple[int, int, str, tuple[str, ...]]]:
    """(start, end, alias, codes) for every place the question names a hospital, in the
    order the question names them. Longer aliases claim their words first, so "KR Bangalore"
    is one mention of HC05, not "KR" plus the city."""
    q = question or ""
    taken: list[tuple[int, int, str, tuple[str, ...]]] = []
    for pat, alias in _patterns():
        for m in pat.finditer(q):
            if any(m.start() < e and s < m.end() for s, e, _a, _c in taken):
                continue
            taken.append((m.start(), m.end(), alias, _ALIASES[alias]))
    return sorted(taken)


def mentioned(question: str) -> list[tuple[str, tuple[str, ...]]]:
    """(alias as written, codes) for each hospital the question names, without overlaps,
    once each, in the order the question names them."""
    out: list[tuple[str, tuple[str, ...]]] = []
    for _s, _e, alias, codes in spans(question):
        if not any(a == alias for a, _c in out):
            out.append((alias, codes))
    return out


def prompt_line() -> str:
    """The short list for the model: one name per hospital."""
    seen: dict[str, str] = {}
    for alias, codes in _ALIASES.items():
        if len(codes) == 1 and codes[0] not in seen:
            seen[codes[0]] = alias if alias in _CASE_SENSITIVE or alias in ("HMS", "NCHRI") else alias.title()
    return "; ".join(f"{a}={c}" for c, a in seen.items())


@lru_cache(maxsize=4)
def _map_names(path: str) -> dict[str, tuple[str, ...]]:
    """SAP code -> its names in the reference map at `path` (HIS location name, SAP plant name);
    empty when the map is missing."""
    out: dict[str, tuple[str, ...]] = {}
    try:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                code = (r.get("sap_plant") or "").strip()
                names = (" ".join((r.get(k) or "").split()) for k in ("his_location_name", "sap_plant_name"))
                if code:
                    out[code] = out.get(code, ()) + tuple(n for n in names if n)
    except OSError:
        pass
    return out


def plant_codes() -> frozenset[str]:
    """Every SAP plant code the reference map or an alias names."""
    return (frozenset(_map_names(_map_path()))
            | frozenset(code for codes in _ALIASES.values() for code in codes))


@lru_cache(maxsize=4)
def _name_patterns(path: str) -> list[tuple[re.Pattern, tuple[str, ...]]]:
    """(pattern, codes) for each name in the map at `path` and each part of one that is not
    only _GENERIC_WORDS, "HCG" before it optional, longest first. A part two hospitals share
    ("Milann", "Bangalore") has both codes."""
    parts: dict[str, set[str]] = {}
    for code, names in _map_names(path).items():
        for full in names:
            for part in [full, *_NAME_BREAK.split(full)]:
                part = re.sub(r"^HCG(?![A-Za-z0-9])[\s,-]*", "", part.strip(), flags=re.I)
                words = re.findall(r"[A-Za-z0-9]+", part)
                if words and not all(re.sub(r"\d", "", w).lower() in _GENERIC_WORDS for w in words):
                    parts.setdefault(" ".join(words).upper(), set()).add(code)
    pats = []
    for part in sorted(parts, key=len, reverse=True):
        flags = 0 if " " not in part and len(part) <= _SHORT_PART else re.I
        words = r"[\s,()/\-]+".join(map(re.escape, part.split()))
        pats.append((re.compile(rf"(?<![A-Za-z0-9])(?:HCG[\s,-]*)?{words}(?![A-Za-z0-9])", flags),
                     tuple(sorted(parts[part]))))
    return pats


def named(text: str) -> list[tuple[int, int, tuple[str, ...]]]:
    """(start, end, codes) for every place `text` names a hospital, in order: an alias (spans()
    first, so "KR Bangalore" stays one mention), a plant code ("BH06"), then a name or part of
    a name in hospital_map.csv ("HCG MNR Cancer Centre", "Milann - HSR"), longer names first.
    For a check that must notice any hospital a text names, never to resolve a question: a part
    such as "Milann" names five units, and the map's words are not curated as the aliases are."""
    text = text or ""
    taken = [(start, end, codes) for start, end, _alias, codes in spans(text)]

    def free(m: re.Match) -> bool:
        return not any(m.start() < e and s < m.end() for s, e, _c in taken)

    known = plant_codes()
    taken += [(m.start(), m.end(), (m.group(0),)) for m in _PLANT_CODE.finditer(text)
              if m.group(0) in known and free(m)]
    for pat, codes in _name_patterns(_map_path()):
        for m in pat.finditer(text):
            if free(m):
                taken.append((m.start(), m.end(), codes))
    return sorted(taken)
