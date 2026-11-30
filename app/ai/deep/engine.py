"""Deep mode: a reasoning loop over verified primitives.

Fast mode (app/ai/orchestrator.py) answers in one pass and is untouched by this file. This
is the other setting: for a question where the answer is not a number but an explanation,
and where being right matters more than being quick.

WHY IT IS SHAPED LIKE THIS
--------------------------
The accuracy failures in this app were never SQL-syntax failures. They were semantic:
answering about the whole warehouse when one product was asked about, inventing a month
column that does not exist, filtering `vendor_name` for a manufacturer and reporting the
empty result as fact. One model, one query, one shot, narrating whatever came back.

A human analyst does not work that way. They run twenty small queries and think between
them. So the loop is:

  FRAME       ask the SCHEMA what is answerable before asking the model what to do
  PLAN        decompose into sub-questions, each answerable by one query
  INVESTIGATE run them in parallel, every one scope-guarded
  CORROBORATE re-derive the headline figures by a different route, on a DIFFERENT model
  CRITIQUE    an agent whose only job is to refute, plus one hunting for gaps
  SYNTHESISE  write the brief from confirmed findings only

The precision comes from phases 4 and 5, not from phases 2 and 3. Running more agents that
all reason the same way produces confident consensus on a shared wrong premise — five
agents agreeing beautifully and all wrong together. Independent DERIVATION is what makes a
figure trustworthy; an adversary is what makes a conclusion trustworthy.

ISOLATION
---------
This module and its package own the deep path completely. It imports the warehouse, the
scope guards and the chart builder — all read-only, one-way — and imports nothing from
orchestrator.py. Deep mode cannot regress the two-second path that answers most questions.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import ContextVar
from threading import Event, Lock

from app.ai import charts, page_context, resolve as resolver, scope, warehouse
from app.ai.deep import answer_gate, verifier, capability, llm, sanity, schemas, shapes, tools

MAX_SUBQUESTIONS = 6
MAX_ROUNDS = 2          # investigate → critique → (one more investigate) → stop
PARALLEL = 4            # Azure rate limits bite harder than the CPU does
ROW_CAP = 200
MAX_TOOL_STEPS = 8      # a worker that hasn't found it in eight looks isn't going to

# The caller's "stop this turn" flag, set on the thread that runs the turn
# (app/services/chat_service.TurnRunner), or None. Whoever stops reading this generator
# closes it at its next yield, which is enough between phases; but a wave of workers runs on
# its own threads for up to MAX_TOOL_STEPS model calls each without yielding once, so each
# worker also checks the flag before every tool round.
TURN_STOP: ContextVar[Event | None] = ContextVar("deep_turn_stop", default=None)

# Capitalised words that name nothing in a warehouse — probing these wastes a round-trip
# and binds noise.
_STOPWORDS = {
    "what", "which", "how", "show", "give", "list", "our", "the", "and", "for", "are", "was",
    "top", "most", "least", "best", "worst", "compare", "across", "each", "every", "total",
    "does", "have", "with", "from", "into", "them", "their", "this", "that", "over", "under",
    "why", "when", "where", "who", "much", "many", "make", "made", "than", "then", "also",
}


# ── small helpers ────────────────────────────────────────────────────────────
# A column that identifies a row rather than measuring it. `year` is the one that did the
# damage: it is numeric, so it typed as a measure, got picked as the chart's value, and
# produced twelve identical bars all reading "2,026" — a chart of the year, by month. It
# was also comma-formatted into "2,025", which is not a year anyone writes.
_IDENTIFIER_RE = re.compile(
    r"^(year|yr|month_num|week|quarter|id|.*_id|.*_code|material|plant|po_no|gr_no|invoice.*)$", re.I)

# Months arrive as names and sort alphabetically — April, August, December, February…
# which is not a trend, it is an alphabet. This is the order a reader expects.
_MONTHS = ["january", "february", "march", "april", "may", "june",
           "july", "august", "september", "october", "november", "december"]
_MONTH_INDEX = {m: i for i, m in enumerate(_MONTHS)}
_MONTH_INDEX.update({m[:3]: i for i, m in enumerate(_MONTHS)})

# The last word of a column that counts things. `purchase_qty` and `sales_qty` carry a money
# word, and the fast path printed 2,783,870 units as "₹27.84 L"; a count is a count whatever
# it counts, so the tail decides before any money word is looked at.
_COUNT_TAILS = {"qty", "quantity", "units", "count", "cnt", "lines", "nos", "skus"}
# Rates that are always percentages. Any other name ending in "rate" is a percentage too
# (the stock-out KPI's `rate`), unless the word before it makes it a price: in Indian
# purchasing `unit_rate` and `avg_rate` are rupees per unit, and one shown as "2783870.0%"
# was the fast path's other unit bug (see _PRICE_RATE_WORDS).
_PCT_RATES = ("fill_rate", "fulfillment_rate", "stock_out_rate", "wastage_rate")
# A model alias already scaled to crore or lakh (`SUM(revenue) / 1e7 AS revenue_cr`). Typed as
# money, 9.68 crore was printed "₹10" — rupees, and wrong by seven orders of magnitude. It
# stays a plain number, and the column name it keeps tells the reader the unit.
_PRESCALED = re.compile(r"_(cr|crore|crores|lakh|lakhs)$")
# Same list as orchestrator._PRICE_RATE_WORDS: a "rate" after one of these is a price.
_PRICE_RATE_WORDS = {"unit", "avg", "average", "purchase", "net", "mrp", "price", "per",
                     "landed", "selling", "sale", "sales", "buy", "cost", "base", "contract",
                     "po", "item"}


def _kind(col: str, rows: list) -> str:
    """Unit of a column, from its name.

    ORDER MATTERS, and getting it wrong is not cosmetic. `value_share_pct` contains
    "value", so an inr-first check typed it as money and the brief reported "value share
    percentages as high as ₹85" — a percentage rendered as rupees, in the engine whose
    entire purpose is not doing that. The narrower suffixes are therefore tested first;
    "money" is the fallback, never the first guess. The rules match the fast path's
    orchestrator.infer_kind, so a column has one unit whichever mode answered.
    """
    c = col.lower()
    if _IDENTIFIER_RE.match(c):
        return "id"
    sample = next((r.get(col) for r in rows if r.get(col) is not None), None)
    words = re.split(r"[_\s]+", c)
    # Percent names first, as orchestrator.infer_kind does: pct_of_lines and share_of_units
    # are shares even though they end in a count word.
    if c.endswith("_pct") or c.endswith("_percent") or c.endswith("_%") or "percent" in c \
            or "share_pct" in c or c.startswith("pct_"):
        return "pct"
    # "value_share" holds "value", so this too goes before the money words; `share_note` is
    # the text beside a share, not one.
    if (re.search(r"(^|_)share(_of_\w+)?$", c) or c.endswith(_PCT_RATES)) \
            and not isinstance(sample, str):
        return "pct"
    # The stock-out KPI's `rate` / `value_rate` are percentages; unit_rate and avg_rate are
    # rupee prices.
    if words[-1] == "rate" and not isinstance(sample, str):
        return "inr" if len(words) > 1 and words[-2] in _PRICE_RATE_WORDS else "pct"
    # A count or a pre-scaled figure is a number, unless the rows say it holds text (a
    # `units` column can be the unit of measure, "Strip", and must not be charted).
    if words[-1] in _COUNT_TAILS or _PRESCALED.search(c):
        return "text" if isinstance(sample, str) else "num"
    if c.endswith("_days") or c.endswith("_day") or "lead_time" in c or c.startswith("days_"):
        return "days"
    if any(k in c for k in ("revenue", "cost", "margin", "value", "price", "spend", "amount",
                            "exposure", "mrp")):
        return "inr"
    if "pct" in c:
        return "pct"
    if "day" in c:
        return "days"
    return "num" if isinstance(sample, (int, float)) else "text"


def _fmt(v, kind: str, pct_dp: int = 1) -> str:
    # pct_dp is 2 only for the Jun–Aug reports: the Formulary page shows compliance as 98.42%
    # and HCG reconciles against that, so "98.4%" beside it reads as a different number.
    if v is None:
        return "—"
    if kind == "text":
        return str(v)
    if kind == "id":
        # a year is 2026, never 2,026; a material code is a label, not a quantity
        try:
            f = float(v)
            return str(int(f)) if f == int(f) else str(v)
        except (TypeError, ValueError):
            return str(v)
    try:
        n = float(v)
    except (TypeError, ValueError):
        return str(v)
    if kind == "inr":
        a = abs(n)
        if a >= 1e7:
            return f"₹{n / 1e7:.2f} Cr"
        if a >= 1e5:
            return f"₹{n / 1e5:.2f} L"
        return f"₹{n:,.0f}"
    if kind == "pct":
        return f"{n:.{pct_dp}f}%"
    if kind == "days":
        return f"{round(n)} d"
    return f"{n:,.0f}" if abs(n) >= 1000 or n == int(n) else f"{n:,.2f}"


def _chart_title(finding: dict, measure: str) -> str:
    """A short label describing WHAT IS PLOTTED.

    It used to take the planner's sub-question verbatim, which produced "What is the sales
    trend of Keytruda across different plants" sitting above a chart of monthly PURCHASING
    quantities — a heading that contradicted both the data and the brief's own opening
    line. The measure is what is actually on the axis, so it names the chart; the
    sub-question is only a fallback, and never when it says "sales" over non-sales data.
    """
    m = (measure or "").replace("_", " ").strip()
    q = _hospitalise((finding["sub"].get("question") or "").strip().rstrip("?"))
    if m:
        title = m[0].upper() + m[1:]
        # keep the entity if the sub-question named one and the measure alone is generic
        return _hospitalise(title)
    if 3 < len(q) <= 70:
        return q[0].upper() + q[1:]
    return "Result"


def _order_rows(res: dict) -> dict:
    """Put a month/period result back in time order before it is shown or charted."""
    cols = res.get("columns") or []
    rows = list(res.get("rows") or [])
    mcol = next((c for c in cols if c.lower() in ("month", "month_name", "period")), None)
    if not mcol or not rows:
        return res
    ycol = next((c for c in cols if c.lower() in ("year", "yr")), None)

    def key(r):
        raw = str(r.get(mcol) or "").strip().lower()
        idx = _MONTH_INDEX.get(raw, _MONTH_INDEX.get(raw[:3], 99))
        if idx == 99 and "-" in raw:          # already an ISO "2026-01"
            return (0, raw)
        y = 0
        if ycol:
            try:
                y = int(float(r.get(ycol) or 0))
            except (TypeError, ValueError):
                y = 0
        return (y, idx)

    try:
        rows.sort(key=key)
    except Exception:
        return res
    return {**res, "rows": rows}


def _is_report(payload) -> bool:
    """A Jun–Aug report payload (hcg_reports) — every one carries its data window."""
    data = payload.get("data") if isinstance(payload, dict) else None
    return isinstance(data, dict) and bool(data.get("data_window"))


def _kpi_rows(out: dict) -> dict:
    """A canonical KPI payload as {columns, rows}, so a KPI-backed finding renders exactly
    like a query-backed one — same table, same chart, same formatting."""
    # A city-scoped call returns one payload PER SITE. Rendered as one row per site it
    # formats like any other finding — the first version fell through unrecognised and put
    # "1,739,047,400.36" in the answer where ₹173.90 Cr belonged.
    if out.get("per_site"):
        rows = []
        dp = 2 if any(_is_report(p) for p in (out["per_site"] or {}).values()) else 1
        for code, payload in (out["per_site"] or {}).items():
            totals = ((payload or {}).get("data") or {}).get("totals")
            if isinstance(totals, dict):
                rows.append({"hospital": code, **{k: v for k, v in totals.items()
                                                  if not k.startswith("_")}})
            else:
                rows.append({"hospital": code, "value": str(payload)[:80]})
        if rows:
            cols = list({k: None for r in rows for k in r})
            return {"columns": cols, "rows": rows, "row_count": len(rows), "pct_dp": dp}

    data = ((out.get("payload") or {}).get("data") or {})
    dp = 2 if _is_report(out.get("payload")) else 1
    # A KPI payload holds several views of itself and the RIGHT one is the breakdown, not
    # the summary. `near-expiry` keys are totals/buckets/timeline/categories/ladder, and
    # "buckets" was missing from this list — so it fell through to `totals` and the answer
    # reported `exposure` (₹1.98 Cr of TOTAL near-expiry) as "19,807,976 units expiring in
    # 90 days". The banded breakdown is what a 90-day question is actually asking for.
    for key in ("buckets", "bands", "rows", "items", "breakdown", "series",
                "vendors", "plants", "groups", "categories", "timeline", "ladder"):
        v = data.get(key)
        if isinstance(v, list) and v and isinstance(v[0], dict):
            cols = list(v[0].keys())
            return {"columns": cols, "rows": v[:200], "row_count": len(v), "pct_dp": dp,
                    "totals": data.get("totals") if isinstance(data.get("totals"), dict) else None}
    # Generic fallback: the largest list of records in the payload. The named list above
    # keeps the RIGHT view winning where two exist (near-expiry: buckets, not categories),
    # but a KPI naming its breakdown something unforeseen used to fall through to `totals`
    # — which is how vendor-volume-contribution, whose payload literally carries
    # top1 = 45.8%, produced "100% of ₹649.91 Cr from a single vendor".
    best_key, best_len = None, 0
    for k, v in data.items():
        if isinstance(v, list) and len(v) > best_len and v and isinstance(v[0], dict):
            best_key, best_len = k, len(v)
    if best_key:
        v = data[best_key]
        return {"columns": list(v[0].keys()), "rows": v[:200], "row_count": len(v), "pct_dp": dp}
    totals = data.get("totals")
    if isinstance(totals, dict) and totals:
        return {"columns": list(totals.keys()), "rows": [totals], "row_count": 1, "pct_dp": dp}
    return {"columns": ["metric"], "rows": [{"metric": str(data)[:200]}], "row_count": 1}


def _table_payload(res: dict, title: str) -> dict:
    cols = res.get("columns") or []
    rows = res.get("rows") or []
    kinds = {c: _kind(c, rows) for c in cols}
    # Column labels reach the PDF export as well as the screen, and "plant" was still
    # arriving there long after the prose said "hospital".
    return {"title": _hospitalise(title),
            "columns": [{"key": c, "label": _hospitalise(c), "kind": kinds[c]} for c in cols],
            "rows": rows[:50]}


# An alias carries no unit. `SELECT SUM(line_value) AS total_procurement` produced a column
# called "total_procurement", which matches no money pattern, so ₹174 Cr of Bangalore
# procurement was handed to the writer as the bare integer 1740233400.36 and printed that
# way. The SQL already says what it is: the alias inherits the unit of the column it
# aggregates, whatever the model chose to call it.
_AGG_ALIAS = re.compile(
    r"\b(?:SUM|AVG|MIN|MAX|ROUND|TOTAL)\s*\(\s*(?:DISTINCT\s+)?([A-Za-z_][\w.]*)[^()]*\)"
    r"\s*(?:AS\s+)?([A-Za-z_]\w*)", re.I)
_SQL_WORDS = {"as", "from", "where", "group", "order", "having", "limit", "join", "on",
              "and", "or", "then", "else", "end", "when", "desc", "asc", "by"}


def _alias_units(sql: str) -> dict:
    """{alias: kind} for aggregates whose SOURCE column names a unit."""
    out = {}
    for src, alias in _AGG_ALIAS.findall(sql or ""):
        # `SUM(revenue / 1e7) AS revenue_cr` aggregates a money column, but the alias says it
        # is already in crore; inheriting "inr" would print 9.68 crore as "₹10" again
        if alias.lower() in _SQL_WORDS or _PRESCALED.search(alias.lower()):
            continue
        # a numeric sample is supplied because _kind falls back to "text" when it has no
        # rows to look at, and an alias inheriting "text" would suppress formatting entirely
        col = src.split(".")[-1]
        kind = _kind(col, [{col: 0.0}])
        if kind in ("inr", "pct", "days"):
            out[alias.lower()] = kind
    return out


def _compact(res: dict, limit: int = 25, sql: str = "") -> str:
    """A result as the model should see it: already formatted, so it quotes rather than
    converts. Prose that converts raw rupees itself is where the 10x errors came from."""
    cols = res.get("columns") or []
    rows = res.get("rows") or []
    dp = int(res.get("pct_dp") or 1)
    inherited = _alias_units(sql)
    kinds = {c: (inherited.get(c.lower()) if _kind(c, rows) == "num" else None) or _kind(c, rows)
             for c in cols}
    out = []
    # Show the KPI's OWN totals beside its breakdown. Given only "Vardhman ₹297.77 Cr,
    # 45.82%", the model backed the total out by division — 297.77 / 0.4582 — and slipped a
    # decimal, printing "₹6,499.13 Cr" for ₹649.91 Cr. Every number it has to compute
    # itself is a chance to do that; handing over the total removes the chance.
    totals = (res or {}).get("totals")
    if isinstance(totals, dict) and totals:
        shown = {k: v for k, v in totals.items() if not str(k).startswith("_")}
        # A totals key called "total" or "sum" carries no unit of its own, so it printed as
        # 6,499,128,424 — which is precisely the raw figure the model then mis-scaled. It
        # inherits the unit of the breakdown's own measure column instead.
        money_col = next((c for c in cols if kinds.get(c) == "inr"), None)
        def _tkind(k, v):
            kk = _kind(k, [{k: v}])
            if kk == "num" and money_col and str(k).lower() in (
                    "total", "sum", "grand_total", "overall", "value"):
                return "inr"
            return kk
        out.append("TOTALS (authoritative — do not re-derive these by division): "
                   + ", ".join(f"{k}={_fmt(v, _tkind(k, v), dp)}" for k, v in shown.items()))
    out.append(" | ".join(cols))
    for r in rows[:limit]:
        out.append(" | ".join(_fmt(r.get(c), kinds[c], dp) for c in cols))
    if len(rows) > limit:
        out.append(f"… {len(rows) - limit} more rows")
    return "\n".join(out)


# The prompt says "say hospital, never plant" and the model said "at plant AH01" anyway.
# The fast path learned this lesson already (tests/test_output_sanitizer.py records a live
# persona audit where a prompt instruction failed roughly half the time, including right
# after an explicit correction). An instruction is a preference; this is a guarantee.
_PLANT_RE = re.compile(r"\b(plant)(s?)\b", re.I)


def _hospitalise(text: str) -> str:
    def sub(m):
        word = "hospital" + (m.group(2) or "")
        return word.capitalize() if m.group(1)[0].isupper() else word
    return _PLANT_RE.sub(sub, text or "")


# A rupee sign is an assertion that the number is money, so the house format can be applied
# without knowing anything about where it came from. This is the backstop for the alias rule
# in _alias_units: that one needs to recognise the SQL shape, and `SUM(line_value) OVER ()
# AS total` defeated it — leaving "Bangalore hospitals spend ₹1,743,233,400.48" in a brief
# whose every other figure was in crores. Nobody reads nine digits.
_RUPEES = re.compile(r"₹\s?(\d[\d,]*(?:\.\d+)?)(?!\s*(?:Cr|L\b|lakh|crore|k\b))", re.I)


def _rupees_in_scale(text: str) -> str:
    def sub(m):
        try:
            n = float(m.group(1).replace(",", ""))
        except ValueError:
            return m.group(0)
        if n >= 1e7:
            return f"₹{n / 1e7:.2f} Cr"
        if n >= 1e5:
            return f"₹{n / 1e5:.2f} L"
        return m.group(0)
    return _RUPEES.sub(sub, text or "")


# Which measure family a table belongs to. Kept as prefixes so a new mart lands in the
# right family automatically.
_FAMILY_TABLES = {
    "sales":       ("sales_by_", "sales_monthly", "sales_totals", "forecast_sales"),
    "purchasing":  ("fact_po", "fact_grn", "mart_procurement", "kpi_purchase", "kpi_monthly_purchase",
                    "kpi_vendor_volume", "kpi_procurement", "mart_material_vendor", "mart_material_price"),
    "consumption": ("fact_consumption", "kpi_units_consumed", "kpi_billable_consumption",
                    "kpi_consumption_by_department"),
    "stock":       ("fact_inventory", "kpi_stock", "kpi_doh", "kpi_aging", "kpi_near_expiry",
                    "kpi_inventory_aging", "kpi_non_moving"),
}
_FAMILY_WORDS = {
    # "spend"/"buying" were missing entirely, so "how much have we SPENT buying items that
    # are never SOLD" matched only `sold` and a correct procurement answer was prefixed
    # "There is no sales figure available at this level". A gap in this vocabulary does not
    # fail loudly — it silently mislabels the answer.
    "sales":       ("sales", "sold", "sell", "selling", "revenue", "billed", "turnover"),
    "purchasing":  ("purchase", "purchasing", "procure", "procurement", "bought", "buy",
                    "buying", "spend", "spent", "spending", "po ", "vendor spend"),
    "consumption": ("consumption", "consumed", "consume", "consuming", "usage", "used",
                    "issued", "dispense", "dispensed", "dispensing"),
    "stock":       ("stock", "inventory", "on hand", "holding", "expiry", "expiring", "aging"),
}


def _family_of_table(sql: str) -> str | None:
    low = (sql or "").lower()
    for fam, prefixes in _FAMILY_TABLES.items():
        if any(p in low for p in prefixes):
            return fam
    return None


def _family_asked(question: str) -> str | None:
    """Which measure family the question is ABOUT — the first one it names.

    Declaration order picked the wrong one whenever a second measure appeared inside a
    FILTER rather than as the thing being measured. "How much have we SPENT buying items
    that are never SOLD" was read as a sales question, so a correct procurement answer was
    prefixed "There is no sales figure available at this level" — a disclosure that made a
    right answer look like a substitution. The measure a question is about is almost always
    the first one it mentions; a later one is usually qualifying the population.
    """
    low = (question or "").lower()
    best, best_at = None, len(low) + 1
    for fam, words in _FAMILY_WORDS.items():
        for w in words:
            at = low.find(w)
            if at >= 0 and at < best_at:
                best, best_at = fam, at
    return best



# A restatement of the measure substitution, which the engine has ALREADY emitted in code
# before the model's first token. Asked twice not to repeat it — once in the prompt, once
# more emphatically — the model wrote it anyway both times, because an instruction is a
# preference. Two stacked apologies before any number is a worse answer than one.
_SENTENCE_END = re.compile(r"(?<!\d)\.(?:\s|$)")

_REDUNDANT_OPENER = re.compile(
    r"^\s*there (?:is|are) no [^.]*?\b(figure|data|breakdown|series|trend)s?\b[^.]*\."
    r"(?:\s*what follows is[^.]*\.)?\s*", re.I)


def _drop_redundant_opener(text: str) -> str:
    """Remove a leading 'there is no X figure ...' sentence when the answer then gives one.

    Only when SOMETHING SUBSTANTIVE FOLLOWS. The sentence is a real answer when it is the
    whole answer — some questions genuinely have no data — so stripping it unconditionally
    would delete the finding. It is false when the very next line reports the figure it just
    denied, which is what happened the moment sales_by_material_month existed: "There is no
    monthly sales figure for Keytruda; what follows is monthly revenue. Revenue fell from
    ₹9.68 Cr in December 2025 to ₹7.92 Cr in May 2026."
    """
    stripped = _REDUNDANT_OPENER.sub("", text or "", count=1)
    if stripped == (text or ""):
        return text or ""
    rest = stripped.strip()
    # a figure, or a real paragraph, means the denial was wrong — drop it
    if re.search(r"\d", rest) or len(rest) > 80:
        return stripped
    return text or ""

def _measure_disclosure(question: str, findings: list[dict], primary: dict | None = None) -> str:
    """Say so, in code, when the answer is about a DIFFERENT measure than was asked for.

    When the evidence for a SALES question turns out to be PURCHASING — a hospital's monthly
    sales, say, which no sales table carries — that substitution is legitimate and useful.
    Silently labelling the result "Sales Trend" is not, and it is a wrong answer however good
    the arithmetic. (An item's monthly sales DO exist, in sales_by_material_month, and then
    nothing is substituted and this stays silent.) The synthesis prompt has asked for this
    disclosure since the first version and the model supplies it perhaps half the time, which
    is exactly the reliability a prompt gives you. Plant->Hospital taught the same lesson
    twice; this is the third.
    """
    asked = _family_asked(question)
    if not asked:
        return ""
    # Judge the HEADLINE, not every table touched. A turn that reads the sales total for
    # context and builds its monthly series from purchasing was staying silent, because
    # "sales" appeared somewhere in the turn — while the number in the first sentence,
    # the one the reader takes away, was purchasing all along.
    if primary is not None:
        fam = _family_of_table(primary.get("sql", ""))
        if not fam or fam == asked:
            return ""
        got = fam
    else:
        used = {f for f in (_family_of_table(x.get("sql", "")) for x in findings) if f}
        if not used or asked in used:
            return ""
        got = " and ".join(sorted(used))
    return (f"There is no {asked} figure available at this level for what you asked; "
            f"what follows is {got.upper()}.\n\n")


_VALUE_KEYS = {"value", "total", "share_pct", "change_pct_first_to_last",
               "swing_pct_trough_to_peak", "top1_share_pct", "top3_share_pct"}


def _format_derived(derived: list[dict]) -> list[dict]:
    """Render every derived number in the unit its measure is actually in."""
    def walk(node, kind):
        if isinstance(node, dict):
            # "_pct" ANYWHERE in the key, and tested first: `change_pct_first_to_last`
            # does not END with _pct, so it fell through to the money branch and a −3.54%
            # change rendered as "₹-4".
            return {k: (_fmt(v, "pct") if "_pct" in k and isinstance(v, (int, float))
                        else _fmt(v, kind) if k in _VALUE_KEYS and isinstance(v, (int, float))
                        else walk(v, kind))
                    for k, v in node.items()}
        if isinstance(node, list):
            return [walk(x, kind) for x in node]
        return node

    out = []
    for d in derived:
        kind = _kind(str(d.get("measure") or ""), [{}])
        if kind in ("id", "text"):
            kind = "num"
        out.append(walk(d, kind))
    return out


# Which column names satisfy a requested grain. "Which products move the most units"
# answered "M070-STATIONARY" — a CATEGORY — and "which manufacturer sells most" answered
# from purchasing. The question says what it wants broken down by; a finding that cannot
# provide it is context, never the headline.
_GRAIN_COLUMNS = {
    # `name` is deliberately NOT here. The units-per-SKU KPI has a column literally called
    # `name` holding CATEGORY labels, so accepting it let "which products move the most
    # units" answer "M070-STATIONARY" and still pass the grain check.
    "material":     re.compile(r"^(material|material_id|material_desc|generic_name|item|sku)$", re.I),
    "hospital":     re.compile(r"^(hospital|plant|plant_name|site)$", re.I),
    "vendor":       re.compile(r"^(vendor|vendor_name|vendor_code)$", re.I),
    "manufacturer": re.compile(r"^(manufacturer|manufacturer_desc)$", re.I),
    "category":     re.compile(r"^(category|material_group|major_group_desc|minor_group_desc|group|name)$", re.I),
    "month":        re.compile(r"^(month|month_name|period|posting_date|year)$", re.I),
    "department":   re.compile(r"^(department|department_name|cost_ctr|costcenter)$", re.I),
}


def _serves_grain(res: dict, grain: str) -> bool:
    pat = _GRAIN_COLUMNS.get(grain)
    if not pat:
        return True
    return any(pat.match(c) for c in (res.get("columns") or []))


def _num_tokens(text: str) -> set[str]:
    return {t.replace(",", "") for t in re.findall(r"\d[\d,]*\.?\d*", text or "")}


# ── the loop ─────────────────────────────────────────────────────────────────
def answer(query: str, history: list | None = None, context: dict | None = None):
    """One question, answered.

    `context` is the dashboard page the user is looking at (page, section, view, month,
    plant, a few filters; app/ai/page_context.py keeps only whitelisted values). It becomes
    one line in the frame, plan and worker prompts, as defaults for the Jun–Aug report KPIs
    only.

    This wrapper is where a retry would go, and the docstring below is kept because the
    measurement is worth more than the idea. See the note at the final yield in
    _answer_once: re-running a flagged answer and preferring the unflagged one cost three
    points across the full bank.

    ORIGINAL REASONING, WHICH WAS WRONG:

    A three-run measurement of the whole bank found that NOT ONE case fails all three times.
    Every question is answered correctly sometimes, so the residual error is variance
    between runs, not missing knowledge. That is only fixable if a bad run can be RECOGNISED,
    and it can: the failing run in a six-case probe came back `flagged`, from the critic, the
    corroborator or the answer gate.

    Flagged also fires on runs that were fine — but for a retry that asymmetry is the right
    way round. A false alarm costs a second attempt; a missed one costs a wrong answer. So a
    flagged answer is re-run once and the UNFLAGGED result preferred, with no judgement about
    content: if the second attempt is clean it wins, if both are flagged the first stands.
    """
    yield from _answer_once(query, history, context)


def _tool_text(name: str, out: dict) -> str:
    """A tool result as the worker reads it.

    get_kpi gets its figures formatted first and a larger budget. A raw KPI payload cut at
    2,600 characters lost its totals and every site after the first, and its rupees arrived
    as floats for the model to convert itself — the path to the 10x errors. Formatted, the
    Jun–Aug report payloads are under 4,000 characters by design.
    """
    if name == "get_kpi":
        return tools.compact(tools.kpi_for_model(out), limit=4000)
    return tools.compact(out)


def _answer_once(query: str, history: list | None = None, context: dict | None = None):
    """The pipeline itself. Same generator contract as orchestrator.answer."""
    if not llm.has_key():
        yield {"type": "answer", "text": "Deep analysis needs AZURE_OPENAI_API_KEY to be set.",
               "verified": None, "options": []}
        yield {"type": "done"}
        return

    cl = llm.client()
    hist = "\n".join(f"{m.get('role')}: {m.get('content')}" for m in (history or [])[-6:])
    findings: list[dict] = []
    queries: list[dict] = []
    entity_tokens: list[str] = []
    # The page the user is on, said once to every prompt that decides what to fetch. Built by
    # page_context from whitelisted values and fixed wording, the same sentence fast mode
    # uses: the browser's own labels never reach the prompt.
    page_note = page_context.context_line(context)
    page_prefix = f"PAGE CONTEXT: {page_note}\n\n" if page_note else ""
    # Created BEFORE the footprint block, which appends to it. It used to be created after,
    # so a quoted name that is not a product ("MSD") raised UnboundLocalError inside that
    # block's try, the except swallowed it, and the frame step lost both the footprint and
    # the "this is NOT a product" rule.
    lessons: list[str] = []
    lesson_lock = Lock()
    # Read here, on the turn's own thread: the workers below run on pool threads, which do
    # not see the turn's context variables, so they share this one object instead.
    turn_stop = TURN_STOP.get()

    # ── PHASE 1 · FRAME ──────────────────────────────────────────────────────
    yield {"type": "step", "text": "Framing the question"}
    footprint = ""
    fp_counts: dict = {}
    m = re.search(r'"([^"]{3,60})"|“([^”]{3,60})”', query)
    if m:
        name = (m.group(1) or m.group(2) or "").strip()
        try:
            fp = warehouse.item_footprint(name)
            for row in (fp.get("matches") or [])[:1]:
                for k in ("material", "material_desc"):
                    v = str(row.get(k) or "").strip()
                    if v:
                        entity_tokens.append(v)
                        entity_tokens += re.findall(r"[A-Za-z]{4,}", v)[:2]
            fp_counts = fp.get("footprint") or {}
            if fp.get("probably_not_an_item") and fp.get("also_found_in"):
                where = ", ".join(f"{e['table']}.{e['column']} ({e['rows']:,} rows)"
                                  for e in fp["also_found_in"][:3])
                lessons.append(f"'{name}' is NOT a product — it is held in {where}. Filter that "
                               f"column, not material_desc. Any item-name match on it is a "
                               f"coincidental substring.")
            footprint = json.dumps(fp)[:1800]
            yield {"type": "sql", "purpose": f"footprint of “{name}”",
                   "sql": f"-- lookup_item('{name}')", "rows": fp.get("match_count", 0)}
        except Exception:
            pass

    # The user's vocabulary is not the schema's. Seeded before anything is framed, because
    # a missing synonym gets reported as missing DATA.
    lessons.extend(capability.vocabulary())
    # what ONE ROW means: COUNT(*) on a material-per-site table is not an item count
    lessons.extend(capability.grain_notes())

    # TYPED RESOLUTION, before anything is framed or planned. find_value() below says
    # WHERE a literal lives; this says WHAT IT IS — a drug, a city, a manufacturer, a
    # category — and what the question is measuring. Naming the things first is the step a
    # human never skips and this engine had no equivalent of.
    requested_grains: list[str] = []
    requested_measures: list[str] = []
    try:
        from app.ai import resolve as _resolve
        _rb = _resolve.brief(query)
        if _rb:
            lessons.append(_rb)
            _r = _resolve.resolve(query)
            requested_grains = _r.get("grains") or []
            requested_measures = _r.get("measures") or []
            # bind every confidently-typed entity so a query claiming to be about it must
            # actually reference it
            entity_tokens.extend(e["text"] for e in _r["entities"] if e.get("exact"))
            entity_tokens.extend(_r["cities"])
            # NOT bound: one-member families. Binding them looked right — the brief calls
            # "keytruda" an identification — and it made missing_entity_scope reject every
            # query that did not name the item, including the ones that legitimately search
            # with LIKE. Two questions that had been answering correctly started returning
            # "I couldn't establish anything". Measured, reverted, and left here as a note:
            # the entity IS under-enforced for families, but total failure is worse than an
            # unscoped figure, and the fix has to come from the query side, not this list.
    except Exception:
        pass

    # RESOLVE THE ENTITIES THE QUESTION NAMES, whatever kind they are.
    #
    # Entity binding only ever triggered on a QUOTED item, so "Bangalore", "MSD" and vendor
    # names bound nothing and any query could claim to be about them. Asked for the top
    # selling drugs in Bangalore, the engine returned "KEYTRUDA ₹16.37 Cr in Bangalore
    # hospitals" — and on the previous run ₹10.78 Cr — for a filter that cannot exist:
    # a city lives only in dim_plant.plant_name, which shares no rows with the sales tables.
    #
    # find_value() already knows where any literal lives. Using it on the capitalised words
    # of the question binds every entity kind, not just materials.
    resolved_where: dict[str, list[str]] = {}
    for cand in dict.fromkeys(re.findall(r"\b[A-Z][A-Za-z]{3,}\b", query)):
        if cand.lower() in _STOPWORDS:
            continue
        try:
            hits = tools.find_value(cand).get("found_in") or []
        except Exception:
            continue
        if hits:
            resolved_where[cand] = [f"{h['table']}.{h['column']}" for h in hits[:4]]
    if resolved_where:
        # NOTE them, but do NOT bind them. Binding every capitalised word bound the word
        # "Rank" — capitalised only because it starts the sentence — and then rejected every
        # query that failed to mention it, so "Rank our hospitals by sales revenue" returned
        # "I couldn't establish anything". Binding is now done from resolve.py, which types
        # what it finds and ignores verbs and question words. A lesson saying "'Bangalore' exists only in
        # dim_plant.plant_name" was read past, and the engine still reported "KEYTRUDA
        # ₹10.78 Cr in Bangalore hospitals" from a sales table a city cannot reach. Adding
        # the names to entity_tokens makes missing_entity_scope REJECT any query that does
        # not reference them, so a sales query claiming to be city-filtered cannot run at
        # all — which is the only way this stops being a matter of the model's attention.
        for name, places in resolved_where.items():
            lessons.append(f"'{name}' exists ONLY in {', '.join(places)} — any figure claimed to be "
                           f"about it must come from a query that filters one of those columns. "
                           f"If the measure you need is in a table that cannot reach it, say so.")

    frame = llm.ask_json(
        cl, role="frame",
        system=("You frame analytics questions against a fixed warehouse. You are given the REAL "
                "schema — never assume a table or column that is not listed.\n\n"
                "VOCABULARY — the user's words are not the schema's:\n- "
                + "\n- ".join(capability.vocabulary())
                + "\n\nANSWER SHAPES (pick the one this question really is):\n" + shapes.catalog()
                + "\n\nCANONICAL METRICS (kpi_key — the dashboard's own calculations):\n"
                + ", ".join(tools.kpi_keys())
                + "\n\n" + capability.brief()),
        user=(f"{page_prefix}Question: {query}\n\nRecent conversation:\n{hist}\n\n"
              f"Item footprint:\n{footprint}"),
        schema_hint=schemas.FRAME)

    # The frame agent's "answerable" verdict is ADVISORY and is deliberately NOT a veto.
    # Asked whether vendor-concentration risk was answerable it said no — while the data to
    # answer it sat in kpi_vendor_volume. A model's opinion about the data is worth less
    # than the data, so the investigation runs and the honest "can't answer this" is
    # reported only if every line of enquiry actually comes back empty (below).
    blocked_reason = frame.get("blocked_reason") if frame.get("answerable") is False else ""

    fam = frame.get("entity_family")
    cap_brief = capability.brief(fam if fam in capability.ENTITY_FAMILIES else None)

    # ── PHASE 2 · PLAN ───────────────────────────────────────────────────────
    # ── PHASE 3 · INVESTIGATE (parallel) ─────────────────────────────────────
    # A LESSON BOARD shared by every worker.
    #
    # An analyst who discovers that sales_by_material has no month column does not
    # rediscover it for the next question — and neither should six agents running in
    # parallel. Each worker writes what it learned about the SHAPE of the data here, and
    # every later worker reads it. One worker's dead end becomes everyone's starting
    # knowledge, which is the cheapest accuracy win in the engine.

    # SEED the board with what the schema already proves, before any worker spends a step
    # discovering it. Four workers independently hunted for a monthly sales grain and
    # tunnelled into forecast_sales; which sales tables carry time is derivable from
    # information_schema in one pass and is exactly the knowledge they needed.
    # Deterministic facts should never cost a model call.
    # GROUND TRUTH FOR THIS ITEM, not a generalisation. lookup_item already counts the
    # rows this material has in EVERY table — and the planner was never shown it, so it
    # planned a "monthly consumption trend" for an item with zero consumption rows
    # (KEYTRUDA is billed-only; fact_consumption and kpi_units_consumed are both 0 while
    # fact_po has 462 and kpi_monthly_purchase_value has 108). A generic lesson said "use
    # purchasing or consumption" and it picked the empty one. Per-item counts remove the
    # guess entirely.
    if fp_counts:
        have = sorted(((t, n) for t, n in fp_counts.items() if n), key=lambda x: -x[1])
        none = sorted(t for t, n in fp_counts.items() if not n)
        if have:
            lessons.append("FOR THIS EXACT ITEM, tables that HAVE rows (row counts): "
                           + ", ".join(f"{t}({n})" for t, n in have[:14]))
        if none:
            lessons.append("FOR THIS EXACT ITEM these tables are EMPTY — never plan against "
                           "them: " + ", ".join(none[:12]))

    try:
        _fam = frame.get("entity_family") if isinstance(frame, dict) else None
        _prof = capability.profile(_fam if _fam in capability.ENTITY_FAMILIES else None)
        _timed = sorted(e["table"] for e in _prof["tables_with_time"])
        _sales_no_time = sorted(e["table"] for e in _prof["tables"]
                                if e["table"].startswith("sales") and not e["time"])
        if _timed:
            lessons.append("Tables carrying BOTH this entity and a time column: " + ", ".join(_timed[:14]))
        # structural traps discovered from the data, not asserted — e.g. the two hospital
        # code systems that look interchangeable and share zero rows
        for _note in capability.joinability():
            lessons.append(_note)
        if _sales_no_time:
            lessons.append("These sales tables have NO time/month column, so no trend can come "
                           "from them: " + ", ".join(_sales_no_time))
        # Checked against the schema, not asserted. This was a fixed sentence — "there is no
        # material-by-month SALES grain" — given to every plan, while two lines up the derived
        # list named sales_by_material_month as carrying both the item and time. The planner
        # believed the sentence, and "sales trend of keytruda" came back as purchasing or as
        # "no monthly breakdown".
        if "sales_by_material_month" in capability.schema():
            lessons.append("Monthly SALES for an item or category come from "
                           "sales_by_material_month (period 'YYYY-MM', material, material_desc, "
                           "material_group, revenue, cost, qty): SUM(revenue) … GROUP BY period "
                           "ORDER BY period. Purchasing and internal consumption are different "
                           "events — use them only if asked, and name them.")
        else:
            lessons.append("There is no material-by-month SALES grain in this warehouse. Monthly "
                           "figures for an item exist only for PURCHASING (fact_po, fact_grn, "
                           "mart_procurement, kpi_monthly_purchase_value) and CONSUMPTION "
                           "(fact_consumption, kpi_units_consumed). Use one of those and say which.")
    except Exception:
        pass

    shape_name = (frame.get("shape") or "lookup").strip().lower()
    shape = shapes.get(shape_name)
    slot_spec = "\n".join(
        f"- {sl['id']} ({'REQUIRED' if sl.get('required') else 'optional'}): {sl['need']}"
        for sl in shape["slots"])
    yield {"type": "step", "text": f"Planning the investigation ({shape_name})"}
    plan = llm.ask_json(
        cl, role="plan",
        system=("You plan an analytics investigation. This question needs a "
                f"'{shape_name}' answer, which owes the reader: {shape['answer_must']}.\n\n"
                f"SLOTS TO FILL:\n{slot_spec}\n\n"
                "Each sub-question fills one slot and must be answerable by ONE query. Do not "
                "add sub-questions that only restate the question or re-fetch an identifier "
                "you already have.\n\n"
                # The workers had this and the planner did not, so it kept planning around a
                # grain the warehouse does not have — "monthly sales revenue for item X" —
                # and every worker then failed the same way. A plan made in ignorance of what
                # the data can do is why the whole turn came back empty.
                "WHAT THIS DATA CAN AND CANNOT DO — plan within it:\n- "
                + "\n- ".join(lessons) + "\n\nSCHEMA:\n" + cap_brief),
        user=f"{page_prefix}Question: {query}\n\nFraming: {json.dumps(frame)[:600]}",
        schema_hint=schemas.PLAN)
    subs = (plan.get("sub_questions") or [])[:MAX_SUBQUESTIONS]
    if not subs:
        subs = [{"id": "q1", "question": query, "why": "direct", "table": ""}]
    # CANONICAL FIRST. If a dashboard metric already answers this, take its figure before
    # any SQL is written. "How much stock is expiring in 90 days" was being re-derived as
    # `expiry_date <= today + 90` — which silently includes stock that expired MONTHS ago
    # and returned 101,005 units against the canonical 45,223. A chatbot that disagrees
    # with the dashboard is worse than one that says nothing, and the definition of
    # "expiring" lives in exactly one place.
    # Deterministic first, the model's suggestion only as a fallback.
    canonical_totals: dict = {}
    kpi_key = capability.kpi_for(query) or (frame.get("kpi_key") or "").strip()
    # THE JUN–AUG REPORTS NEED ARGUMENTS. Called bare, a report answers for the latest month
    # and every hospital, and a canonical finding owns the headline — so "compliance at HCG
    # KR in July" would be answered for August, network-wide, with full authority. When the
    # question (or the page the user is on) names a month, a hospital or a cut, the workers
    # call get_kpi with those arguments instead. A sales question is never a report question.
    if kpi_key and tools.kpi_entry(kpi_key).get("needs"):
        if capability.mentions_sales(query):
            kpi_key = ""
        elif capability.names_report_scope(query) or page_context.sets_report_scope(context):
            lessons.append(f"{kpi_key} is a <<REPORTS>> report: call get_kpi('{kpi_key}') WITH "
                           f"the month, hospital and other arguments the question or the page "
                           f"names. Called bare it answers for the latest month and every "
                           f"hospital.")
            kpi_key = ""
    if kpi_key and kpi_key in tools.kpi_keys():
        yield {"type": "step", "text": f"Taking the canonical figure for {kpi_key}"}
        out = tools.get_kpi(kpi_key, question=query)
        if out.get("canonical"):
            res = _kpi_rows(out)
            # THE SAME HOLE, AGAIN. Canonical findings are built here rather than through
            # investigate(), so every guard wired into investigate's return skipped them —
            # first the scope checks, now the placeholder withdrawal. "The largest spend
            # category is Uncategorized" came back one run after that guard was verified
            # passing, because the row arrived by this path and was never inspected.
            sanity.sink_placeholders(res)
            if res.get("row_count"):
                findings.append({"sub": {"id": "kpi", "question": f"canonical {kpi_key}"},
                                 "sql": f"-- get_kpi('{kpi_key}')", "res": res, "canonical": True,
                                 "purpose": f"{kpi_key} (the dashboard's own calculation)"})
                queries.append({"purpose": f"{kpi_key} (canonical)", "sql": f"-- get_kpi('{kpi_key}')",
                                "rows": res["row_count"]})
                yield {"type": "sql", "purpose": f"{kpi_key} (canonical)",
                       "sql": f"-- get_kpi('{kpi_key}')", "rows": res["row_count"]}
                # still single-threaded here, and _note_lesson is defined further down
                lessons.append(f"The canonical {kpi_key} figure is already retrieved — quote "
                               f"it, do not recompute it in SQL.")
                # The summary block often holds the very fact the question asks for —
                # vendor-volume-contribution carries top1/top5/top10 concentration shares
                # that no SQL needs to rediscover.
                _tot = ((out.get("payload") or {}).get("data") or {}).get("totals")
                if isinstance(_tot, dict) and _tot:
                    # FORMAT THEM. Handed the raw float 604679341.2 the model wrote
                    # "₹604.68 Cr" — a clean 10x overstatement of ₹60.47 Cr, because it
                    # divided by 1e6 instead of 1e7. Fast mode learned this exact lesson
                    # (see _format_kpi_payload and its regression test: ₹300.21 Cr printed
                    # for ₹30.02 Cr); every number handed to the model must already be in
                    # the form it should quote, so it never has to convert anything.
                    _dp = 2 if _is_report(out.get("payload")) else 1
                    _flat = {k: (_fmt(v, _kind(k, [{k: v}]), _dp) if isinstance(v, (int, float)) else v)
                             for k, v in _tot.items() if isinstance(v, (int, float, str))}
                    if _flat:
                        lessons.append(f"Canonical {kpi_key} headline figures (authoritative, "
                                       f"quote directly): "
                                       f"{json.dumps(_flat, default=str, ensure_ascii=False)[:400]}")
                        canonical_totals = {"canonical_metric": kpi_key, "totals": _flat}

    yield {"type": "step", "text": f"Investigating {len(subs)} lines of enquiry"}


    def _note_lesson(text: str) -> None:
        t = (text or "").strip()
        if not t:
            return
        with lesson_lock:
            if t not in lessons and len(lessons) < 24:
                lessons.append(t)

    def investigate(sub: dict, facts: str = "") -> dict:
        """One sub-question, worked the way a person works it: LOOK, then write.

        The previous version generated its final SQL in one shot from a static schema dump
        and had no way to check anything. It wrote `GROUP BY month` against three tables
        that have no month column — all three column lists were in its own prompt. It was
        not reasoning about the warehouse, it was completing a familiar pattern.

        This is a ReAct loop over tools.py: list, describe, sample, find the grain, find
        where a value lives, profile, run, LOOK at what came back, adjust. It ends when the
        model calls finish() with SQL that actually returned rows, or give_up() after
        genuinely checking. Steps are capped so a confused worker costs a bounded amount.
        """
        sys_prompt = (
            "You are a data analyst with direct access to the warehouse. Work like one.\n\n"
            "HARD RULE: never write a WHERE or GROUP BY on a column you have not SEEN, either "
            "in describe_table output or already in this conversation. If you are about to "
            "group by month, first call find_columns('month') and see which tables actually "
            "have one. Assuming a column exists because the question implies it is the single "
            "most common way to produce a confident wrong answer.\n\n"
            "METHOD: look before you write. If a query errors, read the error and change "
            "approach — never resubmit the same shape. If it returns 0 rows, use find_value or "
            "profile_column to find out why before concluding data is missing. If the grain you "
            "want does not exist, find the NEAREST grain that does and finish with that, saying "
            "plainly what you substituted. Sanity-check before finishing: do the row count and "
            "the magnitudes make sense?\n\n"
            "PREFER get_kpi. These are the dashboard's own calculations — correct by "
            "construction and already verified — so a metric taken from there needs no "
            "re-derivation and cannot disagree with what the user sees on their screen. "
            "Only write SQL for things no KPI covers. If you finish on a KPI, pass its key "
            "as the sql argument (e.g. \"-- get_kpi('near-expiry')\").\n\n"
            "Call finish() with the SQL that produced your answer, or give_up() once you have "
            "actually checked and the data cannot answer it.\n\n"
            "SCHEMA (a starting map — verify with describe_table, never trust it over what the "
            "tools return):\n" + cap_brief
            + ("\n\n" + capability.ontology_context() if capability.ontology_context() else ""))

        with lesson_lock:
            known = list(lessons)
        user = (f"{page_prefix}Original question: {query}\n"
                + (f"\nESTABLISHED FACTS (concrete values already found — use them, do not re-derive):\n{facts}\n" if facts else "")
                + ("\nWHAT OTHER ANALYSTS ALREADY LEARNED ABOUT THIS DATA:\n- " + "\n- ".join(known) + "\n" if known else "")
                + f"\nYour sub-question: {sub.get('question')}\nWhy it matters: {sub.get('why')}"
                + (f"\nSuggested starting table (a hint, not a constraint): {sub.get('table')}" if sub.get("table") else ""))

        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user}]
        ctx = {"entity_tokens": entity_tokens, "question": query}
        last_result = None
        last_sql = ""
        last_kpi = None          # a canonical KPI payload, flattened for presentation
        # Observed in the trace: find_value('KEYTRUDA 100MG INJ VIAL') called NINE times in
        # one worker, identical arguments, identical answer. A loop with no memory of what
        # it has already looked at spends its whole step budget re-looking. The cache is
        # the memory; the nudge is what breaks the cycle.
        seen_calls: dict[str, dict] = {}

        for _step in range(MAX_TOOL_STEPS):
            if turn_stop is not None and turn_stop.is_set():
                return {"sub": sub, "skipped": "the turn was stopped"}
            try:
                resp = llm.chat(cl, model=llm.model_for("sql"), temperature=0,
                                messages=msgs, tools=tools.SPECS, tool_choice="auto")
            except Exception as e:
                return {"sub": sub, "skipped": f"model error: {str(e)[:150]}"}
            m = resp.choices[0].message
            calls = getattr(m, "tool_calls", None) or []
            if not calls:
                if last_result is not None:
                    break
                msgs.append({"role": "user", "content":
                             "Do not answer in prose. Use the tools, then call finish() or give_up()."})
                continue

            msgs.append({"role": "assistant", "content": m.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name,
                                                      "arguments": c.function.arguments}} for c in calls]})
            stop = None
            for c in calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except Exception:
                    args = {}
                name = c.function.name

                if name == "finish":
                    sql = (args.get("sql") or last_sql).strip()
                    if sql.startswith("--") and last_kpi is not None:
                        _note_lesson(args.get("what_it_shows", "")[:180])
                        stop = {"sub": sub, "sql": sql, "res": last_kpi, "canonical": True,
                                "purpose": args.get("what_it_shows") or sub.get("question")}
                        break
                    if sql and (last_result is None or sql != last_sql):
                        last_result = tools.run_query(sql, entity_tokens, query)
                        last_sql = sql
                    if last_result and last_result.get("_full") is not None:
                        _note_lesson(args.get("what_it_shows", "")[:180])
                        stop = {"sub": sub, "sql": last_sql, "res": last_result["_full"],
                                "purpose": args.get("what_it_shows") or sub.get("question")}
                        break
                    msgs.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(
                        {"error": "that SQL returned no rows — you cannot finish on it"})})
                    continue

                if name == "give_up":
                    # YOU MAY NOT GIVE UP BEFORE LOOKING.
                    #
                    # The tool's own description says "call this only after LOOKING", and
                    # that is advice — the same kind of advice that has lost every time in
                    # this system. Asked "is Reliance a supplier or a manufacturer", the
                    # worker gave up having run ZERO queries, and the answer was "I couldn't
                    # establish anything" for a fact one lookup away: Reliance is in
                    # dim_material.manufacturer_desc and not in dim_vendor.
                    #
                    # An unanswerable question and an unattempted one produce the same
                    # sentence, and only one of them is honest. So looking is now a
                    # precondition, checked, not requested.
                    # LOOKING MEANS TRYING. The first version accepted describe_table as
                    # evidence, and a worker that reads a schema and concludes from it still
                    # produced "I couldn't establish anything" with ZERO queries run — the
                    # same sentence an unanswerable question gets. Reading the menu is not
                    # eating. A query that comes back empty IS evidence; a query never
                    # written is not.
                    if not any(k.startswith(("run_query", "get_kpi", "lookup_item"))
                               for k in seen_calls):
                        msgs.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(
                            {"error": "You have not RUN anything — describing a table is not "
                                      "trying it. give_up() reports a limit of the DATA and "
                                      "you have no evidence of one. Write the most obvious "
                                      "query you can and run it; if it returns nothing, THAT "
                                      "is evidence and you may give up citing it."})})
                        continue
                    _note_lesson(args.get("reason", "")[:180])
                    stop = {"sub": sub, "skipped": args.get("reason") or "gave up"}
                    break

                key = name + "|" + json.dumps(args, sort_keys=True, default=str)[:400]
                if key in seen_calls and name != "run_query":
                    msgs.append({"role": "tool", "tool_call_id": c.id, "content": _tool_text(
                        name, {**seen_calls[key],
                               "note": "You already called this with the same arguments. The "
                                       "answer has not changed. Use it and take a DIFFERENT "
                                       "next step."})})
                    continue
                out = tools.call(name, args, ctx)
                seen_calls[key] = {k: v for k, v in out.items() if not k.startswith("_")}
                if name == "get_kpi" and out.get("canonical"):
                    last_kpi = _kpi_rows(out)
                    sanity.sink_placeholders(last_kpi)
                    last_sql = f"-- get_kpi('{args.get('key')}')"
                if name == "run_query":
                    last_sql = args.get("sql", "")
                    if out.get("_full") is not None:
                        last_result = out
                    elif out.get("error"):
                        err = str(out["error"])
                        if "not found in FROM clause" in err or "does not have a column" in err:
                            tbl = re.search(r"FROM\s+([A-Za-z_][A-Za-z0-9_]*)", last_sql or "", re.I)
                            col = re.search(r'column "?([A-Za-z_][A-Za-z0-9_]*)"?', err)
                            if tbl and col:
                                _note_lesson(f"{tbl.group(1)} has NO '{col.group(1)}' column")
                if name == "describe_table" and out.get("columns"):
                    _note_lesson(f"{out['table']} columns: " + ", ".join(x["name"] for x in out["columns"])[:170])
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": _tool_text(name, out)})
            if stop:
                return stop

        if last_result is not None and last_result.get("_full") is not None:
            # Check the arithmetic before the result is allowed to be evidence. A number
            # that cannot be true is worse than no number, because it reads as an answer.
            full = last_result["_full"]
            # An unnamed bucket is demoted IN THE ROWS, not just warned about. The warning
            # was there and "our biggest spend category is Uncategorized, ₹173.31 Cr" was
            # written anyway — whatever reads the first row has to see a real category.
            sanity.sink_placeholders(full)
            return {"sub": sub, "sql": last_sql, "res": full,
                    "purpose": sub.get("question"),
                    "warnings": sanity.check(last_sql, full)}
        return {"sub": sub, "skipped": "ran out of steps without a usable result"}


    def _evidence(fs):
        out = []
        for f in fs:
            block = (f"[{f['sub'].get('id','?')}] {_hospitalise(f['purpose'])}\n"
                     f"{_compact(f['res'], sql=f.get('sql') or '')}")
            for w in f.get("warnings") or ():
                block += f"\n!! {w}"
            if (f.get("res") or {}).get("coverage_note"):
                block += f"\n!! {f['res']['coverage_note']}"
            if (f.get("res") or {}).get("excluded_note"):
                block += f"\n!! {f['res']['excluded_note']}"
            out.append(block)
        return "\n\n".join(out)

    def _source_words(fs) -> str:
        """The verbs the evidence licenses, from the tables it was actually read out of."""
        tabs = {t for f in fs for t in re.findall(r"\bFROM\s+([A-Za-z_]\w*)|\bJOIN\s+([A-Za-z_]\w*)",
                                                  f.get("sql") or "") for t in (t if isinstance(t, tuple) else (t,)) if t}
        return resolver.source_vocabulary(sorted(tabs))

    def _impossible(f) -> bool:
        return any(w.startswith("IMPOSSIBLE") for w in f.get("warnings") or ())

    # TWO WAVES. Everything that stands alone runs first and in parallel; what depends on
    # knowing a specific entity runs second, with the first wave's results handed to it as
    # concrete values. This is the difference between "what is the top vendor's lead time"
    # being unanswerable and being one query.
    wave1 = [s for s in subs if not (s.get("needs") or "").strip()] or subs
    wave2 = [s for s in subs if s not in wave1]

    def run_wave(batch, facts=""):
        done = []
        with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
            futs = [pool.submit(investigate, s, facts) for s in batch]
            for fut in as_completed(futs):
                try:
                    done.append(fut.result())
                except Exception:
                    pass
        return done

    for out in run_wave(wave1):
        if out.get("res") is not None:
            findings.append(out)
            queries.append({"purpose": out["purpose"], "sql": out["sql"], "rows": out["res"]["row_count"]})
            yield {"type": "sql", "purpose": out["purpose"], "sql": out["sql"], "rows": out["res"]["row_count"]}
        else:
            yield {"type": "step", "text": f"Ruled out: {out['sub'].get('question','')[:60]}"}

    if wave2:
        facts = "\n\n".join(
            f"{f['purpose']}:\n{_compact(f['res'], 10, sql=f.get('sql') or '')}" for f in findings)
        yield {"type": "step", "text": f"Following the {len(wave2)} dependent question(s)"}
        for out in run_wave(wave2, facts):
            if out.get("res") is not None:
                findings.append(out)
                queries.append({"purpose": out["purpose"], "sql": out["sql"], "rows": out["res"]["row_count"]})
                yield {"type": "sql", "purpose": out["purpose"], "sql": out["sql"], "rows": out["res"]["row_count"]}
            else:
                yield {"type": "step", "text": f"Ruled out: {out['sub'].get('question','')[:60]}"}

    # DIRECT FALLBACK. If decomposition produced nothing, answer the question ITSELF
    # before declaring it unanswerable. This is what a person does when their plan falls
    # apart: they stop planning and just write the obvious query.
    #
    # Without it the engine reported "I couldn't establish anything" for "what is our
    # single biggest selling product?" — one ORDER BY over one table — and claimed no
    # table links hospitals to inventory value while fact_inventory carries plant and
    # total_cost. Both were failures of the PLAN, reported as limits of the DATA, which is
    # the most damaging thing this system can do: it teaches the user their data is worse
    # than it is.
    if not findings:
        yield {"type": "step", "text": "Answering it directly instead"}
        direct = investigate({"id": "direct", "question": query,
                              "why": "answer the question as asked, without decomposing it",
                              "table": ""})
        if direct.get("res") is not None:
            findings.append(direct)
            queries.append({"purpose": direct["purpose"], "sql": direct["sql"],
                            "rows": direct["res"]["row_count"]})
            yield {"type": "sql", "purpose": direct["purpose"], "sql": direct["sql"],
                   "rows": direct["res"]["row_count"]}
            evidence = _evidence(findings)

    if not findings:
        text = ((f"That isn't answerable from this data. {blocked_reason}" if blocked_reason else
                 "I couldn't establish anything solid enough to report — every line of enquiry "
                 "either hit a table that can't answer it or returned nothing.")
                + " Try narrowing the question to a specific item, site or period.")
        # A limit of the DATA claimed after zero queries is a limit of the ATTEMPT, and the
        # two produce the same sentence. Say which this was, rather than letting the reader
        # assume their warehouse is the problem.
        if not queries:
            text += (" I did not manage to run a single query on this, so treat it as a gap "
                     "in the attempt rather than proof the data cannot answer it.")
        for ch in text:
            yield {"type": "answer_delta", "text": ch}
        yield {"type": "answer", "text": text, "verified": "flagged", "options": []}
        yield {"type": "done"}
        return

    # Evidence is RESULTS, never the query that produced them. Putting SQL in here is why
    # the brief said "this purchasing data is grouped by year, month, and hospital" and
    # offered "the material ID for Keytruda is 101313" as a driver: given a query, a writer
    # describes the query. The SQL is provenance for the reader (the "N queries run"
    # disclosure), not context for the author.
    evidence = _evidence(findings)

    # ── PHASE 4 · CORROBORATE (different model, different route) ─────────────
    yield {"type": "step", "text": "Re-deriving the key figures independently"}
    corroborations = []
    primary = findings[0]
    _onto_ctx = capability.ontology_context()
    got = llm.ask_json(
        cl, role="corroborate",
        system=("You independently CHECK a figure another analyst produced. Compute the same "
                "quantity a DIFFERENT way — a different table, or a sum of parts instead of a "
                "stored total. Do not copy their query.\n\nSCHEMA:\n" + cap_brief
                + ("\n\n" + _onto_ctx if _onto_ctx else "")),
        user=f"Their query:\n{primary['sql']}\n\nTheir result:\n{_compact(primary['res'], 8)}",
        schema_hint=schemas.CORROBORATE)
    alt_sql = (got.get("sql") or "").strip()
    if alt_sql:
        try:
            # THROUGH THE SAME GUARDS AS THE PRIMARY. This used to call warehouse.run_sql
            # directly with only a scope check, so the query that sits in judgement over the
            # answer was the one query in the system subject to none of the rules — free to
            # join the disjoint hospital codes, sum a non-additive measure, or return the
            # single all-NULL row that reads as a figure and is not. A corroboration that
            # breaks a data-integrity rule is not a second opinion, and letting one contradict
            # a correct answer is worse than having no corroboration at all.
            # INTEGRITY ONLY. A corroboration recomputes one figure a different way, so the
            # question-conformance checks — which ask whether the SQL answers the USER'S
            # question — reject it by design. Applying them cost three quarters of all
            # corroborations and left the engine with no second opinion on most answers.
            alt = tools.run_query(alt_sql, entity_tokens, query, conformance=False)
            if alt.get("error"):
                # Discarded, and deliberately NOT recorded as disagreement. "I could not
                # check this" and "I checked and it conflicts" are different facts.
                alt = {}
            if alt.get("row_count"):
                a, b = _num_tokens(_compact(primary["res"], 8)), _num_tokens(_compact(alt, 8))
                agreed = bool(a & b)
                # Keep the raw figures, not just the boolean. `agreed` is any-shared-token,
                # which a year or a rank satisfies by accident; verifier.compare() reads the
                # magnitudes off these and can tell a real second derivation from a
                # coincidence. Recorded on every run so the signal can be scored offline.
                corroborations.append({"agreed": agreed, "sql": alt_sql, "rows": _compact(alt, 8),
                                       "nums": [sorted(a), sorted(b)]})
                queries.append({"purpose": "independent re-derivation", "sql": alt_sql,
                                "rows": alt["row_count"]})
                yield {"type": "sql", "purpose": "independent re-derivation", "sql": alt_sql,
                       "rows": alt["row_count"]}
        except Exception:
            pass

    # ── PHASE 5 · CRITIQUE ───────────────────────────────────────────────────
    yield {"type": "step", "text": "Trying to refute the finding"}
    crit = llm.ask_json(
        cl, role="critique",
        system=("You are an adversarial reviewer. Your job is to REFUTE, not to agree. Check: is "
                "every query scoped to what was asked? Is anything double counted? Is a dimension "
                "being used that the table does not carry? Does the conclusion actually follow "
                "from these rows? Default to refuted=false unless you can name a concrete defect."),
        user=f"Question: {query}\n\nEvidence:\n{evidence[:6000]}",
        schema_hint=schemas.CRITIQUE)

    gaps = llm.ask_json(
        cl, role="gaps",
        system="You find what an investigation did not check but should have.\n\nSCHEMA:\n" + cap_brief,
        user=f"Question: {query}\n\nChecked:\n" + "\n".join(f["purpose"] for f in findings),
        schema_hint=schemas.GAPS)
    open_gaps = (gaps.get("gaps") or [])[:3]
    if open_gaps:
        yield {"type": "step", "text": f"Following up {len(open_gaps)} unchecked angle(s)"}
        with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
            known = "\n\n".join(f"{f['purpose']}:\n{_compact(f['res'], 8)}" for f in findings[:4])
            more = [pool.submit(investigate, {"id": f"g{i}", "question": g.get("question", ""),
                                              "why": g.get("why_it_matters", ""),
                                              "table": g.get("table", "")}, known)
                    for i, g in enumerate(open_gaps)]
            for fut in as_completed(more):
                try:
                    out = fut.result()
                except Exception:
                    continue
                if out.get("res") is not None:
                    findings.append(out)
                    queries.append({"purpose": out["purpose"], "sql": out["sql"],
                                    "rows": out["res"]["row_count"]})
                    yield {"type": "sql", "purpose": out["purpose"], "sql": out["sql"],
                           "rows": out["res"]["row_count"]}
        evidence = _evidence(findings)

    # ── PHASE 6 · SYNTHESISE ─────────────────────────────────────────────────
    # Every number that requires arithmetic — direction, % change, peak, trough,
    # concentration, share — is computed HERE, from the rows, before the model writes a
    # word. It gets facts to explain rather than tables to describe, which is the
    # difference between "the trend shows variability across hospitals and months" and
    # "purchasing fell 68% from December to April, peaking in January".
    # When a canonical metric answered the question, derive ONLY from it. Otherwise the
    # headline has two sources competing for it and the model splices them: "101,005 units
    # valued at ₹39.70 L" took the quantity from a SQL re-derivation (which includes stock
    # that expired months ago) and the value from the canonical bands. The other findings
    # stay as EVIDENCE for the drivers; they just stop bidding for the headline figure.
    # A canonical metric owns the headline only when the question is ABOUT the whole
    # business. Asked "what is Vardhman's average lead time" the vendor-lead-time KPI
    # returns company-wide medians with no row for Vardhman — and because canonical
    # findings had been made to own the headline unconditionally, the answer became "there
    # is no lead time figure for Vardhman", for a vendor whose figure is 4.8 days. Same for
    # MSD's ₹47.57 Cr of sales. When a specific entity is named, the KPI is context; the
    # entity-scoped query is the answer.
    entity_specific = bool(entity_tokens)
    # A canonical KPI also loses the headline when it cannot answer at the grain asked for:
    # the units-per-SKU KPI returns CATEGORIES, so "which products move the most units"
    # came back "M070-STATIONARY".
    _want = (requested_grains or [None])[0]
    canonical_findings = [] if entity_specific else [
        f for f in findings if f.get("canonical") and (not _want or _serves_grain(f["res"], _want))]
    # A result that failed the arithmetic check is still shown as evidence, warning attached,
    # because the reader deserves to know a route was tried — but it may not become the
    # figure the brief leads with. ₹649.57 Cr of Bangalore procurement, against ₹478.27 Cr
    # of procurement that exists, was a JOIN fan-out that no wording could have caught.
    sound = [f for f in findings if not _impossible(f)]
    # The grain filter was applied only to CANONICAL findings, so when none of them served
    # the requested level the fallback quietly re-admitted everything — and "which products
    # move the most units" came back "M070-STATIONARY, 7,782,689 units", a category wearing
    # a product's answer. Preferring grain-serving findings here closes that door; the plain
    # `sound` list is still the last resort, because refusing to answer is worse.
    at_grain = [f for f in sound if _serves_grain(f["res"], _want)] if _want else sound
    # LAST RESORT AT THE RIGHT LEVEL. When nothing served the grain the question asked for,
    # falling through to `sound` let a CATEGORY answer a PRODUCT question — "the product
    # moving the most units is M070-STATIONARY". One more query at the correct level is
    # cheaper than a confidently wrong headline, and if it also fails the answer must SAY
    # it is reporting one level up rather than quietly doing so.
    if _want and not at_grain and not canonical_findings:
        yield {"type": "step", "text": f"Nothing answered at {_want} level — asking directly"}
        # Name the table. Left to choose, the retry called the SAME canonical KPI whose
        # `name` column holds CATEGORY labels — so "which products move the most units"
        # came back "M070-STATIONARY" for a third time. resolve knows which tables actually
        # carry this measure at this grain; hand one over rather than hope.
        _serving = ""
        try:
            _m = (requested_measures or [None])[0]
            _cands = resolver.grain_measure_tables(_m, _want) if _m else ()
            _serving = next((c.split(".", 1)[0] for c in _cands
                             if not c.split(".", 1)[0].startswith("kpi_")), "")
        except Exception:
            _serving = ""
        retry = investigate({
            "id": f"at_{_want}", "question": query, "table": _serving,
            "why": (f"answer at {_want.upper()} level specifically, with SQL — do NOT call "
                    f"get_kpi, whose rows for this metric are CATEGORIES, not {_want}s. "
                    f"A finding one level up is a different question: a category is not a "
                    f"product, a vendor is not a manufacturer."
                    + (f" Query {_serving} and group by the column naming the {_want}."
                       if _serving else ""))})
        if retry.get("res") is not None and _serves_grain(retry["res"], _want):
            findings.append(retry)
            sound.append(retry)
            at_grain = [retry]
            queries.append({"purpose": retry["purpose"], "sql": retry["sql"],
                            "rows": retry["res"]["row_count"]})
            yield {"type": "sql", "purpose": retry["purpose"], "sql": retry["sql"],
                   "rows": retry["res"]["row_count"]}
            evidence = _evidence(findings)
    derived = shapes.derive_all(shape_name, canonical_findings or at_grain or sound or findings)
    if canonical_totals:
        # A KPI's `totals` ARE the headline. Left only in the lesson board they were read
        # past, and the model summed the twelve category rows it could see instead —
        # ₹48.69 Cr of a top-12 breakdown reported as the total stock value of ₹60.47 Cr.
        derived.insert(0, {**canonical_totals,
                           "note": "These are the dashboard's own totals. Use them for the "
                                   "headline figure; do NOT sum the breakdown rows, which "
                                   "are a top-N slice and will undercount."})
    # FORMAT the derived numbers before the writer ever sees them. shapes.py works in raw
    # floats so it stays pure and testable, but handing those straight over produced
    # "sales started at 80,663,366" — a rupee figure written as a bare integer, in the very
    # block that exists to stop the model doing its own arithmetic. Everything it quotes
    # must already be in the form it should quote.
    derived_block = json.dumps(_format_derived(derived), default=str)[:3500] if derived else ""
    # the finding the headline rests on = the first one the shape could actually derive from
    primary_finding = next(
        (f for f in findings if any(d.get("from") == (f.get("purpose") or "")[:80] for d in derived)),
        findings[0] if findings else None)
    if derived:
        yield {"type": "step", "text": "Computing the movement"}
    yield {"type": "step", "text": "Writing the brief"}
    corr_note = ("An independent re-derivation AGREED with the headline figure."
                 if any(c["agreed"] for c in corroborations)
                 else ("An independent re-derivation DISAGREED — say so plainly and do not "
                       "present the figure as settled." if corroborations else
                       "No independent route existed to re-derive the headline figure."))
    crit_note = (f"A reviewer raised: {crit.get('problem')}" if crit.get("refuted") else
                 "A reviewer found no defect that changes the conclusion.")

    disclosure = _measure_disclosure(query, findings, primary_finding)
    if disclosure:
        yield {"type": "answer_delta", "text": disclosure}
    prose = disclosure
    pending = ""      # hold back a partial word so "plant" is never half-emitted
    # When the substitution has already been disclosed in code, hold the model's opening
    # sentence back until it can be inspected, and drop it if it merely says the same thing.
    # Always inspect the opening sentence. Gating this on `disclosure` meant that once the
    # data existed, the model could still open with "there is no monthly sales figure" and
    # then print the monthly figures underneath it, unchecked.
    opener_buf, opener_done = "", False
    for tok in llm.stream_text(
        cl, role="synthesise",
        system=("You are a hospital supply-chain analyst writing a short brief for an executive.\n"
                f"THIS ANSWER MUST: {shape['answer_must']}.\n"
                + (f"The question asks for this broken down by {requested_grains[0].upper()} — "
                   f"answer at that level. A category is not a product and a vendor is not a "
                   f"manufacturer; answering one level up is a different question.\n"
                   if requested_grains else "")
                + (_source_words(findings) + "\n" if _source_words(findings) else "")
                # The substitution has ALREADY been disclosed, in code, above your first
                # word. Saying it again produced two stacked and CONTRADICTORY prefixes:
                # "what follows is PURCHASING" immediately followed by "what follows is
                # monthly revenue", for the same numbers.
                + (f"ALREADY STATED — the reader has been told, before your first word: "
                   f"\"{disclosure.strip()}\" Do NOT repeat it, rephrase it, or contradict "
                   f"it. Those figures ARE that measure: name them accordingly and never "
                   f"call them something else. START WITH THE ANSWER — your first sentence "
                   f"must be the finding itself, never another \"there is no X figure\" "
                   f"line. The substitution has been disclosed; saying it twice buries the "
                   f"answer under two paragraphs of apology before a number appears.\n"
                   if disclosure else "")
                + "STRUCTURE: lead with the answer and its number; then WHAT DRIVES IT, ranked; then "
                "WHAT YOU RULED OUT; then the limits.\n"
                "NEVER state a percentage or a share unless that exact percentage appears in "
                "the DERIVED FACTS. Do not compute one from the rows: a query returns the rows it "
                "was asked for, not the whole company, so dividing a number by the rows beside it "
                "produces confident nonsense — '100% of procurement value from one vendor' when the "
                "real figure is 45.8%. If the derived facts carry no share, give the values alone.\n"
                "NEVER describe the data or the query. 'The data is grouped by year, month and "
                "hospital', 'the evidence provides', 'the material ID is 101313' — these are notes "
                "about plumbing, not findings, and they are the difference between an analyst and "
                "a search result. Every line must say something about the BUSINESS.\n"
                "WHAT YOU RULED OUT means a competing explanation you tested and rejected, with "
                "the figure that rejected it. It does not mean a limitation of the dataset — that "
                "belongs under limits.\n"
                "RULES:\n"
                "- Quote figures EXACTLY as formatted in the evidence. Never re-scale or recompute.\n"
                "- Cite the evidence block you took each figure from, as [id].\n"
                "- NAME THE MEASURE YOU ACTUALLY USED. If the question asked for one thing and the "
                "evidence only supports a related one — asked for SALES, evidence is PURCHASING; "
                "asked for revenue, evidence is quantity; asked for SALES by hospital per month, "
                "evidence is each hospital's <<SALES_MONTHS>>-month total — say so in the FIRST sentence, "
                "plainly: 'There is no monthly split by hospital; what follows is each "
                "hospital's six-month total.' If the evidence IS the measure asked for, never "
                "open with a sentence denying it. Never label a substitute with the name of the "
                "thing that was asked for. A brief headed 'Sales trend' that is actually "
                "procurement is a wrong answer, however good its numbers.\n"
                "- Say 'hospital', never 'plant'. No trailing rhetorical question.\n"
                "- If a line of enquiry was ruled out, say so — that is half the value.\n"
                "- Do not claim anything the evidence does not show."),
        user=(f"Question: {query}\n\n"
              + (f"DERIVED FACTS (computed from the rows — exact, use these for every claim "
                 f"about direction, change, peak, trough, share or concentration; do NOT "
                 f"recompute them):\n{derived_block}\n\n" if derived_block else "")
              + f"EVIDENCE (results only):\n{evidence[:8000]}\n\n"
              f"CORROBORATION: {corr_note}\nREVIEW: {crit_note}")):
        if not opener_done:
            opener_buf += tok
            # Wait for a REAL sentence boundary. "." alone is not one: "₹47.48 Cr" cut the
            # buffer at "47." and the stripper then ate the front of a genuine sentence,
            # emitting "48 Cr) and billed quantity (2,193)". A boundary is a period that is
            # not between two digits, followed by a space or the end of the text.
            #
            # Then wait for what FOLLOWS it. Judging on the opening sentence alone meant the
            # buffer was exactly "There is no monthly sales figure for Keytruda; what
            # follows is monthly revenue." with nothing after it — so the check that
            # protects a genuine no-data answer saw an empty remainder and kept the
            # sentence, immediately above the monthly figures it denied.
            _end = _SENTENCE_END.search(opener_buf)
            if (not _end or len(opener_buf) - _end.end() < 60) and len(opener_buf) < 400:
                continue
            kept = _drop_redundant_opener(opener_buf)
            opener_done, opener_buf = True, ""
            if not kept.strip():
                continue
            tok, pending = kept, ""
        pending += tok
        cut = max(pending.rfind(" "), pending.rfind("\n"))
        if cut >= 0:
            # chunks are cut at a space, so a rupee figure arrives whole and can be rescaled
            ready, pending = _rupees_in_scale(_hospitalise(pending[:cut + 1])), pending[cut + 1:]
            prose += ready
            yield {"type": "answer_delta", "text": ready}
    if opener_buf:                       # stream ended inside the opening sentence
        pending += _drop_redundant_opener(opener_buf)
    if pending:
        ready = _rupees_in_scale(_hospitalise(pending))
        prose += ready
        yield {"type": "answer_delta", "text": ready}

    # ── presentation ──────────────────────────────────────────────────────────
    # Which finding to SHOW is a real decision, and picking "the one with the most rows"
    # got it badly wrong: a KEYTRUDA sales question displayed the stock-change table —
    # the very evidence the brief had just explicitly RULED OUT — because it happened to
    # have thirteen rows. The evidence under an answer must be the evidence FOR it.
    #
    # So: prefer findings the synthesis actually leaned on (its [id] citations), then
    # plan order, and require a real measure — not an identifier column.
    cited = {m.group(1) for m in re.finditer(r"\[([A-Za-z]?\d+)\]", prose)}

    def _showable(f):
        res = f["res"]
        rows = res.get("rows") or []
        if len(rows) < 2:
            return None
        cols = res["columns"]
        cat = next((c for c in cols if _kind(c, rows) in ("text", "id")), None)
        val = next((c for c in cols if _kind(c, rows) in ("inr", "pct", "days", "num")), None)
        return (cat, val) if (cat and val) else None

    ranked = sorted(
        [f for f in findings if _showable(f)],
        key=lambda f: (0 if f["sub"].get("id") in cited else 1, findings.index(f)))

    # Prefer a finding that actually provides the grain the question asked for.
    want = (requested_grains or [None])[0]
    if want:
        matching = [f for f in ranked if _serves_grain(f["res"], want)]
        if matching:
            ranked = matching + [f for f in ranked if f not in matching]

    if ranked:
        best = ranked[0]
        res = _order_rows(best["res"])
        cat, val = _showable(best)
        # The chart's title is a title, not the analyst's note-to-self. `purpose` reads
        # "To calculate the stock change for 'keytruda 100mg INJ vial'" — an intention,
        # which is what was being printed above the chart.
        title = _chart_title(best, val)

        # CHART THE ANSWER, NOT THE QUERY.
        #
        # Two problems with always drawing a bar of the raw rows. A time series is a LINE —
        # drawn as bars it reads as a ranking, and sorted by value it stops being a trend at
        # all. And the raw result is often a grid (hospital x month) while the prose
        # describes the series derived FROM it, so the chart and the words disagreed: a
        # "trend" answer sat above a chart of hospitals.
        #
        # The derived series is what the answer is about, so that is what gets drawn, and
        # the shape decides how.
        series = next((d for d in derived if d.get("series")), None)
        if shape_name == "trend" and series:
            rows_for_chart = [{"period": p["period"], series["measure"]: p["value"]}
                              for p in series["series"]]
            spec = {"type": "line", "x": "period", "y": [series["measure"]],
                    "title": title, "value_format": _kind(series["measure"], res["rows"])}
        else:
            rows_for_chart = res["rows"][:14]
            spec = {"type": "bar", "x": cat, "y": [val], "title": title,
                    "value_format": _kind(val, res["rows"]),
                    # a ranking reads top-down; a banded exposure reads in band order
                    "horizontal": cat.lower() not in ("month", "month_name", "period", "year",
                                                      "bucket", "band")}
        try:
            fig = charts.build(rows_for_chart, spec)
            if fig:
                yield {"type": "chart", "plotly": fig}
        except Exception:
            pass

        yield {"type": "table", "table": _table_payload(res, _hospitalise(title)), "note": ""}

    verified = "flagged" if crit.get("refuted") else (
        "ok" if any(c["agreed"] for c in corroborations) else None)
    # The content verdict, computed on every run and reported, but NOT yet allowed to change
    # an answer. It earns that only once its precision is measured on the full bank — the
    # last signal that skipped this step cost three points.
    agreement = verifier.verdict([c["nums"] for c in corroborations if c.get("nums")])
    # THE EXIT GATE. Every other guard inspects SQL and therefore only covers the routes
    # that produce SQL — the canonical KPI path produces none, the give-up path runs no
    # query at all, and each fix covered one more route while the next new route bypassed
    # it again. These checks read the FINISHED ANSWER, so they cannot be dodged by taking a
    # different path to the same sentence.
    gate = answer_gate.check(prose, len(queries))
    if gate:
        # SELF-CORRECT, don't just mark. A flag on a bad answer still ships the bad answer;
        # the reader gets a warning badge and the wrong headline underneath it. One
        # re-synthesis, only when a check fired, with the specific defect named — the same
        # execute-then-repair loop that took the OMG benchmark from 54% to 72%.
        yield {"type": "step", "text": "Re-checking how that answer is framed"}
        try:
            fixed = "".join(llm.stream_text(
                cl, role="synthesise",
                system=("You are correcting ONE specific defect in an analytics brief. Keep "
                        "every number, citation and finding exactly as they are — the data "
                        "is not in question, only how it was presented. Change nothing "
                        "else, and do not mention that a correction was made.\n\n"
                        "THE DEFECT:\n" + "\n".join(f"- {g}" for g in gate)),
                user="Rewrite this brief with that defect fixed:\n\n" + prose,
                temperature=0.0))
            fixed = _rupees_in_scale(_hospitalise(fixed)).strip()
            # only accept a repair that actually repaired something and kept the substance
            if fixed and len(fixed) > 80 and not answer_gate.check(fixed, len(queries)):
                yield {"type": "answer_revision", "text": fixed}
                prose, gate = fixed, []
        except Exception:
            pass
    if gate:
        verified = "flagged"
    final = {"type": "answer", "text": prose, "verified": verified, "options": [],
             "gate": gate or None, "agreement": agreement,
             "scope": f"deep · {len(findings)} lines of enquiry, {len(queries)} queries"}
    # NO RETRY HERE, AND THAT IS A MEASURED DECISION.
    #
    # Re-running a flagged answer and preferring the UNFLAGGED result looked obviously
    # right: the residual error is run-to-run variance, and the failing run in a probe came
    # back flagged. On the seven cases that were failing it worked — six went to 3/3.
    #
    # On the full bank, three runs each, it cost three points: 280/288 -> 272/288. And
    # worst-margin-drugs went to 0/3, the first deterministically broken case in any
    # measurement all day.
    #
    # The flaw is that `flagged` has poor PRECISION. It fires on good answers too, so
    # "prefer the unflagged one" trades a flagged-but-CORRECT answer for an
    # unflagged-but-WRONG one. Preferring the answer that looks cleanest is not the same as
    # preferring the answer that is right, and nothing here can tell those apart. A retry
    # needs a verifier that judges CONTENT; until there is one, the first answer stands.
    yield final
    yield {"type": "done"}
