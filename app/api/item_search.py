"""Search per KPI: the item, manufacturer and molecule (generic) a view can be narrowed to.

One catalog of every material the sales and purchase tables hold, built from those tables (no
master of its own): one row per material with its description, manufacturer and generic name
(from the latest sales month that writes them, else the latest purchase month: an item's words)
and its cost over every source and month, the popularity searches rank by. Beside it, every
manufacturer and generic name a material is written under in any month (`names`, sales before
purchases): a material
renamed between months (5 in Jun-Aug 2026) is found under each of its names. A pick of a
manufacturer or a molecule is the set of materials written under it, and every view that is
item-level narrows by those materials (line_filters.search_mask; a view whose rows write their own
names also matches the row's name).

    GET /search/options -> the options a search chip offers: Field=item|manufacturer|generic,
                           q= the text typed (server-side: thousands of items), Keys= exact keys
                           (labels for a pick restored from a URL), Source=sales|purchase|all

Sources: sales_items (the formulary build), purchase_prices, purchase_generic and oof_purchase
(the purchase build; a table not built is skipped). The catalog is cached on the four files'
stamps, built on first use (the warm-up never reads it).

The module reads its tables itself and imports no API module, so line_filters, formulary,
revenue, spend and the purchase views can all use it.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.core.config import settings
from app.etl.formulary import classify as K
from app.etl.formulary import config as FC
from app.etl.purchase import config as PC

router = APIRouter()

FIELDS = ("item", "manufacturer", "generic")
SOURCES = ("sales", "purchase", "all")
SALES, PURCHASE = "sales", "purchase"
SEARCH_MIN_CHARS = 2
SEARCH_DEFAULT_LIMIT = 20
SEARCH_MAX_LIMIT = 50
# Names (manufacturers, generics) are sent as a '|' list: names hold commas.
NAME_LIST_SEP = "|"
NOT_BUILT = "Sales by item have not been built yet — run python -m app.etl.formulary"
# Each source: its file's folder setting, file name, and its columns (material, description,
# manufacturer, generic, amount) in the catalog's names.
SALES_SOURCE = ("FORMULARY_DATA_DIR", FC.SALES_ITEMS,
                {"material": "material", "material_desc": "material_desc", "manufacturer": "manufacturer",
                 "generic_name": "generic", "cost": "cost"})
PURCHASE_SOURCES = tuple(
    ("PURCHASE_DATA_DIR", name, {"material": "material", "material_desc": "material_desc",
                                 "manufacturer": "manufacturer", "minor_group": "generic", amount: "cost"})
    for name, amount in ((PC.PRICES, "value"), (PC.GENERIC, "value"), (PC.OOF, "total_pp")))
CATALOG_COLUMNS = ["material", "label", "manufacturer", "generic", "cost", "sources"]
NAME_FIELDS = ("manufacturer", "generic")
NAMES_COLUMNS = ["material", "name", "norm", "cost", "sources"]
# A source's rows as the catalog reads them: summed per these (cost) before anything else.
CATALOG_KEYS = ["material", "period", "material_desc", "manufacturer", "generic"]
# The ranking of a match (lower first): the whole text, its start, a word's start, anywhere; for an
# item, last, its manufacturer or generic ('nivo' finds every nivolumab brand after any item named so).
EXACT, PREFIX, WORD, CONTAINS, ITEM_HINT = range(5)


class Catalog(NamedTuple):
    items: pd.DataFrame          # CATALOG_COLUMNS, one row per material, biggest cost first
    manufacturers: dict          # K.norm_text(name) -> the name as the tables write it
    generics: dict
    names: dict                  # field -> NAMES_COLUMNS: one row per material and name it is written under


def _path(setting: str, name: str) -> Path:
    return Path(getattr(settings, setting)) / f"{name}.parquet"


def _stamp(p: Path) -> Optional[tuple]:
    try:
        st = p.stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size


def stamp() -> tuple:
    """The catalog's sources' stamps: part of the key of every cache that reads the catalog."""
    return tuple(_stamp(_path(s, n)) for s, n, _ in (SALES_SOURCE, *PURCHASE_SOURCES))


def _source_frame(setting: str, name: str, columns: dict, origin: str) -> Optional[pd.DataFrame]:
    """A source's columns renamed to the catalog's, with its period (for the latest attributes) and
    its origin; None when the table is not built."""
    p = _path(setting, name)
    if _stamp(p) is None:
        return None
    d = pd.read_parquet(p, columns=["period", *columns]).rename(columns=columns)
    # one row per material, month and attributes first (a few % of the rows): the catalog needs no
    # more, and the server keeps the memory of the full columns for nothing (measured 09-12)
    d = d.groupby(CATALOG_KEYS, dropna=False, observed=True, sort=False)["cost"].sum().reset_index()
    for c in ("material", "material_desc", "manufacturer", "generic"):
        d[c] = d[c].astype("string")
    return d.assign(origin=origin)


def _latest(d: pd.DataFrame, column: str) -> pd.Series:
    """Per material, the latest written value of `column` (sales before purchases)."""
    w = d[d[column].notna() & (d[column].str.strip() != "")]
    return w.sort_values(["rank", "period"], kind="mergesort").drop_duplicates("material", keep="last") \
        .set_index("material")[column]


@lru_cache(maxsize=1)
def _catalog_at(stamps: tuple) -> Catalog:
    sales = _source_frame(*SALES_SOURCE, SALES)
    if sales is None:
        raise HTTPException(status_code=503, detail=NOT_BUILT)
    parts = [sales] + [f for f in (_source_frame(*s, PURCHASE) for s in PURCHASE_SOURCES) if f is not None]
    d = pd.concat(parts, ignore_index=True)
    d = d[d["material"].notna() & (d["material"] != "")]
    # attributes: the latest sales month that writes them, else the latest purchase month
    d["rank"] = (d["origin"] == SALES).astype(int)
    g = d.groupby("material")
    items = pd.DataFrame({"cost": g["cost"].sum().astype(float),
                          "sources": g["origin"].agg(lambda o: frozenset(o))})
    for col, out in (("material_desc", "label"), ("manufacturer", "manufacturer"), ("generic", "generic")):
        items[out] = _latest(d, col).reindex(items.index)
    items = items.reset_index()
    items["label"] = items["label"].fillna(items["material"])
    items = items.sort_values(["cost", "material"], ascending=[False, True], kind="mergesort")
    spelling, relation = {}, {}
    for col in NAME_FIELDS:
        rel = _names_of(d, col, items)
        bad = [v for v in rel["name"].unique() if NAME_LIST_SEP in v]
        if bad:
            raise RuntimeError(f"a {col} name holds '{NAME_LIST_SEP}', the search's list separator: {bad[:3]}")
        # one spelling per name, case and spacing aside: the latest an item is written under, else any
        latest = set(items[col].dropna())
        spelling[col] = {}
        for v in sorted(rel["name"].unique(), key=lambda v: (v in latest, v)):
            spelling[col][K.norm_text(v)] = v
        relation[col] = rel
    return Catalog(items[CATALOG_COLUMNS].reset_index(drop=True), spelling["manufacturer"], spelling["generic"],
                   relation)


def _names_of(d: pd.DataFrame, column: str, items: pd.DataFrame) -> pd.DataFrame:
    """NAMES_COLUMNS of `column`: every (material, name) written, with the cost under that name and
    the sources of the material (as the catalog's). Sales before purchases, as for the latest name:
    a material sold is named by its sales months only (a purchase's minor group is not its generic)."""
    w = d[d[column].notna() & (d[column].str.strip() != "")]
    w = w[w["rank"] == w.groupby("material")["rank"].transform("max")]
    rel = w.groupby(["material", column], observed=True)["cost"].sum().reset_index().rename(columns={column: "name"})
    rel["name"] = rel["name"].astype(str)
    rel["norm"] = rel["name"].map(K.norm_text)
    rel["sources"] = rel["material"].map(items.set_index("material")["sources"])
    return rel[NAMES_COLUMNS]


def catalog() -> Catalog:
    """The catalog of the tables as published now; 503 before sales_items is built."""
    return _catalog_at(stamp())


def clear_caches() -> None:
    for c in (_catalog_at, _materials_at):
        c.cache_clear()


def materials_for(items: Optional[tuple], manufacturers: Optional[tuple], generics: Optional[tuple]) -> frozenset:
    """The materials a search picks: the items picked, AND those of the manufacturers picked, AND
    those of the generics picked (a field not picked does not narrow). Values within a field OR."""
    return _materials_at(items, manufacturers, generics, stamp())


@lru_cache(maxsize=64)
def _materials_at(items, manufacturers, generics, stamps: tuple) -> frozenset:
    cat = _catalog_at(stamps)
    c = cat.items
    m = pd.Series(True, index=c.index)
    if items:
        m &= c["material"].isin(items)
    for field, picked in zip(NAME_FIELDS, (manufacturers, generics)):
        if picked:
            rel = cat.names[field]
            m &= c["material"].isin(rel.loc[rel["norm"].isin({K.norm_text(v) for v in picked}), "material"])
    return frozenset(c.loc[m, "material"])


def row_name_mask(values: pd.Series, picked: tuple) -> pd.Series:
    """Rows whose own name (a manufacturer or generic column) is one picked, case and spacing aside."""
    want = {K.norm_text(v) for v in picked}
    names = pd.Series(values.dropna().astype(str).unique())
    ok = set(names[names.map(K.norm_text).isin(want)])
    return values.astype(str).isin(ok) & values.notna()


def name_of(field: str, value: str) -> Optional[str]:
    """A manufacturer or generic as the catalog writes it (case and spacing aside); None when
    the tables hold no such name."""
    cat = catalog()
    return (cat.manufacturers if field == "manufacturer" else cat.generics).get(K.norm_text(value))


def item_labels(codes) -> dict:
    """{material code: its description} for the codes the catalog holds."""
    c = catalog().items
    hit = c[c["material"].isin(list(codes))]
    return dict(zip(hit["material"], hit["label"]))


def matches_item(q: Optional[str]):
    """`q` matches an item (a dict with material and material_desc) whose code starts with it or
    whose description holds every word of it, case apart."""
    if not q:
        return lambda b: True
    words = q.lower().split()
    return lambda b: (b["material"].startswith(q.strip())
                      or all(w in (b["material_desc"] or "").lower() for w in words))


def _rank(text: pd.Series, q: str) -> pd.Series:
    """Each text's match of `q` (EXACT, PREFIX, WORD, CONTAINS), case and spacing aside; NaN when
    it does not match."""
    t = text.fillna("").map(K.norm_text)
    nq = K.norm_text(q)
    r = pd.Series(float("nan"), index=text.index)
    contains = t.str.contains(nq, regex=False)
    r[contains] = CONTAINS
    r[(" " + t).str.contains(" " + nq, regex=False)] = WORD
    r[t.str.startswith(nq)] = PREFIX
    r[t == nq] = EXACT
    return r


def _options(field: str, source: str) -> pd.DataFrame:
    """The field's options over the source: key, label, hint, cost (popularity) and the text a
    query matches."""
    cat = catalog()
    c = cat.items
    if source != "all":
        c = c[c["sources"].map(lambda s: source in s)]
    if field == "item":
        hint = c["manufacturer"].fillna("") + " · " + c["generic"].fillna("")
        return pd.DataFrame({"key": c["material"], "label": c["label"], "hint": hint.str.strip(" ·"),
                             "cost": c["cost"], "text": c["label"]})
    # every name a material is written under, in the catalog's one spelling per name
    spelling = cat.manufacturers if field == "manufacturer" else cat.generics
    rel = cat.names[field]
    rel = rel[rel["material"].isin(c["material"])].assign(key=lambda r: r["norm"].map(spelling))
    g = rel.groupby("key")
    out = g.agg(cost=("cost", "sum"), items=("material", "nunique")).reset_index()
    if field == "manufacturer":
        out["hint"] = out["items"].map(lambda n: f"{n} item{'s' if n != 1 else ''}")
    else:
        makers = rel.merge(c[["material", "manufacturer"]], on="material").groupby("key")["manufacturer"].nunique()
        out["mfrs"] = out["key"].map(makers).fillna(0).astype(int)
        out["hint"] = [f"{b} brand{'s' if b != 1 else ''} · {m} manufacturer{'s' if m != 1 else ''}"
                       for b, m in zip(out["items"], out["mfrs"])]
    return pd.DataFrame({"key": out["key"], "label": out["key"], "hint": out["hint"], "cost": out["cost"],
                         "text": out["key"]})


@router.get("/search/options")
def search_options(Field: str = Query(None), q: str = Query(None), Keys: str = Query(None),
                   Source: str = Query(None), limit: int = Query(SEARCH_DEFAULT_LIMIT)):
    """The options of one search chip, best match first: exact, then the start, then a word's start,
    then anywhere (an item: then its manufacturer or generic); equal matches by cost (the biggest first), then by label. Without q (or under
    SEARCH_MIN_CHARS characters) the biggest by cost. Keys= returns exactly those entries in their
    order (unknown keys left out): the labels of a pick restored from a link."""
    field = (Field or "").strip().lower() if isinstance(Field, str) else ""
    if field not in FIELDS:
        raise HTTPException(status_code=400, detail=f"Invalid Field '{Field}'. Use one of: {', '.join(FIELDS)}")
    source = (Source or "all").strip().lower() if isinstance(Source, str) else "all"
    if source not in SOURCES:
        raise HTTPException(status_code=400, detail=f"Invalid Source '{Source}'. Use one of: {', '.join(SOURCES)}")
    n = max(1, min(int(limit) if isinstance(limit, int) else SEARCH_DEFAULT_LIMIT, SEARCH_MAX_LIMIT))
    text = q.strip() if isinstance(q, str) else ""
    opts = _options(field, source)
    if isinstance(Keys, str) and Keys.strip():
        sep = "," if field == "item" else NAME_LIST_SEP
        want = [k.strip() for k in Keys.split(sep) if k.strip()]
        by_key = {K.norm_text(k): r for k, r in zip(opts["key"], opts.to_dict("records"))}
        hits = [by_key[K.norm_text(k)] for k in want if K.norm_text(k) in by_key]
        rows, total = hits[:SEARCH_MAX_LIMIT], len(hits)
    else:
        if len(text) >= SEARCH_MIN_CHARS:
            rank = _rank(opts["text"], text)
            if field == "item":                       # the maker or molecule; a code typed: its start
                rank = rank.where(rank.notna() | _rank(opts["hint"], text).isna(), ITEM_HINT)
                rank = rank.where(rank.notna() | ~opts["key"].str.startswith(text), PREFIX)
                rank = rank.where(~(opts["key"] == text), EXACT)
            opts = opts.assign(_rank=rank).dropna(subset=["_rank"])
            opts = opts.sort_values(["_rank", "cost", "label"], ascending=[True, False, True], kind="mergesort")
        else:
            opts = opts.sort_values(["cost", "label"], ascending=[False, True], kind="mergesort")
        total = int(len(opts))
        rows = opts.head(n).to_dict("records")
    return {"field": field, "source": source, "q": text or None, "total": int(total), "limit": n,
            "options": [{"key": r["key"], "label": r["label"], "hint": r["hint"] or None} for r in rows]}
