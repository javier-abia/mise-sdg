"""`convert_units` (SPEC §8) over the three sheets of 028, read by rules at ingest.

- Volume: US measures → mL (the rows for one unit: 1 tsp = 5 mL, 1 cup = 240 mL, …).
- Weight: 1 lb → g, and 1 oz = 1/16 lb.
- Cup conversion: grams in one cup, per ingredient. Volume ↔ weight goes through it, so
  an ingredient outside that table is refused, never guessed.

Metric units (mL, L, g, kg) are definitions, not data, so they live in code.
"""

import re
from fractions import Fraction
from typing import Literal

from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict

UNITS_FILE = "units.json"  # under data/, written by ingest

# Sheet names, for the `sources` a conversion cites.
VOLUME, CUPS, WEIGHT = "Volume", "Cup Conversion", "Weight"


class UnitTables(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str  # doc_id of the workbook
    volume_ml: dict[str, float]  # canonical unit → mL
    weight_g: dict[str, float]  # canonical unit → g
    cup_g: dict[str, float]  # ingredient as written in the table → grams in one cup


class Conversion(BaseModel):
    status: Literal["ok", "refused"]
    qty: float | None = None
    unit: str
    from_qty: float
    from_unit: str
    ingredient: str | None = None  # the table row used, when volume ↔ weight
    sources: list[str] = []  # "file_028 §Volume", …
    reason: str | None = None  # why it was refused


# Reading the workbook -----------------------------------------------------------------

_TABLE_UNIT = {"c": "cup", "pt": "pint", "qt": "quart", "gal": "gallon"}


def _tables(markdown: str) -> list[list[list[str]]]:
    """Markdown tables as rows of cells, header first, separator row dropped."""
    tables: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in [*markdown.splitlines(), ""]:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(set(c) <= {"-", ":", " "} for c in cells):
                current.append(cells)
        elif current:
            tables.append(current)
            current = []
    return tables


def _lead(cell: str) -> float:
    m = re.match(r"\s*(\d+(?:\.\d+|/\d+)?)", cell)
    if not m:
        raise ValueError(f"no number in {cell!r}")
    return float(Fraction(m[1]))


def read_units(doc_id: str, markdown: str) -> UnitTables | None:
    """The three conversion tables, found by their headers; None unless all three are there."""
    volume: dict[str, float] = {}
    weight: dict[str, float] = {}
    cups: dict[str, float] = {}
    for header, *rows in _tables(markdown):
        if "Abbreviation" in header and "Metric Equivalent (mL)" in header:
            amount, abbr, ml = (header.index(h) for h in ("Ammount", "Abbreviation", header[-1]))
            for r in rows:
                if _lead(r[amount]) == 1:  # the 1-unit rows; 1/3 cup = 80 mL is rounded
                    volume[_TABLE_UNIT.get(r[abbr], r[abbr])] = _lead(r[ml])
        elif header[:1] == ["Ingredient"] and "grams" in header[1]:
            cups = {r[0]: _lead(r[1]) for r in rows}
        elif header == ["Ounce (oz)", "Gram (g)"]:
            for oz, g in rows:
                if "(1 pound)" in oz:  # "1 ounce = 28 g" is rounded: 8 oz would be 224 g,
                    weight["lb"] = _lead(g)  # not the sheet's 227. 454/16 gives every row.
                    weight["oz"] = _lead(g) / 16
    if not (volume and weight and cups):
        return None
    return UnitTables(source=doc_id, volume_ml=volume, weight_g=weight, cup_g=cups)


# Converting ---------------------------------------------------------------------------

_METRIC_ML = {"ml": 1.0, "l": 1000.0}
_METRIC_G = {"g": 1.0, "kg": 1000.0}
_ALIASES = {
    "teaspoon": "tsp",
    "tablespoon": "tbsp",
    "fluid ounce": "fl oz",
    "floz": "fl oz",
    "c": "cup",
    "pt": "pint",
    "qt": "quart",
    "gal": "gallon",
    "millilitre": "ml",
    "milliliter": "ml",
    "litre": "l",
    "liter": "l",
    "gram": "g",
    "gr": "g",
    "kilogram": "kg",
    "kilo": "kg",
    "ounce": "oz",
    "pound": "lb",
}


def _unit(name: str) -> str:
    u = re.sub(r"\s+", " ", name.strip().lower().replace(".", ""))
    if u not in _ALIASES and u.endswith("s") and u not in {"fl oz"}:
        u = u[:-1]  # cups, grams, lbs
    return _ALIASES.get(u, u)


def _words(text: str) -> set[str]:
    return {w.removesuffix("s") for w in re.findall(r"[a-z]+", text.lower())}


def match_ingredient(name: str, table: list[str]) -> str | None:
    """The table row this ingredient is, or None if it isn't in the table.

    A row matches when the query holds every word of one of its `/` alternatives (minus the
    parenthesised qualifier): 'unsalted butter' → 'Butter', 'powdered sugar' → 'Icing /
    Powdered Sugar'. Several matches are narrowed by the qualifier ('ground almonds' →
    'Almonds (ground/flour)'); if that still leaves more than one, it's a ToolError.
    """
    want = _words(name)
    hits = []
    for row in table:
        base = re.sub(r"\(.*?\)", "", row)
        if any(_words(alt) and _words(alt) <= want for alt in base.split("/")):
            hits.append(row)
    if len(hits) > 1:
        qualified = [r for r in hits if _words(" ".join(re.findall(r"\((.*?)\)", r))) & want]
        hits = qualified or hits
    if len(hits) > 1:
        raise ToolError(f"{name!r} is ambiguous: one of {', '.join(hits)}")
    return hits[0] if hits else None


def convert(
    t: UnitTables, qty: float, from_unit: str, to_unit: str, ingredient: str | None = None
) -> Conversion:
    volume = {**_METRIC_ML, **t.volume_ml}
    weight = {**_METRIC_G, **t.weight_g}
    src, dst = _unit(from_unit), _unit(to_unit)
    for given, u in ((from_unit, src), (to_unit, dst)):
        if u not in volume and u not in weight:
            raise ToolError(f"unknown unit {given!r}. Valid units: {', '.join([*volume, *weight])}")

    def cite(*extra: str) -> list[str]:
        """The sheets this conversion read: metric ↔ metric reads none."""
        sheets = [VOLUME] if {src, dst} & set(t.volume_ml) else []
        sheets += [*extra, *([WEIGHT] if {src, dst} & set(t.weight_g) else [])]
        return [f"{t.source} §{s}" for s in sheets]

    base = Conversion(status="ok", unit=dst, from_qty=qty, from_unit=src)
    if (src in volume) == (dst in volume):  # same kind: one factor
        table = volume if src in volume else weight
        out = qty * table[src] / table[dst]
        return base.model_copy(update={"qty": round(out, 2), "sources": cite()})

    if not ingredient:
        raise ToolError("converting between volume and weight needs `ingredient`")
    row = match_ingredient(ingredient, list(t.cup_g))
    if row is None:
        return base.model_copy(
            update={
                "status": "refused",
                "reason": f"no cup weight for {ingredient!r} in the conversion table. "
                f"Known ingredients: {', '.join(t.cup_g)}",
                "sources": [f"{t.source} §{CUPS}"],
            }
        )
    g_per_ml = t.cup_g[row] / volume["cup"]
    ml = qty * volume[src] if src in volume else qty * weight[src] / g_per_ml
    out = ml * g_per_ml / weight[dst] if dst in weight else ml / volume[dst]
    return base.model_copy(update={"qty": round(out, 2), "ingredient": row, "sources": cite(CUPS)})
