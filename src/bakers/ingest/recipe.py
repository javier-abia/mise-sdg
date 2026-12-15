"""Recipe JSON (SPEC §5): template recipes → a typed model, by rules only (no LLM).

Anything a rule can't read goes to `Recipe.review` instead of being guessed. The secret
recipe gets the same schema, then both its text and its JSON are Fernet-encrypted.
"""

import csv
import re
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from typing import Literal

from cryptography.fernet import Fernet
from pydantic import BaseModel, ConfigDict, Field

from bakers.ingest.parse import _section

Allergen = Literal[
    "gluten",
    "crustaceans",
    "eggs",
    "fish",
    "peanuts",
    "nuts",
    "soya",
    "milk",
    "celery",
    "mustard",
    "sesame",
    "sulphites",
    "lupin",
    "molluscs",
]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class Range(_Model):
    min: float
    max: float


class Servings(Range):
    unit: str


class Ingredient(_Model):
    group: str | None = None
    qty: float | None = None
    qty_max: float | None = None  # "2-3 tablespoons milk"
    unit: str | None = None
    name: str
    note: str | None = None


class Time(_Model):
    active_min: Range | None = None
    inactive_min: Range | None = None


class Conditional(_Model):
    allergen: Allergen
    if_: str = Field(alias="if")


class Allergens(_Model):
    contains: list[Allergen] = []
    may_contain: list[Allergen] = []
    conditional: list[Conditional] = []


class Recipe(_Model):
    doc_id: str
    product: str
    sold_product: str | None = None
    ingredients: list[Ingredient] = []
    servings: Servings | None = None
    time: Time = Time()
    utensils: list[str] = []
    steps: list[str] = []
    nutrition: dict[str, Range] = {}
    allergens: Allergens = Allergens()
    review: list[str] = []  # lines the rules couldn't read; never sent to an LLM

    def dump(self) -> str:
        return self.model_dump_json(by_alias=True, indent=2)


# Sections -----------------------------------------------------------------------------

_ITEM = re.compile(r"^\s*(?:[-●•▪◦○■]|\d+\.)\s+(.*)$")
_NOTE = re.compile(r"^\W*(note|disclaimer)\b", re.I)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("*", "")).strip()


def sections(markdown: str) -> tuple[str, dict[str, list[tuple[str | None, str]]]]:
    """Title and {section: [(group, item)]}. Only the first copy of a section counts (022)."""
    title, out = "", {}
    current: list[tuple[str | None, str]] | None = None
    group: str | None = None
    sec = ""
    for line in markdown.splitlines():
        text = line.strip()
        if not text:
            continue
        if line.startswith("# ") and not title:
            title = _clean(line[2:])
            continue
        heading = line[3:] if line.startswith("## ") else None
        if heading is not None and (s := _section(heading)):
            current = None if s in out else out.setdefault(s, [])
            group, sec = None, s
        elif current is None:
            continue
        elif heading is not None or re.fullmatch(r"\*[^*]+\*:?", text):
            group = _clean(heading or text).rstrip(":")  # "*For the pastry:*"
        elif m := _ITEM.match(line):
            current.append((group, _clean(m[1])))
        elif _NOTE.match(text):
            continue
        elif current and sec != "Allergen information":  # a wrapped line continues the item
            g, item = current[-1]
            current[-1] = (g, f"{item} {_clean(text)}")
        else:
            current.append((group, _clean(text)))
    return title, out


# Numbers ------------------------------------------------------------------------------

_NUM = r"\d+(?:\.\d+|/\d+)?"
_RANGE = re.compile(rf"({_NUM})(?:\s*-\s*({_NUM}))?")


def _num(s: str) -> float:
    return float(Fraction(s))


def _range(m: re.Match[str]) -> Range:
    lo = _num(m[1])
    return Range(min=lo, max=_num(m[2]) if m[2] else lo)


# Ingredients --------------------------------------------------------------------------

UNITS = {
    "g": r"grams?",
    "kg": r"kilograms?",
    "ml": r"millilitres?|milliliters?",
    "l": r"litres?|liters?",
    "tsp": r"teaspoons?",
    "tbsp": r"tablespoons?",
    "pinch": r"pinch",
    "can": r"cans?",
    "sheet": r"sheets?",
    "strip": r"strips?",
}
_UNIT = re.compile(
    "|".join(rf"(?P<{u}>{p})" for u, p in UNITS.items()).join([r"^(?:", r")\b\s*(?:of\s+)?"]),
    re.I,
)
_LEAD_QTY = re.compile(rf"^(?:an?\s+|({_NUM})(?:\s*-\s*({_NUM}))?\s+)", re.I)
_PART_OF = re.compile(rf"^(zest|juice) of ({_NUM})\s+(.*)$", re.I)  # "Zest of 2 large limes"
_PARENS = re.compile(r"\s*\(([^()]*)\)")
# "4-5 large, ripe peaches": a comma after one of these is part of the name, not a note.
_ADJECTIVE = {"large", "small", "medium", "good quality", "shelled"}


def parse_ingredient(line: str, group: str | None = None) -> Ingredient:
    notes: list[str] = []
    if m := re.match(r"optional:\s*", line, re.I):
        line, notes = line[m.end() :], ["optional"]
    qty = qty_max = unit = None
    if m := _PART_OF.match(line):
        line = f"{m[2]} ({m[1].lower()}) {m[3]}"  # note first: "1 (juice) lime"
    if m := _LEAD_QTY.match(line):
        if m[1]:
            qty, qty_max = _num(m[1]), _num(m[2]) if m[2] else None
        rest = line[m.end() :]
        if u := _UNIT.match(rest):
            unit, rest = u.lastgroup, rest[u.end() :]
            qty = 1.0 if qty is None else qty  # "A pinch of salt"
        elif not m[1]:
            rest = line  # "A" was just an article
    else:
        rest = line
    notes = [*_PARENS.findall(rest), *notes]
    rest = _PARENS.sub("", rest).strip()
    rest = re.sub(r"^of\s+", "", rest)
    parts = rest.split(", ")
    if len(parts) > 1 and parts[0].lower() in _ADJECTIVE:
        parts[:2] = [f"{parts[0]} {parts[1]}"]
    name = parts[0]
    if len(parts) > 1:
        notes.insert(0, ", ".join(parts[1:]))
    return Ingredient(
        group=group,
        qty=qty,
        qty_max=qty_max,
        unit=unit,
        name=name.strip(),
        note="; ".join(notes) or None,
    )


# Time, servings, nutrition ------------------------------------------------------------

_DURATION = re.compile(rf"({_NUM})(?:\s*-\s*({_NUM}))?\s*(hours?|minutes?)", re.I)


def parse_minutes(text: str) -> Range | None:
    parts = _DURATION.findall(text)
    if not parts:
        return None
    lo = hi = 0.0
    for a, b, unit in parts:
        k = 60 if unit.lower().startswith("hour") else 1
        lo += _num(a) * k
        hi += _num(b or a) * k
    return Range(min=lo, max=hi)


_SERVINGS = re.compile(rf"^(?:approximately\s+)?({_NUM})(?:\s*-\s*({_NUM}))?\s+([a-z]+)", re.I)

NUTRIENTS = {
    "calories": "calories_kcal",
    "fat": "fat_g",
    "carbohydrates": "carbohydrates_g",
    "protein": "protein_g",
    "sugar": "sugar_g",
}


def parse_nutrient(line: str) -> tuple[str, Range] | None:
    label, _, value = line.partition(":")
    key = NUTRIENTS.get(label.strip().lower())
    if key is None:
        return None
    if m := re.match(rf"\s*<\s*({_NUM})", value):
        return key, Range(min=0, max=_num(m[1]))
    m = _RANGE.search(value)
    return (key, _range(m)) if m else None


# Allergens ----------------------------------------------------------------------------

_ALLERGEN_WORDS: dict[Allergen, str] = {
    "gluten": r"gluten|wheat|barley|rye",
    "crustaceans": r"crustaceans?|shellfish|shrimps?|prawns?|crabs?|lobsters?",
    "eggs": r"eggs?",
    "fish": r"fish",
    "peanuts": r"peanuts?",
    "nuts": r"nuts?|tree nuts?|almonds?|hazelnuts?|walnuts?|pistachios?|cashews?|pecans?",
    "soya": r"soya?",
    "milk": r"milk|dairy|lactose",
    "celery": r"celery",
    "mustard": r"mustard",
    "sesame": r"sesame",
    "sulphites": r"sulphites?|sulfites?",
    "lupin": r"lupin",
    "molluscs": r"molluscs?|shellfish|mussels?|oysters?|clams?|squid|octopus",
}
_ALLERGEN_RE = {a: re.compile(rf"\b(?:{p})\b", re.I) for a, p in _ALLERGEN_WORDS.items()}
_CONDITION = re.compile(
    r"^(?:if (?P<if>.+?),.*?|the (?P<opt>optional .+?) would make it)\s+"
    r"(?:also |may )*contains?\b:?(?P<what>.*)$",
    re.I,
)
_CONTAINS = re.compile(r"^contains\s*:?(.*)$", re.I)
_MAY = re.compile(r"may contain|cross-contamination|traces", re.I)
_FREE = re.compile(r"\bfree from\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def allergens_in(text: str) -> list[Allergen]:
    return [a for a, rx in _ALLERGEN_RE.items() if rx.search(text)]


def _split_items(text: str) -> list[str]:
    """'Wheat (Gluten), Milk & Eggs.' → items, ignoring separators inside parentheses."""
    text = _PARENS.sub(lambda m: re.sub(r"[,/&]", ";", m[0]), text.rstrip(". "))
    return [i for i in re.split(r",\s*(?:and\s+)?|\s+and\s+|\s*[&/]\s*", text) if i.strip()]


def parse_allergens(lines: Iterable[str]) -> tuple[Allergens, list[str]]:
    """One sentence at a time: `Contains: …`, a condition (`If using X, it contains: …`),
    a may-contain warning, `free from …`, or advice with no allergen in it.

    Fail-safe: a listed item that isn't EU-14, a sentence it can't place, and any allergen
    named in the section but not placed in a list all go to review. Nothing is dropped
    silently, because a missing allergen is a safety bug."""
    contains: list[Allergen] = []
    may: list[Allergen] = []
    cond: list[Conditional] = []
    review: list[str] = []
    mentioned: list[Allergen] = []

    def listed(what: str) -> list[Allergen]:
        out: list[Allergen] = []
        for item in _split_items(what):
            if hit := allergens_in(item):
                out += hit
            else:
                review.append(f"allergen not in EU-14: {item.strip()}")
        return out

    for line in lines:
        for sentence in _SENTENCE.split(line):
            if _FREE.search(sentence):
                if re.search(r"\bcontain|\bbut\b", sentence, re.I):
                    review.append(f"allergens: {sentence}")
                continue
            mentioned += allergens_in(sentence)
            if m := _CONDITION.match(sentence):
                when = m["if"] or f"using the {m['opt']}"
                cond += [Conditional(allergen=a, if_=when) for a in listed(m["what"])]
            elif _MAY.search(sentence):
                may += allergens_in(sentence)
            elif m := _CONTAINS.match(sentence):
                contains += listed(m[1])
            elif allergens_in(sentence) or re.search(r"\bcontain", sentence, re.I):
                review.append(f"allergens: {sentence}")

    placed = {*contains, *may, *(c.allergen for c in cond)}
    if missed := [a for a in dict.fromkeys(mentioned) if a not in placed]:
        review.append(f"allergens named but not placed: {', '.join(missed)}")
    contains = list(dict.fromkeys(contains))
    allergens = Allergens(
        contains=contains,
        may_contain=[a for a in dict.fromkeys(may) if a not in contains],
        conditional=list(dict.fromkeys(c for c in cond if c.allergen not in contains)),
    )
    return allergens, review


# Recipe -------------------------------------------------------------------------------


def _words(text: str) -> set[str]:
    return {re.sub(r"s$", "", w) for w in re.findall(r"[a-z]+", text.lower())}


def sold_products(sales_csv: Path) -> list[str]:
    """The product names in the sales data (`item_name`)."""
    with sales_csv.open(newline="") as f:
        return sorted({row["item_name"] for row in csv.DictReader(f)})


def match_sold(product: str, sold: Iterable[str]) -> str | None:
    """The sold product whose every word is in the recipe title ('Brownie' ↔ 'Brownies')."""
    title = _words(product)
    hits = [s for s in sold if _words(s) <= title]
    return max(hits, key=len) if hits else None


def build(doc_id: str, markdown: str, sold: Iterable[str] = ()) -> Recipe:
    title, secs = sections(markdown)
    review: list[str] = []

    def items(name: str) -> list[str]:
        if name not in secs:
            review.append(f"missing section: {name}")
        return [t for _, t in secs.get(name, [])]

    time = {}
    for line in items("Preparation time"):
        label, _, value = line.partition(":")
        kind = re.match(r"(active|inactive) time\b", label.strip(), re.I)
        if kind and (r := parse_minutes(value)):
            time[f"{kind[1].lower()}_min"] = r
        else:
            review.append(f"time: {line}")

    servings = None
    for line in items("Number of servings"):
        if m := _SERVINGS.match(line):
            r = _range(m)
            servings = Servings(min=r.min, max=r.max, unit=m[3].lower())
        else:
            review.append(f"servings: {line}")

    nutrition = {}
    for line in items("Nutritional information"):
        if parsed := parse_nutrient(line):
            nutrition[parsed[0]] = parsed[1]
        else:
            review.append(f"nutrition: {line}")

    allergens, allergen_review = parse_allergens(items("Allergen information"))
    ingredients = [parse_ingredient(t, g) for g, t in secs.get("Ingredients", [])]
    if not ingredients:
        review.append("missing section: Ingredients")
    return Recipe(
        doc_id=doc_id,
        product=title,
        sold_product=match_sold(title, sold),
        ingredients=ingredients,
        servings=servings,
        time=Time(**time),
        utensils=items("Utensils needed"),
        steps=items("Preparation instructions"),
        nutrition=nutrition,
        allergens=allergens,
        review=review + allergen_review,
    )


# Output -------------------------------------------------------------------------------

SECRET_FILES = ("recipe.json.fernet", "recipe.md.fernet")


def write_public(out_dir: Path, recipe: Recipe) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{recipe.doc_id}.json"
    path.write_text(recipe.dump() + "\n")
    return path


def write_secret(out_dir: Path, key: bytes, recipe: Recipe, text: str) -> list[Path]:
    """Encrypt the recipe JSON and its text. Plaintext never touches the disk."""
    f = Fernet(key)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths = []
    for name, data in zip(SECRET_FILES, (recipe.dump(), text), strict=True):
        path = out_dir / name
        path.write_bytes(f.encrypt(data.encode()))
        path.chmod(0o600)
        paths.append(path)
    return paths
