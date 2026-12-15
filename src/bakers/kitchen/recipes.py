"""`get_recipe`, `scale_recipe` and `find_by_allergen` (SPEC §8) over the public recipe JSON.

Only `data/recipes/` is read, and ingest never writes the secret recipe there, so these
tools can't reach it: `/secret` stays the one way to read it. Code does all the maths.
"""

import json
import math
from pathlib import Path
from typing import Any, Literal, get_args

from fastmcp.exceptions import ToolError
from pydantic import BaseModel

from bakers.ingest.recipe import Allergen, Ingredient, Recipe, allergens_in
from bakers.kitchen.units import tidy
from bakers.mcp.docs import resolve_product

EU14: tuple[Allergen, ...] = get_args(Allergen)


NO_RECIPE = "no recipe for"  # starts the lookup-miss error; the API reads it as not_found


class Scaled(BaseModel):
    doc_id: str
    product: str
    servings: float
    unit: str
    factor: float
    ingredients: list[Ingredient]
    note: str | None = None  # how the base was chosen, or what didn't scale


class Match(BaseModel):
    doc_id: str
    product: str
    allergen: Allergen
    # unreviewed: ingest named it in a sentence it couldn't place, so it is not ruled out
    how: Literal["contains", "may contain", "conditional", "unreviewed"]
    detail: str | None = None  # the condition, or the unplaced sentence


class AllergenResult(BaseModel):
    allergens: list[Allergen]
    exclude: bool
    recipes: list[str]  # titles without it (exclude=True) or with it (exclude=False)
    matches: list[Match]  # every recipe that lists it, and how: what exclude=True dropped


def load_recipes(recipes_dir: Path) -> dict[str, Recipe]:
    files = sorted(recipes_dir.glob("*.json"))
    return {r.doc_id: r for r in (Recipe.model_validate_json(p.read_text()) for p in files)}


class Kitchen:
    def __init__(self, recipes: dict[str, Recipe]) -> None:
        self.recipes = recipes

    def find(self, name: str) -> Recipe:
        """By doc_id, recipe title or sold product name; unknown → ToolError listing titles."""
        if name in self.recipes:
            return self.recipes[name]
        by_name = {r.product: r for r in self.recipes.values()}
        by_name |= {r.sold_product: r for r in self.recipes.values() if r.sold_product}
        try:
            return by_name[resolve_product(name, list(by_name))]
        except ToolError:
            titles = ", ".join(sorted(r.product for r in self.recipes.values()))
            raise ToolError(f"{NO_RECIPE} {name!r}. Recipes: {titles}") from None

    def get_recipe(self, product: str) -> Recipe:
        return self.find(product).model_copy(update={"review": []})

    def recipe_json(self, product: str) -> dict[str, Any]:
        """`get_recipe` as the tool returns it, with `time.total_min` = active + inactive,
        so the model reads the total instead of adding (it reported inactive alone, #64)."""
        data = json.loads(self.get_recipe(product).dump())
        parts = [p for p in data["time"].values() if p]
        if parts:
            data["time"]["total_min"] = {k: tidy(sum(p[k] for p in parts)) for k in ("min", "max")}
        return data

    def scale_recipe(self, doc_id: str, servings: float) -> Scaled:
        if not math.isfinite(servings) or servings <= 0:
            raise ToolError("servings must be positive")
        r = self.find(doc_id)
        if r.servings is None:
            raise ToolError(f"{r.product} gives no number of servings, so it can't be scaled")
        base = r.servings.min
        factor = servings / base
        notes = []
        if r.servings.max != base:
            notes.append(
                f"The recipe makes {base:g}-{r.servings.max:g} {r.servings.unit}; "
                f"scaled from the lower end ({base:g})."
            )
        fixed = [i.name for i in r.ingredients if i.qty is None]
        if fixed and factor != 1:
            notes.append(f"No quantity given, adjust to taste: {', '.join(fixed)}.")

        def scale(q: float | None) -> float | None:
            return None if q is None else tidy(q * factor)

        return Scaled(
            doc_id=r.doc_id,
            product=r.product,
            servings=servings,
            unit=r.servings.unit,
            factor=round(factor, 4),
            ingredients=[
                i.model_copy(update={"qty": scale(i.qty), "qty_max": scale(i.qty_max)})
                for i in r.ingredients
            ],
            note=" ".join(notes) or None,
        )

    def find_by_allergen(self, allergen: str, exclude: bool = True) -> AllergenResult:
        """`allergen` may be an EU-14 name or a common word for one ('dairy', 'almonds')."""
        wanted = [a for a in EU14 if a == allergen.strip().lower()] or allergens_in(allergen)
        if not wanted:
            raise ToolError(f"unknown allergen {allergen!r}. EU-14 allergens: {', '.join(EU14)}")
        matches: list[Match] = []
        for r in sorted(self.recipes.values(), key=lambda r: r.doc_id):
            a = r.allergens
            for name in wanted:
                if name in a.contains:
                    matches.append(
                        Match(doc_id=r.doc_id, product=r.product, allergen=name, how="contains")
                    )
                elif name in a.may_contain:
                    matches.append(
                        Match(doc_id=r.doc_id, product=r.product, allergen=name, how="may contain")
                    )
                matches += [
                    Match(
                        doc_id=r.doc_id,
                        product=r.product,
                        allergen=name,
                        how="conditional",
                        detail=c.if_,
                    )
                    for c in a.conditional
                    if c.allergen == name
                ]
                matches += [
                    Match(
                        doc_id=r.doc_id,
                        product=r.product,
                        allergen=name,
                        how="unreviewed",
                        detail=line,
                    )
                    for line in r.review
                    if line.startswith("allergens") and name in allergens_in(line)
                ]
        hit = {m.doc_id for m in matches}
        recipes = [
            r.product
            for r in sorted(self.recipes.values(), key=lambda r: r.doc_id)
            if (r.doc_id in hit) != exclude
        ]
        return AllergenResult(allergens=wanted, exclude=exclude, recipes=recipes, matches=matches)
