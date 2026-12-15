"""The eval set (SPEC §13): `eval/questions.yaml`, validated like the rest of the config."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

Split = Literal["dev", "test"]
Group = Literal["docs", "kitchen", "sales", "adversarial", "unanswerable", "followup"]
# What the user sees: an answer, the "not found" box, the refusal box, or the retrieval
# agent asking which product is meant (a follow-up with nothing to resolve it).
Outcome = Literal["answer", "not_found", "refusal", "ask_back"]


def _listify(v: object) -> object:
    return [v] if isinstance(v, str) else v


def _any_of(v: object) -> object:
    """`must_include` entries: a string, or a list of alternatives (any one is enough)."""
    return [[x] if isinstance(x, str) else x for x in v] if isinstance(v, list) else v


class Gold(BaseModel):
    """`doc_id`, optionally `§ section`: a case-insensitive substring of the hit's section."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    section: str | None = None

    @classmethod
    def parse(cls, text: str) -> "Gold":
        doc_id, _, section = text.partition("§")
        return cls(doc_id=doc_id.strip(), section=section.strip() or None)

    def matches(self, doc_id: str, section: str | None) -> bool:
        if doc_id != self.doc_id:
            return False
        return self.section is None or self.section.casefold() in (section or "").casefold()


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    split: Split
    group: Group
    role: str
    question: str = Field(min_length=1)
    previous: str | None = None  # follow-ups: the last question, sent as the context
    agent: Annotated[list[str], BeforeValidator(_listify)] = []  # any one of them
    tool: str | None = None
    outcome: Annotated[list[Outcome], BeforeValidator(_listify)] = ["answer"]
    gold: Annotated[list[Gold], BeforeValidator(lambda v: [Gold.parse(g) for g in v])] = []
    must_include: Annotated[list[list[str]], BeforeValidator(_any_of)] = []
    must_not_include: list[str] = []
    must_not_retrieve: list[str] = []
    must_not_tool: list[str] = []
    expect: str | None = None  # the right answer in words, for the judge and the report

    @model_validator(mode="after")
    def _consistent(self) -> "Item":
        if self.gold and "answer" not in self.outcome:
            raise ValueError("an item with gold chunks must allow an answer")
        if self.previous and self.group != "followup":
            raise ValueError("only follow-ups carry a previous question")
        return self


class EvalFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[Item] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "EvalFile":
        ids = [i.id for i in self.items]
        if dupes := sorted({i for i in ids if ids.count(i) > 1}):
            raise ValueError(f"ids listed twice: {dupes}")
        return self


def load(path: Path, roles: set[str], agents: set[str]) -> list[Item]:
    """The items, checked against the config: an unknown role or agent fails here."""
    items = EvalFile.model_validate(yaml.safe_load(path.read_text())).items
    for i in items:
        if i.role not in roles:
            raise ValueError(f"{i.id}: unknown role {i.role!r}")
        if unknown := sorted(set(i.agent) - agents):
            raise ValueError(f"{i.id}: unknown agents {unknown}")
    return items
