"""Chunking (SPEC §5): approved documents → payload-ready chunks.

- Recipes: one chunk per template section, prefixed with the title
  ("Lemon Pie — Allergen information: …"), rendered from the same `sections()` read
  the recipe JSON comes from.
- Other documents: split by heading and packed greedily up to `MAX_TOKENS`; a block
  that is too big on its own is split by line. A table of contents is dropped.
- A chunk repeating one of its document's chunks is dropped. A backstop: 022 holds its
  recipe twice, but `sections()` already reads only the first copy.
"""

import hashlib
import math
import re
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, computed_field

from bakers.core.config import DocType, Domain
from bakers.ingest.parse import SECTIONS
from bakers.ingest.recipe import Allergen, Recipe, sections

# The token budget per chunk (3 chunks fill ~750 tokens of the prompt, SPEC §11).
MAX_TOKENS = 250
# bge-m3 gives 0.21-0.40 tokens per character on this dataset, so 2.5 characters per
# token never undercounts; most chunks end up at 150-250 real tokens. Offline on purpose:
# chunking needs no running service.
CHARS_PER_TOKEN = 2.5


def tokens(text: str) -> int:
    """An upper bound on the bge-m3 token count."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


class Chunk(BaseModel):
    """One Qdrant point's payload (SPEC §5)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str
    source: str  # the dataset file name
    domain: Domain
    doc_type: DocType
    product: str | None = None
    # Recipes: the template section. Documents: the first heading in the chunk.
    section: str | None = None
    allergens: list[Allergen] = []  # recipes: "contains"
    # Recipes: "may contain" and conditional ones. A safety filter checks both lists.
    may_contain: list[Allergen] = []
    page: int | None = None  # parsers give no page numbers yet
    chunk_index: int
    text: str

    @computed_field
    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def recipe_chunks(source: str, domain: Domain, markdown: str, recipe: Recipe) -> list[Chunk]:
    """One chunk per template section; a section over budget is split by line."""
    title, secs = sections(markdown)
    a = recipe.allergens
    may_contain = list(dict.fromkeys([*a.may_contain, *(c.allergen for c in a.conditional)]))
    out = []
    for name in SECTIONS:
        lines, group = [], None
        for g, item in secs.get(name, []):
            if g != group and g:
                lines.append(f"{g}:")
            group = g
            lines.append(f"- {item}")
        prefix = f"{title} — {name}:\n"
        for piece in _split("\n".join(lines), MAX_TOKENS - tokens(prefix)):
            out.append(
                Chunk(
                    doc_id=recipe.doc_id,
                    source=source,
                    domain=domain,
                    doc_type="recipe",
                    product=recipe.product,
                    section=name,
                    allergens=recipe.allergens.contains,
                    may_contain=may_contain,
                    chunk_index=len(out),
                    text=prefix + piece,
                )
            )
    return out


_TOC = re.compile(r"(table of )?contents", re.I)


def _norm(line: str) -> str:
    return re.sub(r"^[\s#*\-•●]+|[\s*:.]+$", "", line).lower()


def _drop_toc(parts: list[tuple[str | None, str]]) -> list[tuple[str | None, str]]:
    """Drop a table of contents: from its heading up to the first heading it lists (035).

    If no later heading repeats an entry, it wasn't a TOC (e.g. a "Contents" section of
    a kit), and nothing is dropped.
    """
    start = next((i for i, (h, _) in enumerate(parts) if h and _TOC.fullmatch(h)), None)
    if start is None:
        return parts
    entries: set[str] = set()
    for end in range(start, len(parts)):
        h, body = parts[end]
        if end > start and h and _norm(h) in entries:
            return parts[:start] + parts[end:]
        entries |= {_norm(x) for x in [h or "", *body.splitlines()] if x.strip()}
    return parts


def blocks(markdown: str) -> tuple[str, list[tuple[str | None, str]]]:
    """Title and [(heading, body)] in order, table of contents dropped.

    Text under no heading, or right under the title, has heading None. A heading with no
    body (035's "Module 1: …") is kept as context for the next one.
    """
    title, parts = "", []
    heading: str | None = None
    body: list[str] = []
    for line in [*markdown.splitlines(), "#"]:
        if not line.startswith("#"):
            body.append(line)
            continue
        if heading or "\n".join(body).strip():
            parts.append((heading, "\n".join(body).strip()))
        heading, body = line.lstrip("#").strip().rstrip(":"), []
        if line.startswith("# ") and not title and not _TOC.fullmatch(heading):
            title, heading = heading, None
    parts = _drop_toc(parts)
    if not title:  # 035: the title is the first cell of the table above its TOC
        first = next((b for h, b in parts if h is None), "")
        cells = [c.strip() for c in first.split("\n", 1)[0].split("|") if c.strip()]
        title = cells[0] if cells else ""
    merged: list[tuple[str | None, str]] = []
    carry: list[str] = []
    for h, b in parts:
        if h is not None and not b:
            carry.append(h)
            continue
        merged.append((" / ".join([*carry, h]) if h else None, b))
        carry = []
    if carry:
        merged.append((" / ".join(carry), ""))
    return title, merged


def _split(text: str, budget: int) -> list[str]:
    """Pack lines into pieces of at most `budget` tokens. An overlong line is cut at spaces."""
    lines: list[str] = []
    for line in text.splitlines():
        while tokens(line) > budget and " " in line[: budget * int(CHARS_PER_TOKEN)]:
            cut = line.rindex(" ", 0, budget * int(CHARS_PER_TOKEN))
            lines.append(line[:cut])
            line = line[cut + 1 :]
        lines.append(line)
    pieces, cur = [], ""
    for line in lines:
        joined = f"{cur}\n{line}" if cur else line
        if cur and tokens(joined) > budget:
            pieces.append(cur)
            cur = line
        else:
            cur = joined
    return [*pieces, cur] if cur.strip() else pieces


def doc_chunks(
    doc_id: str, source: str, domain: Domain, doc_type: DocType, markdown: str
) -> list[Chunk]:
    """Heading blocks packed up to the budget. Text: "Title — Heading:\nbody\n\n## Next…"."""
    title, parts = blocks(markdown)
    budget = MAX_TOKENS - tokens(f"{title} — :")
    packed: list[tuple[str | None, str]] = []  # (first heading, markdown)
    for heading, body in parts:
        head = f"## {heading}\n" if heading else ""
        # Each piece of a long block repeats its heading, so it reads on its own.
        for piece in (head + p for p in _split(body, budget - tokens(head)) or [""]):
            if packed and tokens(f"{packed[-1][1]}\n\n{piece}") <= budget:
                packed[-1] = (packed[-1][0], f"{packed[-1][1]}\n\n{piece}")
            else:
                packed.append((heading, piece))
    return [
        Chunk(
            doc_id=doc_id,
            source=source,
            domain=domain,
            doc_type=doc_type,
            section=heading,
            chunk_index=i,
            text=f"{title} — " + (re.sub(r"^## (.*)", r"\1:", text, count=1) if heading else text),
        )
        for i, (heading, text) in enumerate(packed)
    ]


def dedupe(chunks: Iterable[Chunk]) -> list[Chunk]:
    """Drop a chunk whose text its document already has; renumber `chunk_index`.

    Per document, never across them: the same text in two domains stays in both
    collections, or a role could lose a chunk it is allowed to read.
    """
    seen: dict[str, set[str]] = {}
    out = []
    for c in chunks:
        doc = seen.setdefault(c.doc_id, set())
        if c.content_hash in doc:
            continue
        doc.add(c.content_hash)
        out.append(c.model_copy(update={"chunk_index": len(doc) - 1}))
    return out
