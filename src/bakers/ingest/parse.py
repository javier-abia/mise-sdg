"""Parsing (SPEC §5): every dataset file to one normalised markdown shape.

Output shape, whatever the source format: the first heading is `# Title`, every other
heading is `## Heading`, list items are `- item` or `1. item`. Recipes are then checked
against the 7-section template; PDFs that fail are re-parsed with `pdftotext`.
"""

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import anydoc

SECTIONS = (
    "Ingredients",
    "Preparation time",
    "Utensils needed",
    "Preparation instructions",
    "Number of servings",
    "Nutritional information",
    "Allergen information",
)
# Files are picked by extension, never by name (`file_29.docx` breaks `file_0NN`).
# CSVs are the sales and review data, loaded elsewhere.
SUFFIXES = {".pdf", ".docx", ".xlsx", ".md", ".txt"}

Parser = Literal["anydoc", "text", "pdftotext"]
# pass: all 7 sections in order. fail: looks like a recipe but doesn't (flag it).
# n/a: not a recipe (fewer than 2 template headings).
Template = Literal["pass", "fail", "n/a"]


@dataclass(frozen=True)
class Parsed:
    path: Path
    text: str
    parser: Parser
    template: Template
    sha256: str  # of the source file's bytes; the manifest pins it

    @property
    def doc_id(self) -> str:
        return self.path.stem


def discover(dataset_dir: Path) -> list[Path]:
    return sorted(p for p in dataset_dir.iterdir() if p.suffix.lower() in SUFFIXES)


def parse(path: Path) -> Parsed:
    suffix = path.suffix.lower()
    if suffix == ".md":
        doc = _parsed(path, normalise_markdown(path.read_text()), "text")
    elif suffix == ".txt":
        doc = _parsed(path, text_to_markdown(path.read_text()), "text")
    else:
        doc = _parsed(path, normalise_markdown(anydoc.to_markdown(str(path))), "anydoc")

    if doc.template == "fail" and suffix == ".pdf":
        fallback = _parsed(path, text_to_markdown(_pdftotext(path)), "pdftotext")
        if fallback.template == "pass":
            return fallback
    return doc


def _parsed(path: Path, text: str, parser: Parser) -> Parsed:
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    return Parsed(path=path, text=text, parser=parser, template=check_template(text), sha256=sha256)


def _pdftotext(path: Path) -> str:
    cmd = ["pdftotext", "-layout", str(path), "-"]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def _section(heading: str) -> str | None:
    """The template section this heading names, e.g. 'Nutritional information (per serving)'."""
    for s in SECTIONS:
        if re.fullmatch(rf"{s}\s*(\(.*\))?\s*:?", heading.strip(), re.IGNORECASE):
            return s
    return None


def check_template(markdown: str) -> Template:
    found = [
        s for line in markdown.splitlines() if line.startswith("## ") and (s := _section(line[3:]))
    ]
    if len(set(found)) < 2:
        return "n/a"
    # A file holding the whole recipe twice (022) still passes; chunk dedup removes the copy.
    n = len(SECTIONS)
    ok = len(found) % n == 0 and all(
        tuple(found[i : i + n]) == SECTIONS for i in range(0, len(found), n)
    )
    return "pass" if ok else "fail"


_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
_BOLD_LINE = re.compile(r"^\*\*([^*]+)\*\*$")  # AnyDoc renders docx headings as bold lines


def normalise_markdown(markdown: str) -> str:
    out: list[str] = []
    seen_title = False
    for line in markdown.splitlines():
        m = _MD_HEADING.match(line.strip()) or _BOLD_LINE.match(line.strip())
        if m:
            level = "##" if seen_title or _section(m[1]) else "#"
            seen_title = True
            line = f"{level} {m[1].strip()}"
        out.append(line)
    return "\n".join(out).strip() + "\n"


_BULLET = re.compile(r"^\s*[●•▪◦○■-]\s*(.*)$")
_NUMBERED = re.compile(r"^\s*(\d+)\.\s+(.*)$")


def text_to_markdown(text: str) -> str:
    """Plain text (txt files, `pdftotext -layout`) to the same shape as `normalise_markdown`.

    Unindented lines are headings (template sections, the title, or a short line ending in
    ':') or paragraphs; indented lines continue the list item or paragraph above them.
    """
    blocks: list[str] = []
    open_block = False  # the last block can take continuation lines
    seen_title = False
    for raw in text.replace("\f", "\n").splitlines():
        line = raw.rstrip()
        if not line.strip():
            open_block = False
            continue
        if m := _BULLET.match(line):
            blocks.append(f"- {m[1].strip()}")
            open_block = True
        elif m := _NUMBERED.match(line):
            blocks.append(f"{m[1]}. {m[2].strip()}")
            open_block = True
        elif not line[0].isspace() and (
            _section(line) or not seen_title or (line.endswith(":") and len(line) < 80)
        ):
            blocks.append(f"{'##' if seen_title or _section(line) else '#'} {line.strip()}")
            seen_title = True
            open_block = False
        elif open_block:
            blocks[-1] += f" {line.strip()}"
        else:
            blocks.append(line.strip())
            open_block = True
    out: list[str] = []
    for b in blocks:
        is_item = b.startswith("- ") or bool(_NUMBERED.match(b))
        prev_item = bool(out) and (out[-1].startswith("- ") or bool(_NUMBERED.match(out[-1])))
        if out and not (is_item and prev_item):
            out.append("")
        out.append(b)
    return "\n".join(out) + "\n"
