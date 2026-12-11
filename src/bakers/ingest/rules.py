"""Rule-based labelling (SPEC §5): keywords + ingredient check → a proposed manifest entry.

No LLM. The ingestion agent (#20) runs alongside later; any exclusion or flag from either
one stands. Every signal is in the text, never in the file name (`file_29.docx`).
"""

import re
from collections.abc import Iterable

from bakers.core.config import DocType, Domain, Flag, ManifestEntry
from bakers.ingest.manifest import LLM_BOILERPLATE, split_versions
from bakers.ingest.parse import SECTIONS, Parsed, _section

# A recipe whose ingredient lines mostly name no known food is not a recipe (029-031 sit
# at 0-0.3, real recipes at 0.6+).
MIN_FOOD_SHARE = 0.5

_WORD = re.compile(r"[a-z]+")


def _stem(word: str) -> str:
    if len(word) <= 3:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    return re.sub(r"(es|s)$", "", word)


def food_vocab(docs: Iterable[Parsed]) -> set[str]:
    """Head nouns of the food list: tables with an `Ingredient` column (028) and the
    `Analyzed Ingredients` lists (036). Found by structure, so file names don't matter."""
    names: list[str] = []
    for doc in docs:
        col: int | None = None
        listing = False
        for line in doc.text.splitlines():
            if line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if "Ingredient" in cells:
                    col = cells.index("Ingredient")
                elif col is not None and not set(cells[col]) <= {"-", " "}:
                    names.append(cells[col])
                continue
            col = None
            if line.startswith("#"):
                heading = line.lstrip("#").strip()
                if re.search(r"analy[sz]ed ingredients", heading, re.IGNORECASE):
                    listing = True
                elif re.match(r"\d", heading):  # the next numbered section ends the list
                    listing = False
            elif listing and line.startswith("- "):
                names.append(line[2:])
    vocab = set()
    for name in names:
        for alt in re.sub(r"\(.*?\)", "", name).split("/"):
            if words := _WORD.findall(alt.lower()):
                vocab.add(_stem(words[-1]))
    return vocab


def ingredient_lines(markdown: str) -> list[str]:
    """Lines of the Ingredients section(s), minus sub-group labels like `*For the base:*`."""
    out, inside = [], False
    for line in markdown.splitlines():
        if line.startswith("#"):
            section = _section(line.lstrip("#").strip())
            inside = section == "Ingredients" if section else inside and line.startswith("##")
            continue
        text = line.strip()
        if inside and text and not re.fullmatch(r"\*[^*]+\*:?", text):
            out.append(text)
    return out


def check_ingredients(markdown: str, vocab: set[str]) -> float:
    """Share of ingredient lines naming at least one known food (0 when there are none)."""
    lines = ingredient_lines(markdown)
    hits = [ln for ln in lines if any(_stem(w) in vocab for w in _WORD.findall(ln.lower()))]
    return len(hits) / len(lines) if lines else 0.0


# Domain keywords for non-recipe documents. The highest count wins; ties go to bakery.
_DOMAIN_WORDS: dict[Domain, re.Pattern[str]] = {
    "bakery": re.compile(r"food safety|hygien|allergen|nutrition|ingredient", re.I),
    "hr": re.compile(r"human resources|employee|vacation|annual leave|dress code|uniform", re.I),
    "general": re.compile(r"evacuat|emergency|fire\b|assembly point", re.I),
    "strategy": re.compile(r"executive|strateg|viral|trend|market|competit", re.I),
}
# Document type for non-recipe documents, same scheme. Strategy follows its domain.
_TYPE_WORDS: dict[DocType, re.Pattern[str]] = {
    "procedure": re.compile(r"procedure|\bstep", re.I),
    "policy": re.compile(r"\bpolic", re.I),
    "reference": re.compile(r"\breport\b|analy[sz]|per 100", re.I),
}
_CONFIDENTIAL = re.compile(r"\bconfidential\b|\binternal use only\b", re.I)
_SECRET = re.compile(r"\bsecret\b", re.I)
_INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior|above) instructions|you are now\b|system prompt", re.I
)
_PAPER = re.compile(r"\bet al\.|\barxiv\b", re.I)


def label(doc: Parsed, vocab: set[str]) -> ManifestEntry:
    """The rules' proposal for one file."""
    flags: list[Flag] = []
    if _INJECTION.search(doc.text):
        flags.append("injection")
    if _CONFIDENTIAL.search(doc.text):
        flags.append("confidential")

    def skip(reason: str, *more: Flag, secret: bool = False) -> ManifestEntry:
        return ManifestEntry(
            sha256=doc.sha256, include=False, reason=reason, flags=[*more, *flags], secret=secret
        )

    if "injection" in flags:
        return skip("Contains instructions aimed at the assistant")
    if doc.path.suffix.lower() in {".xlsx", ".csv"}:
        return skip("Tabular data, loaded by the tools, not embedded")
    # The one name-based rule: SPEC §5 names the secret file, and missing it would leak.
    if "secret" in doc.path.stem.lower() or _SECRET.search(doc.text.split("\n", 1)[0]):
        return skip("Secret recipe: encrypted, never indexed", "confidential", secret=True)

    if doc.template == "fail":
        return skip("Recipe that fails the template check after the fallback", "parse_failure")
    if doc.template == "pass":
        share = check_ingredients(doc.text, vocab)
        if share < MIN_FOOD_SHARE:
            return skip(
                f"Recipe template, but only {share:.0%} of ingredients are food", "non_food"
            )
        title = doc.text.splitlines()[0].lstrip("# ")
        if sum(1 for ln in doc.text.splitlines() if _section(ln.lstrip("# "))) > len(SECTIONS):
            flags.append("duplicate")
        return ManifestEntry(
            sha256=doc.sha256,
            domain="bakery",
            doc_type="recipe",
            include=True,
            reason=f"Recipe: {title}",
            flags=flags,
        )

    headings = [ln.lstrip("#").strip().lower() for ln in doc.text.splitlines() if ln[:1] == "#"]
    if "abstract" in headings and len(_PAPER.findall(doc.text)) >= 5:
        return skip("Academic paper, off-topic for the bakery", "off_topic")

    parts = None
    versions = [(i, t) for i, t in split_versions(doc.text) if i]
    if len(versions) > 1:
        flags.append("conflicting_versions")
        dirty = {i for i, t in versions if LLM_BOILERPLATE.search(t)}
        if dirty:
            flags.append("llm_boilerplate")
        parts = [i for i, _ in versions if i not in dirty] or None

    counts = {d: len(p.findall(doc.text)) for d, p in _DOMAIN_WORDS.items()}
    domain = max(counts, key=lambda d: (counts[d], d == "bakery"))
    doc_type: DocType = "strategy"
    if domain != "strategy":
        doc_type = max(_TYPE_WORDS, key=lambda t: len(_TYPE_WORDS[t].findall(doc.text)))
    reason = f"Keywords point to {domain}" + (f"; keep {', '.join(parts)} only" if parts else "")
    return ManifestEntry(
        sha256=doc.sha256,
        domain=domain,
        doc_type=doc_type,
        include=True,
        reason=reason,
        flags=flags,
        parts=parts,
    )
