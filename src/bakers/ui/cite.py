"""Inline citations (SPEC §10): the answer's `[doc_id §section]` markers become numbered
superscripts that match the numbered source cards under it. No Streamlit here."""

import re
from html import escape
from typing import Any

CITATION = re.compile(r"\s*\[([^\[\]\n]+?§[^\[\]\n]+?)\]")


def cite_key(doc_id: str, section: str | None) -> str:
    return f"{doc_id.strip()} §{(section or '').strip().lower()}"


def number_sources(text: str, sources: list[dict[str, Any]]) -> dict[str, int]:
    """Number the doc sources in the order the answer first cites them; the ones it doesn't
    cite come after. A marker with no matching source still gets a number."""
    numbers: dict[str, int] = {}
    for m in CITATION.finditer(text):
        doc_id, _, section = m[1].partition("§")
        numbers.setdefault(cite_key(doc_id, section), len(numbers) + 1)
    for s in sources:
        if s["kind"] == "docs":
            numbers.setdefault(cite_key(s["doc_id"], s.get("section")), len(numbers) + 1)
    return numbers


def answer_html(text: str, numbers: dict[str, int], titles: dict[str, str]) -> str:
    """Markdown with each inline [doc_id §section] marker as a numbered superscript that
    matches its source card. The text comes from the model and the documents, so no HTML
    of its own gets through."""

    def sup(m: re.Match[str]) -> str:
        doc_id, _, section = m[1].partition("§")
        key = cite_key(doc_id, section)
        n = numbers.get(key, "?")
        tip = escape(titles.get(key, f"{doc_id.strip()} · {section.strip()}"), quote=True)
        return f'<sup class="mise-cite" title="{tip}">{n}</sup>'

    safe = text.replace("&", "&amp;").replace("<", "&lt;")
    return CITATION.sub(sup, safe)
