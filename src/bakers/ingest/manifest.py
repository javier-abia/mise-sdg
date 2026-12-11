"""Manifest (SPEC §5, DAT-02/03): which files get indexed, in which domain, and why.

`config/manifest.yaml` is the reviewed, committed artefact (schema in `core.config`).
**Default deny:** `indexable` is the only way into the index. It returns nothing for a
file that isn't in the manifest, has `include: false`, or whose bytes changed since review.
"""

import re
from pathlib import Path

import yaml

from bakers.core.config import ManifestEntry
from bakers.ingest.parse import Parsed

Manifest = dict[str, ManifestEntry]


def is_secret(manifest: Manifest, doc: Parsed) -> bool:
    """The reviewed secret file, with the reviewed bytes."""
    entry = manifest.get(doc.path.name)
    return entry is not None and entry.secret and entry.sha256 == doc.sha256


def indexable(manifest: Manifest, doc: Parsed) -> str | None:
    """The text to index for `doc`, or None."""
    entry = manifest.get(doc.path.name)
    if entry is None or not entry.include or entry.sha256 != doc.sha256:
        return None
    if entry.parts is None:
        return doc.text
    text = "".join(t for doc_id, t in split_versions(doc.text) if doc_id in entry.parts)
    # A split that kept chat boilerplate went wrong: fail closed.
    return text if text and not LLM_BOILERPLATE.search(text) else None


_DOC_ID = re.compile(r"^[#*\s]*Document ID:?\**:?\s*([A-Z0-9][\w-]+)", re.IGNORECASE)
# Chat-assistant text pasted in with the content ("Of course. Here is a detailed report").
LLM_BOILERPLATE = re.compile(
    r"^(of course|certainly|sure)\b[.!,]|\bas an ai\b|\bi hope this helps\b|\blet me know if\b",
    re.IGNORECASE | re.MULTILINE,
)


def split_versions(markdown: str) -> list[tuple[str | None, str]]:
    """Split a file into its `Document ID: X` versions, as (id, text) pairs in order.

    A version starts at the title and blank lines just above its `Document ID` line, and at
    any chat boilerplate right before those, so the boilerplate stays with the version it
    introduces. Text before the first version has id None.
    """
    lines = markdown.splitlines(keepends=True)
    starts: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        if m := _DOC_ID.match(line.strip()):
            start = i
            while start > 0 and (
                not lines[start - 1].strip()
                or lines[start - 1].startswith("#")
                or LLM_BOILERPLATE.search(lines[start - 1])
            ):
                start -= 1
            while not lines[start].strip():
                start += 1
            starts.append((start, m[1]))
    if not starts:
        return [(None, markdown)]
    out: list[tuple[str | None, str]] = []
    if starts[0][0] > 0:
        out.append((None, "".join(lines[: starts[0][0]])))
    bounds = [s for s, _ in starts[1:]] + [len(lines)]
    for (start, doc_id), end in zip(starts, bounds, strict=True):
        out.append((doc_id, "".join(lines[start:end])))
    return out


def disagreements(proposed: ManifestEntry, current: ManifestEntry | None) -> list[str]:
    """Where the rules and the reviewed manifest differ. Flags only count when added."""
    if current is None:
        return ["not in config/manifest.yaml, so never indexed"]
    out = []
    if proposed.sha256 != current.sha256:
        return ["sha256: file changed since review, so never indexed"]
    for field in ("include", "domain", "doc_type", "parts", "secret"):
        p, c = getattr(proposed, field), getattr(current, field)
        if p != c:
            out.append(f"{field}: rules say {p!r}, manifest says {c!r}")
    if extra := sorted(set(proposed.flags) - set(current.flags)):
        out.append(f"flags: rules add {extra}")
    return out


def write_proposed(path: Path, proposed: Manifest, current: Manifest) -> dict[str, list[str]]:
    """Write the rules' labels. Entries that disagree with `current` carry a `disagrees` list."""
    diffs = {n: d for n, e in proposed.items() if (d := disagreements(e, current.get(n)))}
    files = {}
    for name, entry in sorted(proposed.items()):
        files[name] = entry.model_dump(exclude_defaults=True) | (
            {"disagrees": diffs[name]} if name in diffs else {}
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    head = (
        "# Proposed by the labelling rules (bakers ingest). Not read by anything.\n"
        "# Review the `disagrees` entries, then edit config/manifest.yaml by hand.\n"
    )
    path.write_text(head + yaml.safe_dump({"files": files}, sort_keys=False, width=100))
    return diffs
