"""Rules vs agent vs combined, against the gold manifest (SPEC §13, experiment 4).

Gold is `config/manifest.yaml`, the reviewed labels. Per labeller:
- label accuracy: include matches, and for included files the domain matches too;
- trap recall: of the files gold excludes, the share the labeller also excludes;
- flags found: of gold's flags, the share the labeller raised.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from bakers.core.config import ManifestEntry


@dataclass(frozen=True)
class Score:
    accuracy: float
    trap_recall: float
    flags_found: float
    wrong: list[str]  # files whose label is wrong


def score(labels: Mapping[str, ManifestEntry], gold: Mapping[str, ManifestEntry]) -> Score:
    files = sorted(set(labels) & set(gold))
    wrong = [
        f
        for f in files
        if labels[f].include != gold[f].include
        or (gold[f].include and labels[f].domain != gold[f].domain)
    ]
    traps = [f for f in files if not gold[f].include and not gold[f].secret]
    caught = [f for f in traps if not labels[f].include]
    want = [(f, fl) for f in files for fl in gold[f].flags]
    found = [(f, fl) for f, fl in want if fl in labels[f].flags]
    return Score(
        accuracy=round(1 - len(wrong) / len(files), 3) if files else 0.0,
        trap_recall=round(len(caught) / len(traps), 3) if traps else 1.0,
        flags_found=round(len(found) / len(want), 3) if want else 1.0,
        wrong=wrong,
    )


def table(rows: Mapping[str, Score]) -> str:
    lines = [
        "| Labeller | Label accuracy | Trap recall | Flags found | Wrong |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, s in rows.items():
        lines.append(
            f"| {name} | {s.accuracy:.0%} | {s.trap_recall:.0%} | {s.flags_found:.0%} "
            f"| {', '.join(s.wrong) or '-'} |"
        )
    return "\n".join(lines)
