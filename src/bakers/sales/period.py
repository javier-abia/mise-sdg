"""`period` strings → date windows (SPEC §7). "Now" comes from `config/app.yaml`.

A window is clipped to the data (first sale → now). A clipped window is `partial`, so
`2025` and `ytd` both mean Jan 1 → Jun 13 and say so.

Comparisons are like-for-like: the other window covers the same calendar days, shifted by
one unit (`previous`) or by one year (`yoy`). June 1-13 compares with May 1-13 and
2025 (to Jun 13) with Jan 1 → Jun 13 2024.
"""

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from fastmcp.exceptions import ToolError

Compare = Literal["yoy", "previous"]
VALID = "2024, 2024-Q3, 2024-05, last_month, ytd, all"
ONE_DAY = timedelta(days=1)
UNIT_MONTHS = {"year": 12, "quarter": 3, "month": 1}


@dataclass(frozen=True)
class Period:
    label: str
    start: date
    end: date  # inclusive
    unit: Literal["year", "quarter", "month", "all"]
    partial: bool

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "days": self.days,
            "partial": self.partial,
        }


def shift_months(d: date, months: int) -> date:
    """Same day of month, `months` later (negative: earlier), clamped to the month's end."""
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def _window(text: str, now: date) -> tuple[str, date, date, Literal["year", "quarter", "month"]]:
    if text == "ytd":
        return str(now.year), date(now.year, 1, 1), date(now.year, 12, 31), "year"
    if text == "last_month":
        start = shift_months(now.replace(day=1), -1)
        return f"{start:%Y-%m}", start, shift_months(start, 1).replace(day=1), "month"
    if m := re.fullmatch(r"(\d{4})", text):
        y = int(m[1])
        return text, date(y, 1, 1), date(y, 12, 31), "year"
    if m := re.fullmatch(r"(\d{4})-Q([1-4])", text, re.IGNORECASE):
        start = date(int(m[1]), 3 * int(m[2]) - 2, 1)
        return text.upper(), start, shift_months(start, 3).replace(day=1), "quarter"
    if (m := re.fullmatch(r"(\d{4})-(\d{2})", text)) and 1 <= int(m[2]) <= 12:
        start = date(int(m[1]), int(m[2]), 1)
        return text, start, shift_months(start, 1).replace(day=1), "month"
    raise ToolError(f"invalid period {text!r}. Valid forms: {VALID}")


def parse_period(text: str, now: date, first: date) -> Period:
    """`first` is the first day with data. Raises a ToolError the agent can retry on."""
    text = text.strip().lower()
    if text == "all":
        return Period("all", first, now, "all", partial=False)
    try:
        label, start, end, unit = _window(text, now)
    except ValueError as e:  # a year date() can't hold, e.g. 0000 or 9999-12
        raise ToolError(f"invalid period {text!r}. Valid forms: {VALID}") from e
    if unit != "year":  # month/quarter `end` above is the next unit's first day
        end -= ONE_DAY
    if end < first or start > now:
        raise ToolError(f"no data for {label}: data covers {first} → {now}")
    clipped_start, clipped_end = max(start, first), min(end, now)
    partial = (clipped_start, clipped_end) != (start, end)
    return Period(label, clipped_start, clipped_end, unit, partial)


def _label(start: date, unit: str) -> str:
    if unit == "year":
        return str(start.year)
    if unit == "quarter":
        return f"{start.year}-Q{(start.month - 1) // 3 + 1}"
    return f"{start:%Y-%m}"


def comparison(p: Period, compare: Compare, first: date) -> tuple[Period, Period] | None:
    """(current, other) covering the same calendar days, or None when the other has no data.

    A full unit compares with the full unit before (Mar → all of Feb). A clipped one
    compares the same days (Jun 1-13 → May 1-13). When the other window starts before the
    data does, both are trimmed to the same days (2023 vs 2022 compares Apr 1 → Dec 31).
    """
    if p.unit == "all":
        raise ToolError("period 'all' has nothing to compare with; pick a year, quarter or month")
    months = 12 if compare == "yoy" else UNIT_MONTHS[p.unit]
    start = shift_months(p.start, -months)
    if p.partial:  # same days: Jun 1-13 -> May 1-13 (clamped: Mar 30 -> Feb 28)
        end = shift_months(p.end, -months)
    else:  # the whole earlier unit: all of March -> all of February
        end = shift_months(p.end + ONE_DAY, -months) - ONE_DAY
    if end < first:
        return None
    current = p
    if start < first:
        start = first
        current = Period(p.label, shift_months(first, months), p.end, p.unit, partial=True)
    other = Period(_label(start, p.unit), start, end, p.unit, partial=current.partial)
    return current, other
