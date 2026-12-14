"""Evidence-table helpers for review mode.

The evidence table (``stage-14/evidence_table.json``) is the review's ground
truth: one row per included study with the values extracted from it. These
helpers collect the numbers it contains and check that numbers printed in
the paper's tables can be traced back to it.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

_NUM_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])")
# Table numbers that are structural, not data (row/rank indices).
_STRUCTURAL = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0}


def load_evidence_rows(text: str | None) -> list[dict[str, Any]]:
    """Parse ``evidence_table.json`` text into a list of study rows."""
    if not text:
        return []
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return []
    rows = data.get("studies") if isinstance(data, dict) else data
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def _numbers_in(value: Any) -> Iterable[float]:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            yield float(value)
        return
    if isinstance(value, str):
        for m in _NUM_RE.finditer(value.replace(",", "")):
            try:
                yield float(m.group(0))
            except ValueError:
                continue
        return
    if isinstance(value, dict):
        for v in value.values():
            yield from _numbers_in(v)
        return
    if isinstance(value, (list, tuple)):
        for v in value:
            yield from _numbers_in(v)


def evidence_values(rows: list[dict[str, Any]]) -> set[float]:
    """Every number that appears anywhere in the evidence rows."""
    values: set[float] = set()
    for row in rows:
        values.update(_numbers_in(row))
    return values


def _matches(num: float, known: set[float]) -> bool:
    """Match *num* to a known value, allowing % <-> fraction conversion.

    Whole numbers (years, sample sizes, counts) must match exactly; decimals
    get a small tolerance for rounding (e.g. 65.47 reported as 65.5).
    """
    for k in known:
        for cand in (k, k * 100.0, k / 100.0):
            if float(num).is_integer() and float(cand).is_integer():
                if num == cand:
                    return True
                continue
            if abs(num - cand) <= max(abs(cand) * 0.005, 0.005):
                return True
    return False


@dataclass
class NumberCheck:
    checked: int = 0
    matched: int = 0
    unmatched: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "matched": self.matched,
            "unmatched_count": len(self.unmatched),
            "unmatched": self.unmatched[:30],
        }


def check_table_numbers(paper_md: str, known: set[float]) -> NumberCheck:
    """Check numbers inside markdown table rows against *known* values.

    Only table cells are checked: they are where extracted results are
    reported. Small integers (0-10) are treated as structural and skipped.
    Nothing is modified — callers decide how to report unmatched numbers.
    """
    result = NumberCheck()
    for line_no, line in enumerate(paper_md.splitlines(), start=1):
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.count("|") >= 2):
            continue
        if re.fullmatch(r"\|?[\s:|-]+\|?", stripped):
            continue  # separator row
        for m in _NUM_RE.finditer(stripped.replace(",", "")):
            try:
                num = float(m.group(0))
            except ValueError:
                continue
            if num in _STRUCTURAL:
                continue
            result.checked += 1
            if _matches(num, known):
                result.matched += 1
            else:
                result.unmatched.append({"value": m.group(0), "line": line_no})
    return result
