"""Evidence-table helpers for review mode.

The evidence table (``stage-14/evidence_table.json``) is the review's ground
truth: one row per included study with the values extracted from it. These
helpers ground extracted values in each paper's own text (abstract and
evidence snippet), collect the numbers the review may print (evidence
values, PRISMA and study counts), and check or strip numbers in the paper's
tables and prose that cannot be traced back to them.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

_NUM_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?!\.?\d)(?![A-Za-z_])")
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


# Row fields whose digits are identifiers or rejected values, not evidence.
_NON_EVIDENCE_KEYS = frozenset({
    "card_id", "paper_id", "doi", "source", "url",
    "ungrounded_outcomes", "ungrounded_numbers",
})


def evidence_values(rows: list[dict[str, Any]]) -> set[float]:
    """Every number that appears in the evidence rows (identifiers excluded)."""
    values: set[float] = set()
    for row in rows:
        values.update(_numbers_in(
            {k: v for k, v in row.items() if k not in _NON_EVIDENCE_KEYS}
        ))
    return values


def _count_values(obj: Any) -> Iterable[int]:
    """Integer counts anywhere in a nested PRISMA/summary structure."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _count_values(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _count_values(v)


def review_known_values(
    rows: list[dict[str, Any]],
    prisma: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
) -> set[float]:
    """Numbers a review paper may print: evidence values, PRISMA and study counts.

    Complements (``n_studies - count``) and shares of the included studies
    (``count / n_studies`` as a percentage, whole or one decimal) are
    included so that honest derived counts and percentages are not flagged.
    """
    known = evidence_values(rows)
    counts: set[int] = set(_count_values(prisma or {}))
    summary = summary or {}
    n = summary.get("n_studies") or len(rows)
    study_counts = set(_count_values({k: v for k, v in summary.items() if k != "metrics"}))
    if isinstance(n, int) and n > 0:
        # "the remaining 34 studies" = included studies minus one category
        study_counts.update(n - c for c in list(study_counts) if 0 < c < n)
    counts.update(study_counts)
    for metric in (summary.get("metrics") or {}).values():
        if isinstance(metric, dict):
            known.update(_numbers_in({k: metric.get(k) for k in ("n_studies", "min", "max")}))
    known.update(float(c) for c in counts)
    if isinstance(n, int) and n > 0:
        for c in counts:
            if 0 < c <= n:
                share = 100.0 * c / n
                known.update({round(share), round(share, 1)})
    return known


def source_numbers(text: str) -> set[float]:
    """Numbers written in a paper's own text (abstract, evidence snippet)."""
    return set(_numbers_in(text or ""))


def is_grounded(value: float, source: set[float]) -> bool:
    """True when *value* appears in the source numbers (sign ignored)."""
    return _matches(value, source) or _matches(-value, source)


NOT_REPORTED = "n.r."
_TEXT_NUM_RE = re.compile(
    r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\.?\d)(?![A-Za-z_])"
)


def ground_text(text: str, source: set[float]) -> tuple[str, list[str]]:
    """Replace numbers in LLM-written *text* that the source does not contain.

    Small integers (0-10) are kept: they are usually wording ("two cohorts")
    rather than extracted data. Returns the cleaned text and dropped tokens.
    """
    dropped: list[str] = []

    def _sub(m: re.Match[str]) -> str:
        token = m.group(0)
        value = float(token.replace(",", ""))
        if value.is_integer() and abs(value) in _STRUCTURAL:
            return token
        if is_grounded(value, source):
            return token
        dropped.append(token)
        return NOT_REPORTED

    return _TEXT_NUM_RE.sub(_sub, text), dropped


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


# --- Whole-paper check (tables + prose) -------------------------------------

_PAPER_NUM_RE = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\.?\d)(?![A-Za-z_])(\s?%)?"
)
_METRIC_WORDS = re.compile(
    r"sensitiv|specific|\bauc|auroc|\broc\b|area under|accura|precision|recall"
    r"|\bf1\b|false (?:prediction|positive|alarm)|\bfpr\b|fp/h|time in warning"
    r"|\btiw\b|warning time|improvement over chance|\bioc\b|brier|kappa"
    r"|prediction horizon|occurrence period|\bsop\b|\bsph\b",
    re.IGNORECASE,
)
_COUNT_WORDS = re.compile(
    r"\s*(?:[-\w]+\s+){0,2}?(?:patients?|subjects?|participants?|studies|study"
    r"|papers?|articles?|records?|reports?|seizures?|hours?|days?|recordings?"
    r"|datasets?|channels?|electrodes?|cohorts?|trials?|children|adults"
    r"|individuals|people|dogs)\b",
    re.IGNORECASE,
)
_REF_PREFIX = re.compile(
    r"(?:fig(?:ure)?s?|tables?|sections?|sec|eqs?|equations?|stages?|appendix"
    r"|chapters?|refs?|steps?|phases?|versions?|v|python|level|grade|class)\.?\s*$",
    re.IGNORECASE,
)
_UNIT_AFTER = re.compile(
    r"(?:\s?[-–]\s?\d+(?:\.\d+)?)?\s?(?:k?hz|mv|µv|uv|ms)\b"  # incl. ranges: 0.5-4 Hz
    r"|\s?(?:ci|confidence)\b",  # "95% CI": a confidence level, not a result
    re.IGNORECASE,
)
_MASK_RE = re.compile(
    r"\\cite\w*\{[^}]*\}|\[[^\]]*\]\([^)]*\)|\]\([^)]*\)|\[(?=[^\]]*[A-Za-z])[^\]]*\]"
    r"|`[^`]*`|https?://\S+|doi:\S+"
)
_REFERENCES_HEADING = re.compile(r"^#{1,6}\s*(references|bibliography)\b", re.IGNORECASE)


def _masked(line: str) -> str:
    """Blank out citations, links, code and URLs, keeping offsets stable."""
    def _blank(m: re.Match[str]) -> str:
        text = m.group(0)
        if text.startswith("[") and "](" in text:  # markdown link: keep its text
            close = text.index("](")
            return " " + text[1:close] + " " * (len(text) - close - 1)
        return " " * len(text)
    return _MASK_RE.sub(_blank, line)


def _paper_numbers(paper_md: str) -> Iterable[tuple[int, int, int, str, float, str]]:
    """Yield (line_index, start, end, token, value, where) for checkable numbers.

    Tables: every number except small structural integers (0-10).
    Prose: percentages and decimals, numbers next to performance-metric
    words, and counts of patients/studies/seizures/hours (> 10). Years,
    figure/table/section numbers, citations and signal units are skipped.
    The References section is not checked.
    """
    in_code = False
    for idx, line in enumerate(paper_md.splitlines()):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if _REFERENCES_HEADING.match(stripped):
            return
        if stripped.startswith("#"):
            continue
        is_table = stripped.startswith("|") and stripped.count("|") >= 2
        if is_table and re.fullmatch(r"\|?[\s:|-]+\|?", stripped):
            continue
        masked = _masked(line)
        for m in _PAPER_NUM_RE.finditer(masked):
            token = m.group(1)
            try:
                value = float(token.replace(",", ""))
            except ValueError:
                continue
            has_pct = bool(m.group(2))
            is_int = value.is_integer() and "." not in token
            if is_table:
                if is_int and value in _STRUCTURAL and not has_pct:
                    continue
            else:
                before = masked[max(0, m.start() - 60):m.start()]
                after = masked[m.end():m.end() + 40]
                if _REF_PREFIX.search(before):
                    continue
                if is_int and 1900 <= value <= 2100 and not has_pct:
                    continue
                if _UNIT_AFTER.match(after):
                    continue
                if not has_pct and is_int:
                    if value <= 10:
                        continue
                    if not (_COUNT_WORDS.match(after) or _METRIC_WORDS.search(before)):
                        continue
            end = m.end() if has_pct else m.end(1)
            yield idx, m.start(1), end, masked[m.start(1):end], value, (
                "table" if is_table else "prose")


def check_paper_numbers(paper_md: str, known: set[float]) -> NumberCheck:
    """Check numbers in the paper's tables and prose against *known* values."""
    result = NumberCheck()
    lines = paper_md.splitlines()
    for idx, start, end, token, value, where in _paper_numbers(paper_md):
        result.checked += 1
        if _matches(value, known):
            result.matched += 1
        else:
            line = lines[idx]
            result.unmatched.append({
                "value": token, "line": idx + 1, "where": where,
                "context": line[max(0, start - 60):end + 40].strip(),
            })
    return result


UNVERIFIED_PROSE = "[value not verified]"
UNVERIFIED_CELL = "---"


def sanitize_paper_numbers(paper_md: str, known: set[float]) -> tuple[str, dict[str, Any]]:
    """Replace numbers that are not in *known* and report each replacement.

    Table cells get ``---``; prose numbers get ``[value not verified]``.
    """
    lines = paper_md.splitlines(keepends=True)
    hits: dict[int, list[tuple[int, int, str, str]]] = {}
    checked = 0
    for idx, start, end, token, value, where in _paper_numbers(paper_md):
        checked += 1
        if not _matches(value, known):
            hits.setdefault(idx, []).append((start, end, token, where))
    replacements: list[dict[str, Any]] = []
    for idx, spans in hits.items():
        line = lines[idx]
        for start, end, token, where in sorted(spans, reverse=True):
            new = UNVERIFIED_CELL if where == "table" else UNVERIFIED_PROSE
            replacements.append({
                "line": idx + 1, "where": where, "value": token,
                "context": line[max(0, start - 60):end + 40].strip(),
            })
            line = line[:start] + new + line[end:]
        lines[idx] = line
    replacements.sort(key=lambda r: r["line"])
    report = {
        "sanitized": bool(replacements),
        "mode": "review",
        "numbers_checked": checked,
        "numbers_replaced": len(replacements),
        "numbers_kept": checked - len(replacements),
        "replacements": replacements,
    }
    return "".join(lines), report
