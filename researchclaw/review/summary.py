"""Deterministic summaries of the evidence table (no LLM).

These numbers are computed from the extracted values, so the paper can
quote them without risk of the model inventing statistics.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any


def _label(value: Any, default: str = "not reported") -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if text else default


def _metric_name(name: Any) -> str:
    return re.sub(r"\s+", " ", str(name or "")).strip().lower()


def evidence_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts and value ranges across included studies."""
    years = [int(r["year"]) for r in rows if str(r.get("year", "")).isdigit() and int(r["year"]) > 0]
    by_category = Counter(_label(r.get("approach_category")) for r in rows)
    by_theme = Counter(_label(r.get("theme")) for r in rows)
    by_design = Counter(_label(r.get("study_design")) for r in rows)
    by_validation = Counter(_label(r.get("validation_level")) for r in rows)

    metric_values: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for r in rows:
        for o in r.get("outcomes") or []:
            if not isinstance(o, dict):
                continue
            value = o.get("value")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            metric_values[_metric_name(o.get("metric"))].append(
                (float(value), str(r.get("cite_key") or r.get("title") or "?"))
            )
    metrics = {
        name: {
            "n_studies": len(vals),
            "min": min(v for v, _ in vals),
            "max": max(v for v, _ in vals),
            "min_study": min(vals)[1],
            "max_study": max(vals)[1],
        }
        for name, vals in metric_values.items()
        if name and len(vals) >= 2
    }
    return {
        "n_studies": len(rows),
        "year_range": [min(years), max(years)] if years else None,
        "by_category": dict(by_category.most_common()),
        "by_theme": dict(by_theme.most_common()),
        "by_study_design": dict(by_design.most_common()),
        "by_validation_level": dict(by_validation.most_common()),
        "metrics": dict(sorted(metrics.items(), key=lambda kv: -kv[1]["n_studies"])),
    }


def summary_markdown(summary: dict[str, Any]) -> str:
    """Render :func:`evidence_summary` as markdown."""
    out = [f"- Included studies: {summary.get('n_studies', 0)}"]
    if summary.get("year_range"):
        lo, hi = summary["year_range"]
        out.append(f"- Publication years: {lo}–{hi}")
    for key, title in (
        ("by_category", "By approach category"),
        ("by_theme", "By theme"),
        ("by_study_design", "By study design"),
        ("by_validation_level", "By validation level"),
    ):
        counts = summary.get(key) or {}
        if counts:
            out.append(f"\n**{title}:** " + "; ".join(f"{k} ({v})" for k, v in counts.items()))
    metrics = summary.get("metrics") or {}
    if metrics:
        out.append("\n**Reported values (range across studies):**")
        for name, m in metrics.items():
            out.append(
                f"- {name}: {m['min']:g}–{m['max']:g} across {m['n_studies']} studies "
                f"(lowest [{m['min_study']}], highest [{m['max_study']}])"
            )
    return "\n".join(out)


def evidence_table_markdown(rows: list[dict[str, Any]], max_rows: int = 80) -> str:
    """Markdown table of the included studies."""
    header = "| Study | Year | Approach | Data | Validation | Reported outcomes |"
    lines = [header, "|---|---|---|---|---|---|"]

    def cell(value: Any, limit: int = 80) -> str:
        text = _label(value, "—").replace("|", "/")
        return text if len(text) <= limit else text[: limit - 1] + "…"

    for r in rows[:max_rows]:
        outcomes = "; ".join(
            f"{o.get('metric')}={o.get('value')}{(' ' + str(o.get('unit'))) if o.get('unit') else ''}"
            for o in r.get("outcomes") or []
            if isinstance(o, dict) and o.get("metric") is not None
        )
        study = f"[{r['cite_key']}]" if r.get("cite_key") else cell(r.get("title"), 50)
        lines.append(
            f"| {study} | {cell(r.get('year'))} | {cell(r.get('approach_category'), 40)} "
            f"| {cell(r.get('data_population'), 60)} "
            f"| {cell(r.get('validation_level') or r.get('validation'), 40)} "
            f"| {cell(outcomes, 100)} |"
        )
    if len(rows) > max_rows:
        lines.append(f"\n_({len(rows) - max_rows} more studies in evidence_table.json)_")
    return "\n".join(lines)
