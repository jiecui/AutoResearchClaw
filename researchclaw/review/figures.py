"""Deterministic review figures (matplotlib, no LLM-written code).

All figures are drawn directly from the PRISMA counts and the evidence
table, so every plotted value is traceable. Missing matplotlib or too
little data skips a figure instead of failing the stage.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_VALIDATION_ORDER = (
    "in-sample",
    "cross-validation",
    "held-out",
    "pseudo-prospective",
    "prospective",
)


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _short_reason(reason: str, limit: int = 42) -> str:
    """First clause of a long exclusion reason, cut to fit a flow-diagram box."""
    if len(str(reason).strip()) <= limit:
        return str(reason).strip()
    text = re.split(r"[;.:,(]", str(reason).strip(), maxsplit=1)[0].strip() or str(reason).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _reason_lines(reasons: dict[str, Any], top: int = 4) -> str:
    """Top exclusion reasons (shortened, merged) plus an 'other' bucket."""
    merged: Counter[str] = Counter()
    for reason, n in reasons.items():
        merged[_short_reason(reason)] += int(n or 0)
    items = merged.most_common()
    lines = [f"\n{k}: {v}" for k, v in items[:top]]
    rest = sum(v for _, v in items[top:])
    if rest:
        lines.append(f"\nother reasons: {rest}")
    return "".join(lines)


def prisma_flow(counts: dict[str, Any], path: Path) -> Path:
    """PRISMA 2020-style flow diagram."""
    plt = _plt()
    ident, scr, elig = counts["identification"], counts["screening"], counts["eligibility"]
    by_src = "\n".join(f"{k}: {v}" for k, v in ident.get("by_source", {}).items())
    main = [
        f"Records identified\nn = {ident['records_identified']}"
        + (f"\n{by_src}" if by_src else ""),
        f"Records screened\nn = {scr['records_screened']}",
        f"Reports assessed for eligibility\nn = {elig['reports_assessed']}",
        f"Studies included in review\nn = {counts['included']['studies']}",
    ]
    side = [
        f"Duplicates removed: n = {ident['duplicates_removed']}\n"
        f"Other sources added: n = {ident['other_sources']}",
        f"Records excluded\nn = {scr['records_excluded']}"
        + _reason_lines(scr.get("exclusion_reasons", {}), top=5),
        f"Reports excluded\nn = {elig['reports_excluded']}"
        + _reason_lines(elig.get("exclusion_reasons", {})),
        "",
    ]
    fig, ax = plt.subplots(figsize=(10, 8.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ys = [8.6, 6.2, 3.8, 1.4]
    box = {"boxstyle": "round,pad=0.5", "facecolor": "white", "edgecolor": "black"}
    for i, (y, text) in enumerate(zip(ys, main)):
        ax.text(2.5, y, text, ha="center", va="center", fontsize=10, bbox=box)
        if i < len(ys) - 1:
            ax.annotate("", xy=(2.5, ys[i + 1] + 0.75), xytext=(2.5, y - 0.95),
                        arrowprops={"arrowstyle": "->"})
        if side[i]:
            ax.text(7.6, y, side[i], ha="center", va="center", fontsize=8.5, bbox=box)
            ax.annotate("", xy=(5.4, y), xytext=(4.5, y), arrowprops={"arrowstyle": "->"})
    ax.set_title("PRISMA 2020 flow diagram", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _bar(counts: Counter[str], path: Path, title: str, xlabel: str,
         horizontal: bool = False, top: int = 12) -> Path:
    plt = _plt()
    items = counts.most_common(top) if horizontal else sorted(counts.items())
    labels = [str(k) for k, _ in items]
    values = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.45 * len(items)) if horizontal else 4.5))
    if horizontal:
        ax.barh(labels[::-1], values[::-1], color="#4C72B0")
        ax.set_xlabel("Number of studies")
    else:
        ax.bar(labels, values, color="#4C72B0")
        ax.set_ylabel("Number of studies")
        ax.set_xlabel(xlabel)
        if len(labels) > 12:
            ax.tick_params(axis="x", labelrotation=60)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def performance_by_validation(rows: list[dict[str, Any]], path: Path) -> Path | None:
    """Most widely reported metric, grouped by validation level."""
    metric_counts: Counter[str] = Counter()
    for r in rows:
        for o in r.get("outcomes") or []:
            if isinstance(o, dict) and isinstance(o.get("value"), (int, float)):
                metric_counts[_norm(o.get("metric")).lower()] += 1
    if not metric_counts:
        return None
    metric, n = metric_counts.most_common(1)[0]
    if n < 3:
        return None
    points: list[tuple[str, float]] = []
    for r in rows:
        level = _norm(r.get("validation_level")).lower() or "not reported"
        for o in r.get("outcomes") or []:
            if (isinstance(o, dict) and _norm(o.get("metric")).lower() == metric
                    and isinstance(o.get("value"), (int, float))
                    and not isinstance(o.get("value"), bool)):
                points.append((level, float(o["value"])))
    levels = [lv for lv in _VALIDATION_ORDER if any(p[0] == lv for p in points)]
    levels += sorted({p[0] for p in points} - set(levels))
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, level in enumerate(levels):
        ys = [v for lv, v in points if lv == level]
        xs = [i + (j - (len(ys) - 1) / 2) * 0.04 for j in range(len(ys))]
        ax.scatter(xs, ys, alpha=0.75, color="#DD8452")
    ax.set_xticks(range(len(levels)), levels, rotation=20)
    ax.set_ylabel(metric)
    ax.set_title(f"Reported {metric} by validation level ({len(points)} values)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def make_review_figures(
    counts: dict[str, Any], rows: list[dict[str, Any]], out_dir: Path
) -> list[Path]:
    """Write all review figures to *out_dir*; returns the files written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    jobs: list[tuple[str, Any]] = [
        ("prisma_flow", lambda: prisma_flow(counts, out_dir / "fig_prisma_flow.png")),
    ]
    years = Counter(str(r["year"]) for r in rows if str(r.get("year", "")).isdigit() and int(r["year"]) > 0)
    if years:
        jobs.append(("years", lambda: _bar(
            years, out_dir / "fig_studies_per_year.png",
            "Included studies by publication year", "Year")))
    cats = Counter(_norm(r.get("approach_category")) or "not reported" for r in rows)
    if rows:
        jobs.append(("categories", lambda: _bar(
            cats, out_dir / "fig_studies_by_approach.png",
            "Included studies by approach category", "", horizontal=True)))
    jobs.append(("validation", lambda: performance_by_validation(
        rows, out_dir / "fig_performance_by_validation.png")))
    for name, job in jobs:
        try:
            path = job()
        except ImportError:
            logger.warning("Review figures skipped: matplotlib is not installed")
            return written
        except Exception:  # noqa: BLE001 - a figure must never fail the stage
            logger.warning("Review figure '%s' failed", name, exc_info=True)
            continue
        if path is not None:
            written.append(path)
    return written
