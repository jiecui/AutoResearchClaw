"""PRISMA 2020 flow counts for review mode.

Built from artifacts the pipeline already writes:

- ``stage-04/search_meta.json`` — records identified per source, before and
  after duplicate removal (plus records from other sources such as web
  search or the seminal library).
- ``stage-05/screen_meta.json`` — title/abstract screening outcome.
- ``stage-14`` eligibility decisions — full assessment against the protocol.
"""

from __future__ import annotations

from collections import Counter
from typing import Any


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def build_prisma_counts(
    search_meta: dict[str, Any],
    screen_meta: dict[str, Any],
    included: list[dict[str, Any]],
    excluded: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return PRISMA flow counts as a JSON-serialisable dict."""
    total_candidates = _int(search_meta.get("total_candidates"))
    identified = _int(search_meta.get("records_identified")) or total_candidates
    after_dedup = _int(search_meta.get("records_after_dedup")) or total_candidates
    other_sources = max(0, total_candidates - after_dedup)

    screened = _int(screen_meta.get("candidates")) or total_candidates
    shortlisted = _int(screen_meta.get("shortlisted"))
    screening_reasons = {
        "no topic keyword in title/abstract": _int(screen_meta.get("prefilter_excluded")),
        "not eligible (title/abstract)": _int(screen_meta.get("excluded_at_screening")),
        "eligible but beyond shortlist cap": _int(screen_meta.get("beyond_cap")),
        "no screening decision (LLM error)": _int(screen_meta.get("screening_errors")),
    }

    eligibility_reasons = Counter(
        str(row.get("exclusion_reason") or "not eligible").strip() or "not eligible"
        for row in excluded
    )

    return {
        "identification": {
            "records_identified": identified,
            "by_source": dict(search_meta.get("identified_by_source") or {}),
            "other_sources": other_sources,
            "duplicates_removed": max(0, identified - after_dedup),
        },
        "screening": {
            "records_screened": screened,
            "records_excluded": max(0, screened - shortlisted),
            "exclusion_reasons": {k: v for k, v in screening_reasons.items() if v},
        },
        "eligibility": {
            "reports_assessed": len(included) + len(excluded),
            "reports_excluded": len(excluded),
            "exclusion_reasons": dict(eligibility_reasons.most_common()),
        },
        "included": {"studies": len(included)},
    }


def prisma_markdown(counts: dict[str, Any]) -> str:
    """Short markdown summary of the PRISMA counts."""
    ident = counts.get("identification", {})
    scr = counts.get("screening", {})
    elig = counts.get("eligibility", {})
    by_src = ", ".join(f"{k}: {v}" for k, v in ident.get("by_source", {}).items())
    lines = [
        f"- Records identified: {ident.get('records_identified', 0)}"
        + (f" ({by_src})" if by_src else ""),
        f"- Records from other sources (web search, seed library): {ident.get('other_sources', 0)}",
        f"- Duplicates removed: {ident.get('duplicates_removed', 0)}",
        f"- Records screened (title/abstract): {scr.get('records_screened', 0)}",
        f"- Records excluded at screening: {scr.get('records_excluded', 0)}",
    ]
    lines += [f"  - {k}: {v}" for k, v in scr.get("exclusion_reasons", {}).items()]
    lines += [
        f"- Reports assessed for eligibility: {elig.get('reports_assessed', 0)}",
        f"- Reports excluded at eligibility: {elig.get('reports_excluded', 0)}",
    ]
    lines += [f"  - {k}: {v}" for k, v in elig.get("exclusion_reasons", {}).items()]
    lines.append(f"- Studies included in the review: {counts.get('included', {}).get('studies', 0)}")
    return "\n".join(lines)
