"""Unified literature search with deduplication.

Combines results from OpenAlex, Semantic Scholar, arXiv and (opt-in)
Consensus, deduplicates by DOI → arXiv ID → fuzzy title match, and returns
a merged list sorted by citation count (descending).

Source priority: OpenAlex (most generous limits) → Semantic Scholar → arXiv.
If any source hits rate limits, remaining sources compensate automatically.

Public API
----------
- ``search_papers(query, limit, sources, year_min, deduplicate)``
  → ``list[Paper]``
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import importlib
import json
import logging
import re
import time
import urllib.error
from typing import Any, cast

from researchclaw.literature.arxiv_client import search_arxiv
from researchclaw.literature.consensus_client import (
    consensus_available,
    search_consensus,
)
from researchclaw.literature.models import Author, Paper
from researchclaw.literature.openalex_client import search_openalex
from researchclaw.literature.semantic_scholar import search_semantic_scholar

logger = logging.getLogger(__name__)

# OpenAlex first (10K/day), then S2 (1K/5min), then arXiv (1/3s) — least
# pressure on the most restrictive API. Consensus is opt-in (paid quota).
_DEFAULT_SOURCES = ("openalex", "semantic_scholar", "arxiv")


@dataclass
class ConsensusBudget:
    """Caps real Consensus API requests per run (cache hits are free)."""

    remaining: int
    used: int = 0
    _exhausted_logged: bool = False

    def try_consume(self) -> bool:
        if self.remaining <= 0:
            if not self._exhausted_logged:
                logger.info(
                    "[consensus] Request budget used up (%d requests) — "
                    "remaining queries use the other sources only",
                    self.used,
                )
                self._exhausted_logged = True
            return False
        self.remaining -= 1
        self.used += 1
        return True


CacheGet = Callable[[str, str, int], list[dict[str, object]] | None]
CachePut = Callable[[str, str, int, list[dict[str, object]]], None]


def _cache_api() -> tuple[CacheGet, CachePut]:
    cache_mod = importlib.import_module("researchclaw.literature.cache")
    return cast(CacheGet, cache_mod.get_cached), cast(CachePut, cache_mod.put_cache)


def _papers_to_dicts(papers: list[Paper]) -> list[dict[str, object]]:
    """Convert papers to serializable dicts for caching."""
    return [asdict(p) for p in papers]


def _as_int(value: object, default: int = 0) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _dicts_to_papers(dicts: list[dict[str, object]]) -> list[Paper]:
    """Reconstruct Paper objects from cached dicts."""
    papers: list[Paper] = []
    for d in dicts:
        try:
            authors_raw = d.get("authors", ())
            if not isinstance(authors_raw, list):
                authors_raw = []
            authors = tuple(
                Author(
                    name=str(cast(dict[str, object], a).get("name", "")),
                    affiliation=str(cast(dict[str, object], a).get("affiliation", "")),
                )
                for a in authors_raw
                if isinstance(a, dict)
            )
            paper_id = cast(str, d["paper_id"])
            title = cast(str, d["title"])
            papers.append(
                Paper(
                    paper_id=paper_id,
                    title=title,
                    authors=authors,
                    year=_as_int(d.get("year", 0), 0),
                    abstract=str(d.get("abstract", "")),
                    venue=str(d.get("venue", "")),
                    citation_count=_as_int(d.get("citation_count", 0), 0),
                    doi=str(d.get("doi", "")),
                    arxiv_id=str(d.get("arxiv_id", "")),
                    url=str(d.get("url", "")),
                    source=str(d.get("source", "")),
                    evidence=str(d.get("evidence", "") or ""),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return papers


def search_papers(
    query: str,
    *,
    limit: int = 20,
    sources: Sequence[str] = _DEFAULT_SOURCES,
    year_min: int = 0,
    deduplicate: bool = True,
    s2_api_key: str = "",
    openalex_email: str = "",
    openalex_api_key: str = "",
    consensus_api_key: str = "",
    consensus_limit: int = 20,
    consensus_year_min: int = 0,
    consensus_filters: Mapping[str, Any] | None = None,
    consensus_budget: ConsensusBudget | None = None,
) -> list[Paper]:
    """Search multiple academic sources and return deduplicated results.

    Parameters
    ----------
    query:
        Free-text search query.
    limit:
        Maximum results *per source*.
    sources:
        Which backends to query.  Default: OpenAlex, S2 and arXiv.
    year_min:
        If >0, pass to backends that support year filtering.
    deduplicate:
        Whether to remove duplicates across sources.
    s2_api_key:
        Optional Semantic Scholar API key.
    openalex_email:
        Optional OpenAlex mailto value.
    openalex_api_key:
        Optional OpenAlex API key.
    consensus_api_key:
        Consensus API key; the ``consensus`` source is skipped without it.
    consensus_limit:
        Maximum Consensus results kept per query.
    consensus_year_min:
        If >0, overrides *year_min* for Consensus only.
    consensus_filters:
        Extra Consensus API filters (see ``consensus_client.SUPPORTED_FILTERS``).
    consensus_budget:
        Shared per-run cap on real Consensus requests (None = unlimited).

    Returns
    -------
    list[Paper]
        Merged results, sorted by citation_count descending.
    """
    all_papers: list[Paper] = []
    cache_get: CacheGet
    cache_put: CachePut
    cache_get, cache_put = _cache_api()

    source_stats: dict[str, int] = {}  # track per-source counts
    cache_hits = 0

    for src in sources:
        src_lower = src.lower().replace("-", "_").replace(" ", "_")
        cache_source = (
            "semantic_scholar" if src_lower in ("semantic_scholar", "s2") else src_lower
        )
        try:
            if src_lower == "consensus":
                c_year = consensus_year_min if consensus_year_min > 0 else year_min
                # Filters and year are part of the cache key so changing them
                # in the config never returns stale results.
                c_key = _consensus_cache_query(query, c_year, consensus_filters)
                cached = cache_get(c_key, "consensus", consensus_limit)
                if cached is not None:
                    papers = _dicts_to_papers(cached)
                    cache_hits += len(papers)
                elif not consensus_available(consensus_api_key) or (
                    consensus_budget is not None
                    and not consensus_budget.try_consume()
                ):
                    papers = []
                else:
                    papers = search_consensus(
                        query,
                        api_key=consensus_api_key,
                        limit=consensus_limit,
                        year_min=c_year,
                        filters=consensus_filters,
                    )
                    # Empty results are not cached: they usually mean a failed
                    # request, and retrying later should cost a fresh call.
                    if papers:
                        cache_put(
                            c_key, "consensus", consensus_limit,
                            _papers_to_dicts(papers),
                        )
                    logger.info(
                        "Consensus returned %d papers for %r", len(papers), query
                    )
                all_papers.extend(papers)
                source_stats["consensus"] = len(papers)

            elif src_lower == "openalex":
                openalex_kwargs: dict[str, object] = {
                    "limit": limit,
                    "year_min": year_min,
                }
                if openalex_email:
                    openalex_kwargs["email"] = openalex_email
                if openalex_api_key:
                    openalex_kwargs["api_key"] = openalex_api_key
                papers = search_openalex(
                    query,
                    **openalex_kwargs,
                )
                all_papers.extend(papers)
                cache_put(query, "openalex", limit, _papers_to_dicts(papers))
                source_stats["openalex"] = len(papers)
                logger.info(
                    "OpenAlex returned %d papers for %r", len(papers), query
                )
                time.sleep(0.5)

            elif src_lower in ("semantic_scholar", "s2"):
                papers = search_semantic_scholar(
                    query,
                    limit=limit,
                    year_min=year_min,
                    api_key=s2_api_key,
                )
                all_papers.extend(papers)
                cache_put(query, "semantic_scholar", limit, _papers_to_dicts(papers))
                source_stats["semantic_scholar"] = len(papers)
                logger.info(
                    "Semantic Scholar returned %d papers for %r", len(papers), query
                )
                # Rate-limit gap before next source
                time.sleep(1.0)

            elif src_lower == "arxiv":
                papers = search_arxiv(query, limit=limit, year_min=year_min)
                all_papers.extend(papers)
                cache_put(query, "arxiv", limit, _papers_to_dicts(papers))
                source_stats["arxiv"] = len(papers)
                logger.info("arXiv returned %d papers for %r", len(papers), query)

            else:
                logger.warning("Unknown literature source: %s (skipped)", src)
        except (
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            urllib.error.HTTPError,
            urllib.error.URLError,
        ):
            logger.warning(
                "[rate-limit] Source %s failed for %r — trying cache", src, query
            )
            cached = cache_get(query, cache_source, limit)
            if cached:
                papers = _dicts_to_papers(cached)
                all_papers.extend(papers)
                cache_hits += len(papers)
                logger.info(
                    "[cache] HIT: %d papers for %s/%r", len(papers), src, query
                )
            else:
                logger.warning(
                    "No cache available for %s/%r — skipping", src, query
                )

    # Summary log
    total = len(all_papers)
    parts = [f"{src}: {n}" for src, n in source_stats.items()]
    if cache_hits:
        parts.append(f"cache: {cache_hits}")
    logger.info(
        "[literature] Found %d papers (%s) for %r",
        total,
        ", ".join(parts) if parts else "none",
        query,
    )

    if deduplicate:
        all_papers = _deduplicate(all_papers)

    # Sort by citation count descending, then year descending
    all_papers.sort(key=lambda p: (p.citation_count, p.year), reverse=True)

    return all_papers


def _consensus_cache_query(
    query: str, year_min: int, filters: Mapping[str, Any] | None
) -> str:
    """Cache key text for a Consensus query, including year and filters."""
    norm_filters = {
        k: sorted(str(x) for x in v) if isinstance(v, (list, tuple, set, frozenset)) else v
        for k, v in (filters or {}).items()
    }
    return f"{query}||year_min={year_min}||" + json.dumps(
        norm_filters, sort_keys=True, default=str
    )


def search_papers_multi_query(
    queries: list[str],
    *,
    limit_per_query: int = 20,
    sources: Sequence[str] = _DEFAULT_SOURCES,
    year_min: int = 0,
    s2_api_key: str = "",
    openalex_email: str = "",
    openalex_api_key: str = "",
    inter_query_delay: float = 1.5,
    consensus_api_key: str = "",
    consensus_max_queries: int = 10,
    consensus_limit: int = 20,
    consensus_year_min: int = 0,
    consensus_filters: Mapping[str, Any] | None = None,
    stats: dict[str, Any] | None = None,
) -> list[Paper]:
    """Run multiple queries and return deduplicated union.

    Adds a delay between queries to respect rate limits. Consensus gets at
    most *consensus_max_queries* real API requests across all queries
    (earliest queries first); cached Consensus results do not count.

    If *stats* is given it is filled with record counts per source before
    and after deduplication (used for PRISMA reporting in review mode).
    """
    all_papers: list[Paper] = []
    consensus_budget = ConsensusBudget(remaining=max(0, consensus_max_queries))

    for i, q in enumerate(queries):
        if i > 0:
            time.sleep(inter_query_delay)
        results = search_papers(
            q,
            limit=limit_per_query,
            sources=sources,
            year_min=year_min,
            s2_api_key=s2_api_key,
            openalex_email=openalex_email,
            openalex_api_key=openalex_api_key,
            deduplicate=False,  # we dedup globally below
            consensus_api_key=consensus_api_key,
            consensus_limit=consensus_limit,
            consensus_year_min=consensus_year_min,
            consensus_filters=consensus_filters,
            consensus_budget=consensus_budget,
        )
        all_papers.extend(results)
        logger.info("Query %d/%d %r → %d papers", i + 1, len(queries), q, len(results))

    if consensus_budget.used:
        logger.info(
            "[consensus] %d API request(s) used this run", consensus_budget.used
        )

    deduped = _deduplicate(all_papers)
    deduped.sort(key=lambda p: (p.citation_count, p.year), reverse=True)
    if stats is not None:
        raw: dict[str, int] = {}
        for p in all_papers:
            raw[p.source] = raw.get(p.source, 0) + 1
        kept: dict[str, int] = {}
        for p in deduped:
            kept[p.source] = kept.get(p.source, 0) + 1
        stats.update({
            "records_identified": len(all_papers),
            "identified_by_source": raw,
            "records_after_dedup": len(deduped),
            "after_dedup_by_source": kept,
        })
    return deduped


# ------------------------------------------------------------------
# Deduplication
# ------------------------------------------------------------------


def _normalise_title(title: str) -> str:
    """Lower-case, strip punctuation, collapse whitespace."""
    t = title.lower()
    t = re.sub(r"[^a-z0-9\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def _deduplicate(papers: list[Paper]) -> list[Paper]:
    """Remove duplicates.  Priority: DOI > arXiv ID > fuzzy title.

    When a duplicate is found, the entry with higher citation_count wins
    (i.e. Semantic Scholar data is preferred over arXiv-only data).
    """
    seen_doi: dict[str, int] = {}
    seen_arxiv: dict[str, int] = {}
    seen_title: dict[str, int] = {}
    result: list[Paper] = []

    def _update_indices(p: Paper, idx: int) -> None:
        """Register all identifiers of *p* in the lookup dicts at *idx*."""
        if p.doi:
            seen_doi[p.doi.lower().strip()] = idx
        if p.arxiv_id:
            seen_arxiv[p.arxiv_id.strip()] = idx
        norm = _normalise_title(p.title)
        if norm:
            seen_title[norm] = idx

    def _replace_at(old: Paper, new: Paper, idx: int) -> None:
        """Replace paper at *idx* and clean up stale index entries."""
        if old.evidence and not new.evidence:
            new = replace(new, evidence=old.evidence)
        # Remove old identifiers that the new paper does NOT share
        if old.doi:
            old_doi = old.doi.lower().strip()
            new_doi = new.doi.lower().strip() if new.doi else ""
            if old_doi != new_doi and seen_doi.get(old_doi) == idx:
                del seen_doi[old_doi]
        if old.arxiv_id:
            old_ax = old.arxiv_id.strip()
            new_ax = new.arxiv_id.strip() if new.arxiv_id else ""
            if old_ax != new_ax and seen_arxiv.get(old_ax) == idx:
                del seen_arxiv[old_ax]
        old_norm = _normalise_title(old.title)
        new_norm = _normalise_title(new.title)
        if old_norm and old_norm != new_norm and seen_title.get(old_norm) == idx:
            del seen_title[old_norm]
        result[idx] = new
        _update_indices(new, idx)

    def _merge_duplicate(paper: Paper, idx: int) -> None:
        """Keep the higher-cited entry, without losing evidence metadata."""
        kept = result[idx]
        if paper.citation_count > kept.citation_count:
            _replace_at(kept, paper, idx)
        elif paper.evidence and not kept.evidence:
            result[idx] = replace(kept, evidence=paper.evidence)

    for paper in papers:
        is_dup = False

        # Check DOI
        if paper.doi:
            doi_key = paper.doi.lower().strip()
            if doi_key in seen_doi:
                _merge_duplicate(paper, seen_doi[doi_key])
                is_dup = True

        # Check arXiv ID
        if not is_dup and paper.arxiv_id:
            ax_key = paper.arxiv_id.strip()
            if ax_key in seen_arxiv:
                _merge_duplicate(paper, seen_arxiv[ax_key])
                is_dup = True

        # Check fuzzy title
        if not is_dup:
            norm = _normalise_title(paper.title)
            if norm and norm in seen_title:
                _merge_duplicate(paper, seen_title[norm])
                is_dup = True

        if is_dup:
            continue

        # Not a duplicate — store indices and append
        new_idx = len(result)
        _update_indices(paper, new_idx)
        result.append(paper)

    return result


def papers_to_bibtex(papers: Sequence[Paper]) -> str:
    """Generate a combined BibTeX file from a list of papers."""
    entries = [p.to_bibtex() for p in papers]
    return "\n\n".join(entries) + "\n"
