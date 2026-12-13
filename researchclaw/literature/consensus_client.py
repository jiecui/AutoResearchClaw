"""Consensus (consensus.app) search API client.

Uses stdlib ``urllib`` + ``json`` — zero extra dependencies.

Public API
----------
- ``search_consensus(query, *, api_key, limit, year_min, filters)`` → ``list[Paper]``
- ``consensus_available(api_key)`` → whether a request would be attempted

Consensus counts every request (up to 100 papers) against a monthly plan
quota (Free: 30 calls/month, 20 papers per request) and allows 1 request
per second. Authentication, quota exhaustion and persistent rate limiting
open a circuit breaker so the rest of the run skips Consensus instead of
burning quota or time. The function never raises; failures return ``[]``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

from researchclaw.literature.models import Author, Paper

logger = logging.getLogger(__name__)

_BASE_URL = "https://api.consensus.app/v1/search"
_TIMEOUT_SEC = 60
_MAX_RETRIES = 3
_MAX_WAIT_SEC = 30
_RATE_LIMIT_SEC = 1.1  # API allows 1 request/second on self-serve plans
_MAX_TAKEAWAY_CHARS = 300

# Filters forwarded to the API. Lists are sent as repeated parameters.
SUPPORTED_FILTERS = frozenset({
    "year_max",
    "study_types",
    "human",
    "controlled",
    "exclude_preprints",
    "sample_size_min",
    "sjr_max",
    "citation_min",
    "domain",
    "medical_mode",
    "open_access",
})

_last_request_time: float = 0.0
_rate_lock = threading.Lock()

_disabled_reason: str = ""
_missing_key_warned = False


def _reset_circuit_breaker() -> None:
    """Re-enable Consensus (used by tests and long-lived processes)."""
    global _disabled_reason, _missing_key_warned  # noqa: PLW0603
    _disabled_reason = ""
    _missing_key_warned = False


def _disable(reason: str) -> None:
    global _disabled_reason  # noqa: PLW0603
    if not _disabled_reason:
        logger.warning(
            "[consensus] Disabled for the rest of this run: %s", reason
        )
    _disabled_reason = reason


def consensus_available(api_key: str) -> bool:
    """Return True if a Consensus request would actually be sent."""
    global _missing_key_warned  # noqa: PLW0603
    if _disabled_reason:
        return False
    if not api_key:
        if not _missing_key_warned:
            logger.warning(
                "[consensus] 'consensus' is listed in literature_search.sources "
                "but no API key is set (CONSENSUS_API_KEY). Skipping Consensus."
            )
            _missing_key_warned = True
        return False
    return True


def search_consensus(
    query: str,
    *,
    api_key: str,
    limit: int = 20,
    year_min: int = 0,
    filters: Mapping[str, Any] | None = None,
) -> list[Paper]:
    """Search Consensus for papers matching *query*.

    Parameters
    ----------
    query:
        Free-text query; Consensus ranks semantically, so research
        questions work as well as keywords.
    api_key:
        Consensus API key (sent in the ``x-api-key`` header).
    limit:
        Maximum number of papers kept from the response. One request
        returns the plan's default page (20 papers on Free).
    year_min:
        If >0, restrict to papers published in this year or later.
    filters:
        Extra API filters; keys outside ``SUPPORTED_FILTERS`` and empty
        values are ignored.

    Returns
    -------
    list[Paper]
        Parsed papers. Empty list on any failure or when disabled.
    """
    if not consensus_available(api_key):
        return []

    params: list[tuple[str, str]] = [("query", query)]
    if year_min > 0:
        params.append(("year_min", str(year_min)))
    for key, value in sorted((filters or {}).items()):
        if key not in SUPPORTED_FILTERS:
            logger.debug("[consensus] Ignoring unsupported filter %r", key)
            continue
        params.extend((key, v) for v in _encode_filter(value))

    url = f"{_BASE_URL}?{urllib.parse.urlencode(params)}"
    data = _request_with_retry(url, api_key)
    if data is None:
        return []

    results = data.get("results", [])
    if not isinstance(results, list):
        return []

    papers: list[Paper] = []
    for item in results[: max(0, limit)]:
        if not isinstance(item, dict):
            continue
        try:
            paper = _parse_consensus_result(item)
        except Exception:  # noqa: BLE001
            logger.debug("Failed to parse Consensus result: %r", item.get("title"))
            continue
        if paper.title:
            papers.append(paper)
    return papers


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _encode_filter(value: Any) -> list[str]:
    """Encode a filter value as zero or more query-string values."""
    if value is None or value == "" or value is False:
        return []
    if value is True:
        return ["true"]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [str(v) for v in value if str(v).strip()]
    if isinstance(value, (int, float)) and value <= 0:
        return []
    return [str(value)]


def _request_with_retry(url: str, api_key: str) -> dict[str, Any] | None:
    """GET *url*, pacing requests and retrying transient failures."""
    global _last_request_time  # noqa: PLW0603

    for attempt in range(_MAX_RETRIES):
        with _rate_lock:
            elapsed = time.monotonic() - _last_request_time
            if elapsed < _RATE_LIMIT_SEC:
                time.sleep(_RATE_LIMIT_SEC - elapsed)
            _last_request_time = time.monotonic()
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "ResearchClaw/1.0",
                    "x-api-key": api_key,
                },
            )
            with urllib.request.urlopen(req, timeout=_TIMEOUT_SEC) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                _disable(f"HTTP {exc.code} (invalid API key or no access)")
                return None
            if exc.code == 402:
                _disable("HTTP 402 (monthly quota exhausted)")
                return None
            if exc.code == 429 or exc.code >= 500:
                if attempt == _MAX_RETRIES - 1:
                    if exc.code == 429:
                        _disable("HTTP 429 persisted (rate or quota limit)")
                    else:
                        logger.warning("[consensus] HTTP %d — giving up on query", exc.code)
                    return None
                wait = min(2 ** (attempt + 1), _MAX_WAIT_SEC)
                logger.warning(
                    "[consensus] HTTP %d. Retry %d/%d in %.0fs...",
                    exc.code, attempt + 1, _MAX_RETRIES, wait,
                )
                time.sleep(wait + random.uniform(0, wait * 0.2))
                continue
            logger.warning("[consensus] HTTP %d for query — skipping", exc.code)
            return None
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            if attempt == _MAX_RETRIES - 1:
                logger.warning("[consensus] Request failed (%s) — skipping query", exc)
                return None
            wait = min(2 ** attempt, _MAX_WAIT_SEC)
            logger.warning(
                "[consensus] Request failed (%s). Retry %d/%d in %ds...",
                exc, attempt + 1, _MAX_RETRIES, wait,
            )
            time.sleep(wait + random.uniform(0, wait * 0.2))
    return None


def _author_from_string(raw: str) -> Author:
    """Consensus gives "Last, F.M." — reorder to "F.M. Last" for cite keys."""
    name = raw.strip()
    if "," in name:
        last, _, first = name.partition(",")
        if last.strip() and first.strip():
            name = f"{first.strip()} {last.strip()}"
        else:
            name = last.strip() or first.strip()
    return Author(name=name)


def _parse_authors(raw: Any) -> tuple[Author, ...]:
    if not isinstance(raw, list):
        return ()
    authors: list[Author] = []
    for a in raw:
        if isinstance(a, str) and a.strip():
            authors.append(_author_from_string(a))
        elif isinstance(a, dict) and a.get("name"):
            authors.append(_author_from_string(str(a["name"])))
    return tuple(authors)


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _build_evidence(item: dict[str, Any]) -> str:
    """Summarise the study-design fields that are present."""
    parts: list[str] = []
    study_type = str(item.get("study_type") or "").strip()
    if study_type:
        parts.append(f"study type: {study_type}")
    if _as_int(item.get("sample_size")) > 0:
        parts.append(f"N={_as_int(item.get('sample_size'))}")
    if _as_int(item.get("study_count")) > 0:
        parts.append(f"studies pooled: {_as_int(item.get('study_count'))}")
    quartile = _as_int(item.get("sjr_best_quartile"))
    if 1 <= quartile <= 4:
        parts.append(f"journal SJR Q{quartile}")
    if item.get("preprint") is True:
        parts.append("preprint")
    takeaway = re.sub(r"\s+", " ", str(item.get("takeaway") or "")).strip()
    if takeaway:
        if len(takeaway) > _MAX_TAKEAWAY_CHARS:
            takeaway = takeaway[:_MAX_TAKEAWAY_CHARS].rstrip() + "..."
        parts.append(f"takeaway: {takeaway}")
    return "; ".join(parts)


def _parse_consensus_result(item: dict[str, Any]) -> Paper:
    """Convert a single Consensus search result to a ``Paper``."""
    title = re.sub(r"\s+", " ", str(item.get("title") or "")).strip()

    raw_doi = str(item.get("doi") or "").strip()
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", raw_doi, flags=re.IGNORECASE)

    url = str(item.get("url") or "").strip()
    if not url and doi:
        url = f"https://doi.org/{doi}"

    raw_id = str(item.get("id") or item.get("paper_id") or "").strip()
    if not raw_id:
        raw_id = doi or url or title
    paper_id = "consensus-" + hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:12]

    return Paper(
        paper_id=paper_id,
        title=title,
        authors=_parse_authors(item.get("authors")),
        year=_as_int(item.get("publish_year") or item.get("year")),
        abstract=str(item.get("abstract") or "").strip(),
        venue=str(item.get("journal_name") or "").strip(),
        citation_count=_as_int(item.get("citation_count")),
        doi=doi,
        url=url,
        source="consensus",
        evidence=_build_evidence(item),
    )
