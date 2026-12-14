"""Review-mode implementations of Stages 8, 9, 14 and 15.

The regular executors hand off to these when ``project.paper_type`` is
``review``. Output filenames match the research-mode contracts
(``hypotheses.md``, ``exp_plan.yaml``, ``analysis.md``, ``decision.md``);
review-specific artifacts are written next to them.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml

from researchclaw.adapters import AdapterBundle
from researchclaw.config import RCConfig
from researchclaw.llm.client import LLMClient
from researchclaw.pipeline._helpers import (
    StageResult,
    _chat_with_prompt,
    _parse_jsonl_rows,
    _read_prior_artifact,
    _safe_json_loads,
    _utcnow_iso,
)
from researchclaw.pipeline.stages import Stage, StageStatus
from researchclaw.prompts import PromptManager

logger = logging.getLogger(__name__)

_EVIDENCE_BATCH = 10


def _pm(prompts: PromptManager | None) -> PromptManager:
    return prompts if prompts is not None and prompts.review_mode else PromptManager(review_mode=True)


def _ask(llm: LLMClient, pm: PromptManager, key: str, **kwargs: Any) -> str:
    sp = pm.for_stage(key, **kwargs)
    return _chat_with_prompt(
        llm, sp.system, sp.user, json_mode=sp.json_mode, max_tokens=sp.max_tokens
    ).content


def _ask_json(llm: LLMClient, pm: PromptManager, key: str, list_key: str | None = None,
              **kwargs: Any) -> dict[str, Any]:
    """JSON prompt with one retry when the answer is unusable."""
    for _attempt in range(2):
        data = _safe_json_loads(_ask(llm, pm, key, **kwargs), {})
        if isinstance(data, dict) and data and (
            list_key is None or isinstance(data.get(list_key), list)
        ):
            return data
    return {}


def _json_artifact(run_dir: Path, name: str) -> dict[str, Any]:
    data = _safe_json_loads(_read_prior_artifact(run_dir, name) or "", {})
    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------------------
# Stage 8: review questions
# ---------------------------------------------------------------------------


def execute_review_questions(
    stage_dir: Path, run_dir: Path, config: RCConfig, adapters: AdapterBundle,
    *, llm: LLMClient | None = None, prompts: PromptManager | None = None,
) -> StageResult:
    synthesis = _read_prior_artifact(run_dir, "synthesis.md") or ""
    text = ""
    if llm is not None:
        text = _ask(llm, _pm(prompts), "review_questions",
                    topic=config.research.topic, synthesis=synthesis[:20_000]).strip()
    if not text:
        text = (
            "## Review Questions\n"
            f"1. RQ1: Which approaches have been used for {config.research.topic}?\n"
            "2. RQ2: How do these approaches compare in reported performance?\n"
            "3. RQ3: How rigorously were they validated?\n"
            "4. RQ4: What limits their real-world use?\n"
        )
    (stage_dir / "review_questions.md").write_text(text, encoding="utf-8")
    (stage_dir / "hypotheses.md").write_text(text, encoding="utf-8")
    return StageResult(
        stage=Stage.HYPOTHESIS_GEN,
        status=StageStatus.DONE,
        artifacts=("hypotheses.md", "review_questions.md"),
        evidence_refs=("stage-08/review_questions.md",),
    )


# ---------------------------------------------------------------------------
# Stage 9: review protocol
# ---------------------------------------------------------------------------

_DEFAULT_PROTOCOL: dict[str, Any] = {
    "eligibility": {
        "include": ["Studies that develop, evaluate or compare approaches within the topic"],
        "exclude": ["Off-topic studies", "Records without usable methods or results"],
    },
    "themes": [],
    "extraction_fields": [],
    "validation_levels": [
        "in-sample", "cross-validation", "held-out", "pseudo-prospective", "prospective",
    ],
    "appraisal_criteria": [],
    "outcome_metrics": [],
}


def _protocol_markdown(protocol: dict[str, Any]) -> str:
    def items(values: Any) -> str:
        out = []
        for v in values or []:
            if isinstance(v, dict):
                out.append(f"- **{v.get('name', '')}**: {v.get('description', '')}")
            else:
                out.append(f"- {v}")
        return "\n".join(out) or "- (none)"

    elig = protocol.get("eligibility") or {}
    return "\n\n".join([
        "# Review protocol",
        "## Inclusion criteria\n" + items(elig.get("include")),
        "## Exclusion criteria\n" + items(elig.get("exclude")),
        "## Themes\n" + items(protocol.get("themes")),
        "## Data extraction fields\n" + items(protocol.get("extraction_fields")),
        "## Validation levels (weakest → strongest)\n" + items(protocol.get("validation_levels")),
        "## Appraisal criteria\n" + items(protocol.get("appraisal_criteria")),
        "## Outcome metrics\n" + items(protocol.get("outcome_metrics")),
    ]) + "\n"


def execute_review_protocol(
    stage_dir: Path, run_dir: Path, config: RCConfig, adapters: AdapterBundle,
    *, llm: LLMClient | None = None, prompts: PromptManager | None = None,
) -> StageResult:
    questions = _read_prior_artifact(run_dir, "review_questions.md") or (
        _read_prior_artifact(run_dir, "hypotheses.md") or ""
    )
    screen_meta = _json_artifact(run_dir, "screen_meta.json")
    protocol: dict[str, Any] = {}
    if llm is not None:
        protocol = _ask_json(
            llm, _pm(prompts), "review_protocol",
            topic=config.research.topic,
            review_questions=questions[:10_000],
            screening_summary=json.dumps(screen_meta, indent=2) or "(not available)",
        )
    merged = {**_DEFAULT_PROTOCOL, **{k: v for k, v in protocol.items() if v}}
    (stage_dir / "exp_plan.yaml").write_text(
        yaml.safe_dump({"review_protocol": merged}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (stage_dir / "review_protocol.md").write_text(_protocol_markdown(merged), encoding="utf-8")
    return StageResult(
        stage=Stage.EXPERIMENT_DESIGN,
        status=StageStatus.DONE,
        artifacts=("exp_plan.yaml", "review_protocol.md"),
        evidence_refs=("stage-09/review_protocol.md",),
    )


def load_protocol(run_dir: Path) -> dict[str, Any]:
    data = yaml.safe_load(_read_prior_artifact(run_dir, "exp_plan.yaml") or "") or {}
    protocol = data.get("review_protocol") if isinstance(data, dict) else None
    return protocol if isinstance(protocol, dict) else dict(_DEFAULT_PROTOCOL)


def _themes_text(protocol: dict[str, Any]) -> str:
    themes = protocol.get("themes") or []
    return "\n".join(
        f"- {t.get('name')}: {t.get('description', '')}" if isinstance(t, dict) else f"- {t}"
        for t in themes
    ) or "- (derive themes from the evidence)"


# ---------------------------------------------------------------------------
# Stage 14: eligibility, evidence table, PRISMA, figures, synthesis
# ---------------------------------------------------------------------------


def _numeric_outcomes(outcomes: Any) -> list[dict[str, Any]]:
    out = []
    for o in outcomes or []:
        if not isinstance(o, dict):
            continue
        value = o.get("value")
        if isinstance(value, str):
            try:
                value = float(value.strip().rstrip("%"))
            except ValueError:
                continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        out.append({"metric": str(o.get("metric", "")).strip(), "value": value,
                    "unit": str(o.get("unit", "") or "").strip()})
    return out


def _assess_cards(
    llm: LLMClient | None, pm: PromptManager, config: RCConfig,
    protocol: dict[str, Any], cards: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Pair each card with its eligibility/extraction row (None if not assessed)."""
    protocol_text = yaml.safe_dump(
        {k: protocol.get(k) for k in ("eligibility", "themes", "validation_levels",
                                       "appraisal_criteria", "outcome_metrics")},
        sort_keys=False, allow_unicode=True,
    )
    pairs: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for start in range(0, len(cards), _EVIDENCE_BATCH):
        batch = cards[start:start + _EVIDENCE_BATCH]
        rows: dict[str, dict[str, Any]] = {}
        if llm is not None:
            cards_text = "\n".join(
                json.dumps({k: v for k, v in c.items() if k != "is_template" and v},
                           ensure_ascii=False, default=str)
                for c in batch
            )
            data = _ask_json(llm, pm, "review_evidence", list_key="studies",
                             topic=config.research.topic, protocol=protocol_text,
                             cards=cards_text)
            rows = {str(r.get("card_id")): r for r in data.get("studies", []) if isinstance(r, dict)}
        pairs.extend((card, rows.get(str(card.get("card_id")))) for card in batch)
    return pairs


def execute_review_evidence(
    stage_dir: Path, run_dir: Path, config: RCConfig, adapters: AdapterBundle,
    *, llm: LLMClient | None = None, prompts: PromptManager | None = None,
) -> StageResult:
    from researchclaw.review.evidence import ground_text, is_grounded, source_numbers
    from researchclaw.review.figures import make_review_figures
    from researchclaw.review.prisma import build_prisma_counts, prisma_markdown
    from researchclaw.review.summary import (
        evidence_summary,
        evidence_table_markdown,
        summary_markdown,
    )

    pm = _pm(prompts)
    protocol = load_protocol(run_dir)
    cards = _json_artifact(run_dir, "cards.json").get("cards") or []
    shortlist = {
        str(r.get("paper_id")): r
        for r in _parse_jsonl_rows(_read_prior_artifact(run_dir, "shortlist.jsonl") or "")
    }

    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for card, row in _assess_cards(llm, pm, config, protocol, cards):
        paper = shortlist.get(str(card.get("paper_id")), {})
        base = {
            "card_id": card.get("card_id"),
            "paper_id": card.get("paper_id"),
            "cite_key": card.get("cite_key") or paper.get("cite_key", ""),
            "title": card.get("title") or paper.get("title", ""),
            "year": paper.get("year") or card.get("year") or 0,
            "venue": paper.get("venue", ""),
            "doi": paper.get("doi", ""),
            "source": paper.get("source", ""),
        }
        if card.get("is_template"):
            excluded.append({**base, "exclusion_reason": "no extractable information"})
            continue
        if row is None:
            # Passed screening but the eligibility call failed: keep it,
            # using the card's own extraction, and flag it.
            row = {"include": True, "eligibility_not_assessed": True}
        if row.get("include") is False or str(row.get("include")).lower() == "false":
            excluded.append({**base, "exclusion_reason": str(row.get("exclusion_reason") or "not eligible")})
            continue
        entry = {**base}
        # Only the paper's own record (title, year, abstract, retrieved
        # evidence snippet) can vouch for a number; values the LLM wrote that
        # are not in it are dropped and recorded.
        source = source_numbers(" ".join(
            str(paper.get(k) or "") for k in ("title", "year", "abstract", "evidence")
        ))
        ungrounded_numbers: list[str] = []
        for key in ("theme", "approach_category", "study_design", "data_population",
                    "validation", "validation_level", "appraisal"):
            value = row.get(key) or card.get(key, "")
            if isinstance(value, str):
                value, dropped = ground_text(value, source)
                ungrounded_numbers.extend(dropped)
            entry[key] = value
        outcomes = _numeric_outcomes(row.get("outcomes") or card.get("outcomes"))
        entry["outcomes"] = [o for o in outcomes if is_grounded(o["value"], source)]
        ungrounded = [o for o in outcomes if not is_grounded(o["value"], source)]
        if ungrounded:
            entry["ungrounded_outcomes"] = ungrounded
        if ungrounded_numbers:
            entry["ungrounded_numbers"] = ungrounded_numbers
        if paper.get("evidence"):
            entry["evidence"] = paper["evidence"]
        if row.get("eligibility_not_assessed"):
            entry["eligibility_not_assessed"] = True
        included.append(entry)

    prisma = build_prisma_counts(
        _json_artifact(run_dir, "search_meta.json"),
        _json_artifact(run_dir, "screen_meta.json"),
        included, excluded,
    )
    summary = evidence_summary(included)
    table_md = evidence_table_markdown(included)

    (stage_dir / "evidence_table.json").write_text(
        json.dumps({"generated": _utcnow_iso(), "studies": included, "excluded": excluded},
                   indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    (stage_dir / "evidence_table.md").write_text(table_md + "\n", encoding="utf-8")
    (stage_dir / "prisma_counts.json").write_text(json.dumps(prisma, indent=2), encoding="utf-8")
    (stage_dir / "evidence_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    figures = make_review_figures(prisma, included, stage_dir / "charts")
    n_dropped = sum(len(r.get("ungrounded_outcomes") or []) for r in included)
    n_kept = sum(len(r.get("outcomes") or []) for r in included)
    n_text = sum(len(r.get("ungrounded_numbers") or []) for r in included)
    (stage_dir / "grounding_report.json").write_text(json.dumps({
        "outcomes_kept": n_kept,
        "outcomes_dropped": n_dropped,
        "text_numbers_dropped": n_text,
        "studies_with_drops": [
            {"cite_key": r.get("cite_key"),
             "ungrounded_outcomes": r.get("ungrounded_outcomes", []),
             "ungrounded_numbers": r.get("ungrounded_numbers", [])}
            for r in included
            if r.get("ungrounded_outcomes") or r.get("ungrounded_numbers")
        ],
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    synthesis = ""
    questions = _read_prior_artifact(run_dir, "review_questions.md") or ""
    if llm is not None and included:
        synthesis = _ask(
            llm, pm, "review_synthesis",
            topic=config.research.topic,
            review_questions=questions[:6_000],
            themes=_themes_text(protocol),
            evidence_summary=summary_markdown(summary),
            evidence_table=table_md[:40_000],
        ).strip()
    analysis = "\n\n".join(filter(None, [
        "# Evidence synthesis",
        "## PRISMA flow\n" + prisma_markdown(prisma),
        "## Study characteristics (computed from the evidence table)\n"
        + summary_markdown(summary),
        "## Evidence table\n" + table_md,
        "## Figures\n" + "\n".join(f"- charts/{p.name}" for p in figures) if figures else "",
        "## Thematic synthesis\n" + synthesis if synthesis else "",
    ])) + "\n"
    (stage_dir / "analysis.md").write_text(analysis, encoding="utf-8")
    logger.info(
        "Stage 14 (review): %d included, %d excluded, %d figures; outcomes "
        "grounded in source text: %d kept, %d dropped; %d ungrounded numbers "
        "removed from text fields",
        len(included), len(excluded), len(figures), n_kept, n_dropped, n_text,
    )
    if not included:
        return StageResult(
            stage=Stage.RESULT_ANALYSIS,
            status=StageStatus.FAILED,
            artifacts=("analysis.md", "evidence_table.json", "prisma_counts.json"),
            error="No studies were eligible for the review after full assessment",
            decision="retry",
        )
    return StageResult(
        stage=Stage.RESULT_ANALYSIS,
        status=StageStatus.DONE,
        artifacts=("analysis.md", "evidence_table.json", "evidence_table.md",
                   "prisma_counts.json", "evidence_summary.json",
                   "grounding_report.json", "charts/"),
        evidence_refs=("stage-14/evidence_table.json", "stage-14/prisma_counts.json"),
    )


# ---------------------------------------------------------------------------
# Stage 15: coverage check
# ---------------------------------------------------------------------------


def execute_review_coverage(
    stage_dir: Path, run_dir: Path, config: RCConfig, adapters: AdapterBundle,
    *, llm: LLMClient | None = None, prompts: PromptManager | None = None,
) -> StageResult:
    from researchclaw.review.summary import summary_markdown

    protocol = load_protocol(run_dir)
    summary = _json_artifact(run_dir, "evidence_summary.json")
    result: dict[str, Any] = {}
    if llm is not None:
        result = _ask_json(
            llm, _pm(prompts), "review_coverage",
            topic=config.research.topic,
            review_questions=(_read_prior_artifact(run_dir, "review_questions.md") or "")[:6_000],
            themes=_themes_text(protocol),
            evidence_summary=summary_markdown(summary) if summary else "(none)",
        )
    decision = str(result.get("decision", "proceed")).strip().lower()
    if decision not in ("proceed", "expand_search"):
        decision = "proceed"
    gaps = [g for g in result.get("gaps", []) if isinstance(g, dict)]
    payload = {"decision": decision, "rationale": result.get("rationale", ""), "gaps": gaps,
               "generated": _utcnow_iso()}
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    (stage_dir / "coverage_gaps.json").write_text(text, encoding="utf-8")
    # Kept at the run root so it survives the stage-03..15 versioning on rollback.
    (run_dir / "coverage_gaps.json").write_text(text, encoding="utf-8")
    lines = [
        "# Coverage check",
        f"**Decision:** {decision.upper()}",
        "",
        str(payload["rationale"] or ""),
        "",
        "## Gaps (report as limitations if not filled)",
    ]
    lines += [f"- **{g.get('theme', '?')}**: {g.get('missing', '')}" for g in gaps] or ["- none"]
    (stage_dir / "decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return StageResult(
        stage=Stage.RESEARCH_DECISION,
        status=StageStatus.DONE,
        artifacts=("decision.md", "coverage_gaps.json"),
        evidence_refs=("stage-15/decision.md",),
        decision=decision,
    )
