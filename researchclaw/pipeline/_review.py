"""Review-mode helpers (``project.paper_type: "review"``).

In review mode the pipeline produces a literature review instead of an
empirical paper:

- Stages 10-13 (code generation, resource planning, experiment run, refine)
  are skipped.
- Stage 8 writes review questions, Stage 9 the review protocol, Stage 14
  the evidence table / PRISMA counts / figures, Stage 15 a coverage check.
- Output filenames stay the same (``hypotheses.md``, ``exp_plan.yaml``,
  ``analysis.md``, ``decision.md``) so contracts and consumers keep working;
  review-specific artifacts are written alongside them.
"""

from __future__ import annotations

from typing import Any

from researchclaw.pipeline.stages import Stage

REVIEW_SKIPPED_STAGES: frozenset[Stage] = frozenset({
    Stage.CODE_GENERATION,
    Stage.RESOURCE_PLANNING,
    Stage.EXPERIMENT_RUN,
    Stage.ITERATIVE_REFINE,
})

# Stage 14 in review mode synthesises evidence from the knowledge cards and
# the Stage 9 protocol instead of experiment runs.
REVIEW_INPUT_OVERRIDES: dict[Stage, tuple[str, ...]] = {
    Stage.RESULT_ANALYSIS: ("cards/", "exp_plan.yaml"),
}

# Stage 22 exports experiment code in research mode; a review has none.
REVIEW_OUTPUT_OVERRIDES: dict[Stage, tuple[str, ...]] = {
    Stage.EXPORT_PUBLISH: ("paper_final.md",),
}

# Stage 15 decision -> rollback target in review mode.
REVIEW_DECISION_ROLLBACK: dict[str, Stage] = {
    "expand_search": Stage.SEARCH_STRATEGY,
}

REVIEW_ARTIFACTS = {
    "screening_log": "screening_log.jsonl",
    "review_questions": "review_questions.md",
    "review_protocol": "review_protocol.md",
    "evidence_table_json": "evidence_table.json",
    "evidence_table_md": "evidence_table.md",
    "prisma_counts": "prisma_counts.json",
    "coverage_gaps": "coverage_gaps.json",
}


def is_review_mode(config: Any) -> bool:
    """Return True when the run should produce a literature review."""
    project = getattr(config, "project", None)
    paper_type = str(getattr(project, "paper_type", "") or "").strip().lower()
    return paper_type == "review"


def stage_input_files(stage: Stage, default_inputs: tuple[str, ...], config: Any) -> tuple[str, ...]:
    """Contract input files for *stage*, honouring review-mode overrides."""
    if is_review_mode(config) and stage in REVIEW_INPUT_OVERRIDES:
        return REVIEW_INPUT_OVERRIDES[stage]
    return default_inputs
