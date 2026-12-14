"""Review-mode prompt overlay (``project.paper_type: review``).

Applied on top of whichever domain bank is active (ml / hep / biology), so
a review keeps its domain context. Entries with the same key as a bank stage
replace that stage's prompt; new keys (``review_*``) are used by the
review-mode code paths in Stages 8, 9, 14 and 15.

User overrides from ``prompts.custom_file`` and ``prompts.extra_prompts``
still apply on top of this overlay.
"""

from __future__ import annotations

from typing import Any

REVIEW_STAGES: dict[str, dict[str, Any]] = {
    # ── Stage 5: title/abstract screening (batched) ─────────────────────
    "literature_screen": {
        "system": (
            "You screen titles and abstracts for a literature review. Decide "
            "for EVERY candidate whether it is eligible for the review topic. "
            "Judge relevance to the topic, not novelty or recency: foundational "
            "and older studies are as eligible as recent ones. Reject papers "
            "from unrelated fields that only share keywords."
        ),
        "user": (
            "Review topic: {topic}\n"
            "Domains: {domains}\n\n"
            "Screen each candidate below. Include a paper when it reports, "
            "evaluates, compares or reviews approaches that fall within the "
            "topic. Exclude it when it is off-topic, not a research work, or "
            "has no usable abstract.\n\n"
            "Return JSON: {decisions:[{paper_id, title, include (true/false), "
            "relevance_score (0-1), reason (one short sentence)}]}.\n"
            "Return exactly one decision per candidate, in input order, and "
            "copy paper_id exactly.\n\n"
            "Candidates JSONL:\n{candidates_text}"
        ),
        "json_mode": True,
        "max_tokens": 8192,
    },
    # ── Stage 6: knowledge cards (batched) ──────────────────────────────
    "knowledge_extract": {
        "system": (
            "You extract structured evidence from research papers for a "
            "literature review. Use only information stated in the provided "
            "title, abstract and metadata. Never invent numbers: if a value "
            "is not reported, leave it out."
        ),
        "user": (
            "Review topic: {topic}\n\n"
            "Extract one evidence card per paper below.\n"
            "Return JSON: {cards:[{paper_id, title, cite_key, problem, method, "
            "approach_category, study_design, data_population, validation, "
            "outcomes:[{metric, value, unit}], findings, limitations, "
            "citation}]}.\n"
            "- approach_category: the family of approach the paper belongs "
            "to, in a few words (as used in the field).\n"
            "- study_design: e.g. primary study, retrospective analysis, "
            "prospective trial, benchmark/competition, review.\n"
            "- data_population: data source, modality, number of subjects or "
            "recordings, if stated.\n"
            "- validation: how results were validated (e.g. cross-validation, "
            "held-out data, pseudo-prospective, prospective), if stated.\n"
            "- outcomes: only metrics with numeric values stated in the "
            "input; value must be a number.\n"
            "- Preserve paper_id and cite_key exactly as given.\n"
            "- An 'evidence' field in the input (study design, sample size, "
            "journal quartile, takeaway) is reliable metadata; use it.\n\n"
            "Papers JSONL:\n{shortlist}"
        ),
        "json_mode": True,
        "max_tokens": 8192,
    },
}


def apply_review_overlay(stages: dict[str, dict[str, Any]]) -> None:
    """Merge the review overlay into a PromptManager stage table in place."""
    for name, entry in REVIEW_STAGES.items():
        stages[name] = {**stages.get(name, {}), **entry}
