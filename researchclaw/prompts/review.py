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
    # ── Stage 8: review questions (replaces hypothesis generation) ──────
    "review_questions": {
        "system": (
            "You are a senior researcher planning a critical literature review. "
            "You turn a topic and a literature synthesis into focused review "
            "questions and an organising taxonomy."
        ),
        "user": (
            "Review topic: {topic}\n\n"
            "Literature synthesis so far:\n{synthesis}\n\n"
            "Write markdown with these sections:\n"
            "## Review Questions\n"
            "3-6 numbered questions (RQ1..RQn) the review will answer. They "
            "must call for comparison and critical appraisal (e.g. how "
            "approaches differ, how strong and comparable the evidence is, "
            "what limits real-world use), not for new experiments.\n"
            "## Scope\n"
            "What is in and out of scope (populations, data, approaches, "
            "outcomes).\n"
            "## Taxonomy\n"
            "The categories the review will use to organise the literature, "
            "each with a one-line definition. These become the thematic "
            "sections of the paper.\n"
            "Do not propose hypotheses, experiments or a new method."
        ),
        "max_tokens": 4096,
    },
    # ── Stage 9: review protocol (approval gate) ────────────────────────
    "review_protocol": {
        "system": (
            "You write review protocols: explicit eligibility criteria, a "
            "data-extraction schema and appraisal criteria that a second "
            "reviewer could apply consistently."
        ),
        "user": (
            "Review topic: {topic}\n\n"
            "Review questions and taxonomy:\n{review_questions}\n\n"
            "Screening so far:\n{screening_summary}\n\n"
            "Return JSON: {eligibility:{include:[...], exclude:[...]}, "
            "themes:[{name, description}], extraction_fields:[{name, "
            "description}], validation_levels:[...], appraisal_criteria:[...], "
            "outcome_metrics:[...]}.\n"
            "- themes: the taxonomy categories that will organise the paper.\n"
            "- validation_levels: ordered from weakest to strongest evidence "
            "(e.g. in-sample, cross-validation, held-out, pseudo-prospective, "
            "prospective), adapted to the field.\n"
            "- appraisal_criteria: what makes a study's evidence more or less "
            "trustworthy in this field.\n"
            "- outcome_metrics: the metrics the review will compare across "
            "studies, with their usual names."
        ),
        "json_mode": True,
        "max_tokens": 4096,
    },
    # ── Stage 14a: eligibility + data extraction (batched) ──────────────
    "review_evidence": {
        "system": (
            "You apply a review protocol to evidence cards: decide eligibility "
            "and extract structured data. Use only what each card states. "
            "Never invent or estimate numbers."
        ),
        "user": (
            "Review topic: {topic}\n\n"
            "Protocol (eligibility, themes, validation levels, metrics):\n"
            "{protocol}\n\n"
            "For EVERY card below return one row.\n"
            "Return JSON: {studies:[{card_id, include (true/false), "
            "exclusion_reason, theme, approach_category, study_design, "
            "data_population, validation, validation_level, outcomes:[{metric, "
            "value, unit}], appraisal}]}.\n"
            "- include=false with a short exclusion_reason when the card fails "
            "the eligibility criteria or contains no usable information.\n"
            "- theme: one of the protocol themes.\n"
            "- validation_level: one of the protocol validation levels, or "
            "'not reported'.\n"
            "- outcomes: copy numeric values exactly as stated in the card; "
            "value must be a number; use the protocol metric names.\n"
            "- appraisal: one sentence on the strength and limitations of the "
            "study's evidence, per the appraisal criteria.\n\n"
            "Cards JSONL:\n{cards}"
        ),
        "json_mode": True,
        "max_tokens": 8192,
    },
    # ── Stage 14b: thematic synthesis ───────────────────────────────────
    "review_synthesis": {
        "system": (
            "You write the critical synthesis of a literature review. You "
            "compare and appraise studies; you do not list them one by one. "
            "Every claim about a study cites it as [cite_key]."
        ),
        "user": (
            "Review topic: {topic}\n\n"
            "Review questions:\n{review_questions}\n\n"
            "Themes:\n{themes}\n\n"
            "Computed summary of the evidence (exact; quote these numbers, do "
            "not compute new ones):\n{evidence_summary}\n\n"
            "Evidence table:\n{evidence_table}\n\n"
            "Write markdown with one '### <theme>' section per theme: what the "
            "studies in that theme did, how their results compare, how strong "
            "the evidence is (validation level, data, sample size), and what "
            "remains unresolved. Then '### Cross-cutting comparison' answering "
            "the review questions across themes, and '### Evidence gaps'.\n"
            "Only use numbers that appear in the evidence table or the computed "
            "summary, and cite the study for each."
        ),
        "max_tokens": 8192,
    },
    # ── Stage 15: coverage check ────────────────────────────────────────
    "review_coverage": {
        "system": (
            "You check whether a literature review's evidence base is "
            "sufficient to answer its review questions."
        ),
        "user": (
            "Review topic: {topic}\n\n"
            "Review questions:\n{review_questions}\n\n"
            "Themes:\n{themes}\n\n"
            "Evidence summary:\n{evidence_summary}\n\n"
            "Decide whether the included studies cover every review question "
            "and theme well enough. Choose 'expand_search' only if an important "
            "theme or question has no or almost no studies; otherwise "
            "'proceed' and list the remaining gaps as limitations.\n"
            "Return JSON: {decision: 'proceed'|'expand_search', rationale, "
            "gaps:[{theme, missing, suggested_queries:[...]}]}. "
            "suggested_queries: 2-4 short literature-search queries per gap."
        ),
        "json_mode": True,
        "max_tokens": 2048,
    },
}


def apply_review_overlay(stages: dict[str, dict[str, Any]]) -> None:
    """Merge the review overlay into a PromptManager stage table in place."""
    for name, entry in REVIEW_STAGES.items():
        stages[name] = {**stages.get(name, {}), **entry}
