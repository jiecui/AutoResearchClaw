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
    # ── Stage 16: outline (replaces the conference-paper outline) ───────
    "paper_outline": {
        "system": (
            "You plan critical literature review articles for peer-reviewed "
            "journals. A review's contribution is its synthesis and appraisal "
            "of existing work — never a new method, framework name or acronym."
            "{venue_guidance}"
        ),
        "user": (
            "{preamble}\n\n"
            "{academic_style_guide}\n\n"
            "Create a detailed outline in markdown for a critical review article.\n"
            "Use this structure (theme sections come from the taxonomy/themes in "
            "the evidence synthesis):\n"
            "1. Introduction — motivation, scope, the review questions, what this "
            "review adds over earlier reviews.\n"
            "2. Review Methodology — sources searched and date, search queries, "
            "year range, eligibility criteria, screening and selection (PRISMA "
            "counts and flow diagram), data extraction and appraisal criteria.\n"
            "3. Overview of Included Studies — characteristics (years, approach "
            "categories, data, validation levels), the evidence table and figures.\n"
            "4..k. One section per theme — critical comparison within the theme.\n"
            "k+1. Comparative Analysis — across themes: reported performance, "
            "validation rigour, data and comparability of results.\n"
            "k+2. Translation and Practical Readiness — what stands between the "
            "evidence and real-world use.\n"
            "k+3. Open Challenges and Future Directions.\n"
            "k+4. Limitations of This Review.\n"
            "k+5. Conclusion.\n\n"
            "For each section give goals, a word target, the studies to cite "
            "([cite_key]) and the tables/figures to use (figure files are listed in "
            "the evidence synthesis). Propose 3 descriptive candidate titles that "
            "state the topic and that the article is a review — do NOT invent a "
            "method name or acronym. Do NOT plan experiments.\n"
            "{topic_constraint}"
            "{feedback}"
            "Evidence synthesis:\n{analysis}\n\nCoverage check:\n{decision}"
        ),
        "max_tokens": 8192,
    },
    # ── Stage 17: draft system prompt (per-call instructions are built in
    # _write_review_sections) ──────────────────────────────────────────
    "paper_draft": {
        "system": (
            "You write critical literature review articles for peer-reviewed "
            "journals.{venue_guidance}\n\n"
            "PRINCIPLES:\n"
            "1. SYNTHESIS: Organise by theme and compare studies; never "
            "summarise papers one after another.\n"
            "2. APPRAISAL: Weigh each result by the strength of its evidence "
            "(validation level, data, sample size) before comparing it.\n"
            "3. BALANCE: Treat competing approaches even-handedly; state where "
            "evidence is weak or missing.\n"
            "4. TRACEABILITY: Every statement about a study cites it as "
            "[cite_key]. Only use numbers from the evidence table, the computed "
            "summary or the PRISMA counts — never estimate or invent values.\n"
            "5. NO NEW METHOD: Do not propose, name or evaluate a new method, "
            "framework or acronym, and do not describe experiments as if you "
            "ran them.\n"
            "6. PROSE: Write flowing academic prose; tables summarise evidence."
        ),
        "user": (
            "{preamble}\n\n{topic_constraint}{citation_instruction}\n\n"
            "Outline:\n{outline}"
        ),
    },
    # ── Stage 18: peer review of a review article ───────────────────────
    "peer_review": {
        "system": "You are a critical but fair reviewer for a journal that publishes review articles.",
        "user": (
            "Review this literature review article on: {topic}\n"
            "Output markdown with Reviewer A (review methodologist), Reviewer B "
            "(domain expert) and Reviewer C (critical appraisal / translation "
            "expert), each with strengths, weaknesses and actionable revisions.\n\n"
            "Check specifically:\n"
            "1. SEARCH AND SELECTION: Are sources, dates, queries, eligibility "
            "criteria and PRISMA counts reported and consistent with the record "
            "below? Is the flow diagram referenced?\n"
            "2. COVERAGE AND BALANCE: Are the main approaches and landmark studies "
            "covered? Are competing approaches treated even-handedly?\n"
            "3. SYNTHESIS, NOT LISTING: Does each thematic section compare and "
            "appraise studies, or merely summarise them one by one?\n"
            "4. ACCURACY: Do reported numbers and characterisations match the "
            "evidence table? Is every claim about a study cited?\n"
            "5. CRITICAL APPRAISAL: Is the strength of evidence (validation level, "
            "data, sample size) weighed when comparing results?\n"
            "6. ACTIONABLE CONCLUSIONS: Are open challenges specific, and do the "
            "conclusions follow from the evidence?\n"
            "7. FORM: Flowing prose, informative tables and figures, a descriptive "
            "title without invented acronyms.\n\n"
            "Paper draft:\n{draft}\n\n"
            "Search, selection and evidence record:\n{experiment_evidence}"
        ),
        "max_tokens": 8192,
    },
    # ── Stage 19: revision of a review article ──────────────────────────
    "paper_revision": {
        "system": (
            "You revise literature review articles. Keep every factual claim "
            "traceable to a cited study and keep reported numbers exactly as in "
            "the draft's evidence."
        ),
        "user": (
            "{academic_style_guide}\n"
            "{narrative_writing_rules}\n"
            "{anti_hedging_rules}\n"
            "{anti_repetition_rules}\n"
            "Revise the review article to address all reviewer comments.\n"
            "Return revised markdown only.\n\n"
            "REVISION RULES:\n"
            "- Keep the review structure (Introduction, Review Methodology, "
            "Overview of Included Studies, thematic sections, Comparative "
            "Analysis, Readiness, Open Challenges, Limitations of This Review, "
            "Conclusion). Do NOT add Method/Experiments sections or a new method.\n"
            "- Keep PRISMA counts and other numbers exactly as stated; do not "
            "invent new values.\n"
            "- Turn study-by-study listing into comparison and appraisal.\n"
            "- Keep the figure references (![Caption](charts/...)).\n"
            "- CITATION FORMAT (CRITICAL): keep citations in [cite_key] format "
            "exactly as in the draft, and do NOT add citation keys that are not "
            "already in the draft.\n"
            "{writing_structure}\n"
            "{topic_constraint}\n"
            "Reviews:\n{reviews}\n\n"
            "Draft:\n{draft}"
        ),
        "max_tokens": 16384,
    },
    # ── Stage 20: quality gate for a review article ─────────────────────
    "quality_gate": {
        "system": "You are the final quality gate for a literature review article.",
        "user": (
            "Evaluate this review article and return JSON.\n"
            "Schema: {score_1_to_10:number, verdict:string, strengths:[...], "
            "weaknesses:[...], required_actions:[...]}.\n"
            "Score on: transparency of search and selection (PRISMA-style "
            "reporting); coverage and balance; critical synthesis rather than "
            "listing; appraisal of evidence strength; accuracy and citation of "
            "every claim; specific, well-founded conclusions and open "
            "challenges; clarity. Do not penalise the absence of new "
            "experiments — this is a review.\n"
            "Threshold: {quality_threshold}\n"
            "Paper:\n{revised}"
        ),
        "json_mode": True,
    },
}


def apply_review_overlay(stages: dict[str, dict[str, Any]]) -> None:
    """Merge the review overlay into a PromptManager stage table in place."""
    for name, entry in REVIEW_STAGES.items():
        stages[name] = {**stages.get(name, {}), **entry}
