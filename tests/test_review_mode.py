# pyright: reportPrivateUsage=false
"""Review mode (``project.paper_type: review``) behaviour."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from researchclaw.adapters import AdapterBundle
from researchclaw.config import RCConfig, validate_config
from researchclaw.pipeline import runner as rc_runner
from researchclaw.pipeline._review import (
    REVIEW_SKIPPED_STAGES,
    is_review_mode,
    stage_input_files,
)
from researchclaw.pipeline.executor import StageResult
from researchclaw.pipeline.stages import Stage, StageStatus


def _config_dict(tmp_path: Path, **project: Any) -> dict[str, Any]:
    return {
        "project": {"name": "review-test", "mode": "full-auto", **project},
        "research": {"topic": "seizure forecasting methods"},
        "runtime": {"timezone": "UTC"},
        "notifications": {"channel": "local"},
        "knowledge_base": {"backend": "markdown", "root": str(tmp_path / "kb")},
        "openclaw_bridge": {},
        "llm": {
            "provider": "openai-compatible",
            "base_url": "http://localhost:1234/v1",
            "api_key_env": "RC_TEST_KEY",
            "api_key": "inline",
        },
    }


@pytest.fixture()
def review_config(tmp_path: Path) -> RCConfig:
    return RCConfig.from_dict(
        _config_dict(tmp_path, paper_type="review"),
        project_root=tmp_path,
        check_paths=False,
    )


@pytest.fixture()
def run_dir(tmp_path: Path) -> Path:
    d = tmp_path / "run"
    d.mkdir()
    return d


def _done(stage: Stage, decision: str = "proceed") -> StageResult:
    return StageResult(
        stage=stage, status=StageStatus.DONE, artifacts=("out.md",), decision=decision
    )


# ── Config ────────────────────────────────────────────────────────────────


class TestReviewConfig:
    def test_defaults_to_research(self, tmp_path: Path) -> None:
        cfg = RCConfig.from_dict(_config_dict(tmp_path), check_paths=False)
        assert cfg.project.paper_type == "research"
        assert not is_review_mode(cfg)
        assert cfg.export.target_conference == "neurips_2025"

    def test_review_parsing_and_export_default(self, tmp_path: Path) -> None:
        data = _config_dict(tmp_path, paper_type="Review")
        data["review"] = {"max_shortlist": 40, "card_batch_size": 5, "max_rollbacks": 0}
        cfg = RCConfig.from_dict(data, check_paths=False)
        assert is_review_mode(cfg)
        assert cfg.export.target_conference == "article"
        assert cfg.review.max_shortlist == 40
        assert cfg.review.card_batch_size == 5
        assert cfg.review.max_rollbacks == 0
        assert cfg.review.screen_batch_size == 50

    def test_explicit_export_is_kept(self, tmp_path: Path) -> None:
        data = _config_dict(tmp_path, paper_type="review")
        data["export"] = {"target_conference": "ieee_journal"}
        cfg = RCConfig.from_dict(data, check_paths=False)
        assert cfg.export.target_conference == "ieee_journal"

    def test_invalid_paper_type_fails_validation(self, tmp_path: Path) -> None:
        result = validate_config(_config_dict(tmp_path, paper_type="essay"), check_paths=False)
        assert any("project.paper_type" in e for e in result.errors)


def test_stage14_inputs_overridden_only_in_review_mode(
    tmp_path: Path, review_config: RCConfig
) -> None:
    research = RCConfig.from_dict(_config_dict(tmp_path), check_paths=False)
    assert stage_input_files(Stage.RESULT_ANALYSIS, ("runs/",), research) == ("runs/",)
    assert stage_input_files(Stage.RESULT_ANALYSIS, ("runs/",), review_config) == (
        "cards/",
        "exp_plan.yaml",
    )
    assert stage_input_files(Stage.PAPER_DRAFT, ("outline.md",), review_config) == (
        "outline.md",
    )


# ── Runner routing ────────────────────────────────────────────────────────


def test_review_mode_skips_experiment_stages(
    monkeypatch: pytest.MonkeyPatch, run_dir: Path, review_config: RCConfig
) -> None:
    executed: list[Stage] = []

    def fake_execute(stage: Stage, **_kw: Any) -> StageResult:
        executed.append(stage)
        return _done(stage)

    monkeypatch.setattr(rc_runner, "execute_stage", fake_execute)
    results = rc_runner.execute_pipeline(
        run_dir=run_dir,
        run_id="review-run",
        config=review_config,
        adapters=AdapterBundle(),
        to_stage=Stage.RESEARCH_DECISION,
    )

    assert not set(executed) & REVIEW_SKIPPED_STAGES
    assert Stage.RESULT_ANALYSIS in executed and Stage.EXPERIMENT_DESIGN in executed
    skipped = [r for r in results if r.decision == "skipped_review_mode"]
    assert {r.stage for r in skipped} == set(REVIEW_SKIPPED_STAGES)
    meta = json.loads((run_dir / "stage-12" / "decision.json").read_text())
    assert meta["status"] == "done" and meta["decision"] == "skipped_review_mode"


def test_expand_search_rolls_back_once_then_proceeds(
    monkeypatch: pytest.MonkeyPatch, run_dir: Path, review_config: RCConfig
) -> None:
    executed: list[Stage] = []

    def fake_execute(stage: Stage, **_kw: Any) -> StageResult:
        executed.append(stage)
        if stage == Stage.RESEARCH_DECISION:
            return _done(stage, decision="expand_search")
        return _done(stage)

    monkeypatch.setattr(rc_runner, "execute_stage", fake_execute)
    rc_runner.execute_pipeline(
        run_dir=run_dir,
        run_id="review-run",
        config=review_config,
        adapters=AdapterBundle(),
        to_stage=Stage.PAPER_OUTLINE,
    )

    assert executed.count(Stage.SEARCH_STRATEGY) == 2  # original + one rollback
    assert executed.count(Stage.RESEARCH_DECISION) == 2
    assert executed[-1] == Stage.PAPER_OUTLINE
    history = json.loads((run_dir / "decision_history.json").read_text())
    assert [h["decision"] for h in history] == ["expand_search"]


def test_research_mode_still_runs_experiment_stages(
    monkeypatch: pytest.MonkeyPatch, run_dir: Path, tmp_path: Path
) -> None:
    executed: list[Stage] = []

    def fake_execute(stage: Stage, **_kw: Any) -> StageResult:
        executed.append(stage)
        return _done(stage)

    monkeypatch.setattr(rc_runner, "execute_stage", fake_execute)
    cfg = RCConfig.from_dict(_config_dict(tmp_path), check_paths=False)
    rc_runner.execute_pipeline(
        run_dir=run_dir,
        run_id="research-run",
        config=cfg,
        adapters=AdapterBundle(),
        to_stage=Stage.RESULT_ANALYSIS,
    )
    assert REVIEW_SKIPPED_STAGES <= set(executed)


# ── Stage 20 / 22 ─────────────────────────────────────────────────────────


class _JudgeLLM:
    def __init__(self, score: float) -> None:
        self.score = score
        self.prompts: list[str] = []

    def chat(self, messages: list[dict[str, str]], **_kw: Any) -> Any:
        self.prompts.append(messages[-1]["content"])

        class _R:
            content = json.dumps(
                {"score_1_to_10": self.score, "verdict": "ok", "weaknesses": []}
            )

        return _R()


def _write(run_dir: Path, stage: int, name: str, text: str) -> None:
    d = run_dir / f"stage-{stage:02d}"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(text, encoding="utf-8")


PAPER_WITH_TABLE = (
    "# Review\n\n## Results\n\n"
    "| Study | Sensitivity (%) | FPR/h |\n|---|---|---|\n"
    "| Cook 2013 | 65.5 | 0.15 |\n| Other 2020 | 99.9 | 0.20 |\n"
)
EVIDENCE = {
    "studies": [
        {"cite_key": "cook2013", "year": 2013, "outcomes": [
            {"metric": "sensitivity", "value": 0.655},
            {"metric": "fpr_per_h", "value": 0.15},
        ]},
    ]
}


def test_quality_gate_review_mode_no_cap_and_number_check(
    run_dir: Path, review_config: RCConfig
) -> None:
    from researchclaw.pipeline.stage_impls._review_publish import _execute_quality_gate

    _write(run_dir, 19, "paper_revised.md", PAPER_WITH_TABLE)
    _write(run_dir, 14, "evidence_table.json", json.dumps(EVIDENCE))
    cfg = replace(
        review_config,
        research=replace(review_config.research, quality_threshold=7.0),
    )
    llm = _JudgeLLM(score=8.0)
    stage_dir = run_dir / "stage-20"
    stage_dir.mkdir()

    result = _execute_quality_gate(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm)

    report = json.loads((stage_dir / "quality_report.json").read_text())
    assert result.status == StageStatus.DONE  # no experiment -> no 3/10 cap
    assert report["score_1_to_10"] == 8.0
    check = report["literature_number_check"]
    assert check["evidence_rows"] == 1
    assert check["checked"] == 6 and check["matched"] == 3  # incl. study years
    assert {u["value"] for u in check["unmatched"]} == {"2020", "99.9", "0.20"}
    assert "Literature-number check" in llm.prompts[0]
    flags = json.loads((stage_dir / "fabrication_flags.json").read_text())
    assert flags["fabrication_suspected"] is False


def test_number_check_matches_percent_and_fraction() -> None:
    from researchclaw.review.evidence import check_table_numbers, evidence_values

    known = evidence_values(EVIDENCE["studies"])
    check = check_table_numbers("| a | 65.5 | 0.655 | 3 |\n", known)
    assert check.checked == 2 and check.matched == 2  # "3" is structural


# ── Stage 5 / 6 batching ──────────────────────────────────────────────────


class _ScriptedLLM:
    """Answers each call from a function of the user prompt."""

    def __init__(self, respond: Any) -> None:
        self.respond = respond
        self.calls: list[str] = []

    def chat(self, messages: list[dict[str, str]], **_kw: Any) -> Any:
        user = messages[-1]["content"]
        self.calls.append(user)

        class _R:
            content = json.dumps(self.respond(user, len(self.calls)))

        return _R()


def _jsonl_rows(text: str, marker: str) -> list[dict[str, Any]]:
    body = text.split(marker, 1)[1]
    rows = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    return rows


def _candidates(n: int, topic_word: str = "seizure") -> list[dict[str, Any]]:
    return [
        {
            "paper_id": f"p{i}",
            "title": f"{topic_word} forecasting study {i}",
            "abstract": f"We study {topic_word} forecasting.",
            "year": 2000 + i,
            "source": "openalex",
        }
        for i in range(n)
    ]


def test_review_screening_batches_logs_every_paper_and_caps(
    run_dir: Path, review_config: RCConfig
) -> None:
    from researchclaw.pipeline.stage_impls._literature import _execute_literature_screen
    from researchclaw.prompts import PromptManager

    rows = _candidates(12) + [
        {"paper_id": "off", "title": "Database normalization", "abstract": "SQL tables."}
    ]
    _write(run_dir, 4, "candidates.jsonl", "\n".join(json.dumps(r) for r in rows))

    def respond(user: str, _n: int) -> dict[str, Any]:
        batch = _jsonl_rows(user, "Candidates JSONL:")
        return {"decisions": [
            {
                "paper_id": r["paper_id"],
                "include": int(r["paper_id"][1:]) % 3 != 0,  # p0,p3,p6,p9 excluded
                "relevance_score": int(r["paper_id"][1:]) / 20,
                "reason": "r",
            }
            for r in batch
        ]}

    cfg = replace(
        review_config,
        review=replace(review_config.review, screen_batch_size=5, max_shortlist=6),
    )
    llm = _ScriptedLLM(respond)
    stage_dir = run_dir / "stage-05"
    stage_dir.mkdir()
    result = _execute_literature_screen(
        stage_dir, run_dir, cfg, AdapterBundle(), llm=llm,
        prompts=PromptManager(review_mode=True),
    )

    assert result.status == StageStatus.DONE
    assert len(llm.calls) == 3  # 12 candidates in batches of 5
    log = [json.loads(line) for line in (stage_dir / "screening_log.jsonl").read_text().splitlines()]
    assert len(log) == 13  # every candidate, incl. the keyword pre-filter drop
    assert {e["decision"] for e in log if e["paper_id"] == "off"} == {"excluded"}
    shortlist = [json.loads(line) for line in (stage_dir / "shortlist.jsonl").read_text().splitlines()]
    assert [r["paper_id"] for r in shortlist] == ["p11", "p10", "p8", "p7", "p5", "p4"]
    meta = json.loads((stage_dir / "screen_meta.json").read_text())
    assert meta == {
        "mode": "review", "candidates": 13, "prefilter_excluded": 1, "screened": 12,
        "screening_errors": 0, "eligible": 8, "excluded_at_screening": 4,
        "beyond_cap": 2, "shortlisted": 6,
    }


def test_review_screening_reasks_for_unmatched_rows(
    run_dir: Path, review_config: RCConfig
) -> None:
    from researchclaw.pipeline.stage_impls._literature import _execute_literature_screen
    from researchclaw.prompts import PromptManager

    _write(run_dir, 4, "candidates.jsonl", "\n".join(json.dumps(r) for r in _candidates(4)))

    def respond(user: str, n: int) -> dict[str, Any]:
        batch = _jsonl_rows(user, "Candidates JSONL:")
        if n == 1:  # ids the batch doesn't contain: nothing matches
            return {"decisions": [{"paper_id": f"x{i}", "include": True} for i in range(4)]}
        if n == 2:  # skips p3
            return {"decisions": [{"paper_id": r["paper_id"], "include": True}
                                  for r in batch if r["paper_id"] != "p3"]}
        return {"decisions": [{"paper_id": r["paper_id"], "include": False, "reason": "off"}
                              for r in batch]}

    cfg = replace(review_config, review=replace(review_config.review, screen_batch_size=10))
    llm = _ScriptedLLM(respond)
    stage_dir = run_dir / "stage-05"
    stage_dir.mkdir()
    _execute_literature_screen(stage_dir, run_dir, cfg, AdapterBundle(), llm=llm,
                               prompts=PromptManager(review_mode=True))

    assert len(llm.calls) == 3
    assert [r["paper_id"] for r in _jsonl_rows(llm.calls[2], "Candidates JSONL:")] == ["p3"]
    meta = json.loads((stage_dir / "screen_meta.json").read_text())
    assert meta["screening_errors"] == 0
    assert meta["eligible"] == 3 and meta["excluded_at_screening"] == 1


def test_cards_are_batched_with_template_fallback_per_batch(
    run_dir: Path, review_config: RCConfig
) -> None:
    from researchclaw.pipeline.stage_impls._literature import _execute_knowledge_extract
    from researchclaw.prompts import PromptManager

    papers = _candidates(5)
    papers[0]["evidence"] = "study type: rct; N=20"
    _write(run_dir, 5, "shortlist.jsonl", "\n".join(json.dumps(p) for p in papers))

    def respond(user: str, n: int) -> dict[str, Any]:
        batch = _jsonl_rows(user, "Papers JSONL:")
        if batch[0]["paper_id"] == "p4":
            return {"cards": []}  # last batch fails (twice, incl. retry)
        return {"cards": [
            {"paper_id": p["paper_id"], "title": p["title"], "method": f"m-{p['paper_id']}",
             "outcomes": [{"metric": "sensitivity", "value": 0.8, "unit": ""}]}
            for p in reversed(batch)  # out of order: must be matched by id
        ]}

    cfg = replace(review_config, review=replace(review_config.review, card_batch_size=2))
    llm = _ScriptedLLM(respond)
    stage_dir = run_dir / "stage-06"
    stage_dir.mkdir()
    result = _execute_knowledge_extract(
        stage_dir, run_dir, cfg, AdapterBundle(), llm=llm,
        prompts=PromptManager(review_mode=True),
    )

    assert result.status == StageStatus.DONE
    assert len(llm.calls) == 4  # 3 batches + 1 retry of the failing one
    data = json.loads((stage_dir / "cards.json").read_text())
    cards = data["cards"]
    assert [c["card_id"] for c in cards] == [f"card-{i}" for i in range(1, 6)]
    assert [c.get("method") for c in cards[:4]] == ["m-p0", "m-p1", "m-p2", "m-p3"]
    assert cards[4]["is_template"] is True and data["template_cards"] == 1
    assert cards[0]["evidence"] == "study type: rct; N=20"
    assert len(list((stage_dir / "cards").glob("card-*.md"))) == 5
    assert "- sensitivity: 0.8" in (stage_dir / "cards" / "card-1.md").read_text()


def test_review_overlay_only_in_review_mode() -> None:
    from researchclaw.prompts import PromptManager

    research = PromptManager()
    review = PromptManager(review_mode=True)
    assert "decisions" not in research.for_stage(
        "literature_screen", topic="t", domains="d", quality_threshold="1",
        candidates_text="x",
    ).user
    assert "decisions" in review.for_stage(
        "literature_screen", topic="t", domains="d", quality_threshold="1",
        candidates_text="x",
    ).user
    assert review.review_mode and not research.review_mode


# ── Stages 8 / 9 / 14 / 15 in review mode ─────────────────────────────────


def _cards_fixture(run_dir: Path) -> None:
    cards = [
        {"card_id": "card-1", "paper_id": "p1", "cite_key": "cook2013", "title": "Prospective iEEG advisory",
         "outcomes": [{"metric": "sensitivity", "value": 0.65}]},
        {"card_id": "card-2", "paper_id": "p2", "cite_key": "kuhl2018", "title": "Deep learning forecasting",
         "data_population": "Melbourne cohort of 15 patients", "validation": "held-out, 2012",
         "outcomes": [{"metric": "sensitivity", "value": 0.75},
                      {"metric": "specificity", "value": 0.93}]},
        {"card_id": "card-3", "paper_id": "p3", "cite_key": "baud2018", "title": "Multiday cycles",
         "outcomes": [{"metric": "Sensitivity", "value": "0.8"}]},
        {"card_id": "card-4", "paper_id": "p4", "cite_key": "off2020", "title": "Seizure detection only"},
        {"card_id": "card-5", "paper_id": "p5", "cite_key": "tpl2021", "title": "Unparsed", "is_template": True},
    ]
    _write(run_dir, 6, "cards.json", json.dumps({"cards": cards}))
    abstracts = {
        "p1": "A prospective advisory system reached 65% sensitivity.",
        "p2": "Deep learning on 12 patients forecast seizures with sensitivity 0.75.",
        "p3": "Multiday cycles gave a sensitivity of 0.8.",
    }
    _write(run_dir, 5, "shortlist.jsonl", "\n".join(
        json.dumps({"paper_id": f"p{i}", "year": 2010 + i, "source": "openalex",
                    "abstract": abstracts.get(f"p{i}", "")}) for i in range(1, 6)
    ))
    _write(run_dir, 4, "search_meta.json", json.dumps({
        "total_candidates": 60, "records_identified": 80, "records_after_dedup": 55,
        "identified_by_source": {"openalex": 50, "arxiv": 30},
    }))
    _write(run_dir, 5, "screen_meta.json", json.dumps({
        "candidates": 60, "prefilter_excluded": 10, "excluded_at_screening": 45,
        "beyond_cap": 0, "screening_errors": 0, "shortlisted": 5,
    }))
    _write(run_dir, 7, "synthesis.md", "# Synthesis\nClusters...")


def _review_llm(decision: str = "expand_search") -> _ScriptedLLM:
    def respond(user: str, _n: int) -> Any:
        if "Cards JSONL:" in user:
            rows = _jsonl_rows(user, "Cards JSONL:")
            studies = []
            for c in rows:
                if c["card_id"] == "card-4":
                    studies.append({"card_id": "card-4", "include": False,
                                    "exclusion_reason": "detection, not forecasting"})
                    continue
                studies.append({
                    "card_id": c["card_id"], "include": True,
                    "theme": "ML" if c["card_id"] == "card-2" else "non-ML",
                    "approach_category": "deep learning" if c["card_id"] == "card-2" else "cycle model",
                    "validation_level": "prospective" if c["card_id"] == "card-1" else "held-out",
                    "outcomes": c.get("outcomes", []),
                    "appraisal": "ok",
                })
            return {"studies": studies}
        if "Return JSON: {eligibility" in user:
            return {"eligibility": {"include": ["forecasting studies"], "exclude": ["detection only"]},
                    "themes": [{"name": "ML", "description": "learned"},
                               {"name": "non-ML", "description": "dynamics"}]}
        if "decision: 'proceed'|'expand_search'" in user:
            return {"decision": decision, "rationale": "wearables missing",
                    "gaps": [{"theme": "wearables", "missing": "no wearable studies",
                              "suggested_queries": ["wearable seizure forecasting"]}]}
        return {"_text": True}

    llm = _ScriptedLLM(respond)
    original = llm.chat

    def chat(messages: list[dict[str, str]], **kw: Any) -> Any:
        r = original(messages, **kw)
        if '"_text": true' in r.content:  # markdown prompts get plain text back
            class _T:
                content = "## Review Questions\n1. RQ1 compare approaches\n## Taxonomy\n- ML\n- non-ML"
            return _T()
        return r

    llm.chat = chat  # type: ignore[method-assign]
    return llm


def test_review_stages_8_to_15_produce_review_artifacts(
    run_dir: Path, review_config: RCConfig
) -> None:
    from researchclaw.pipeline.stage_impls._analysis import (
        _execute_research_decision,
        _execute_result_analysis,
    )
    from researchclaw.pipeline.stage_impls._experiment_design import _execute_experiment_design
    from researchclaw.pipeline.stage_impls._synthesis import _execute_hypothesis_gen
    from researchclaw.prompts import PromptManager

    _cards_fixture(run_dir)
    llm = _review_llm()
    pm = PromptManager(review_mode=True)
    for stage, fn in ((8, _execute_hypothesis_gen), (9, _execute_experiment_design),
                      (14, _execute_result_analysis), (15, _execute_research_decision)):
        d = run_dir / f"stage-{stage:02d}"
        d.mkdir(exist_ok=True)
        result = fn(d, run_dir, review_config, AdapterBundle(), llm=llm, prompts=pm)
        assert result.status == StageStatus.DONE, (stage, result.error)

    assert "RQ1" in (run_dir / "stage-08" / "hypotheses.md").read_text()
    assert "review_protocol" in (run_dir / "stage-09" / "exp_plan.yaml").read_text()
    assert "detection only" in (run_dir / "stage-09" / "review_protocol.md").read_text()

    s14 = run_dir / "stage-14"
    table = json.loads((s14 / "evidence_table.json").read_text())
    assert [s["cite_key"] for s in table["studies"]] == ["cook2013", "kuhl2018", "baud2018"]
    assert table["studies"][0]["year"] == 2011  # from the shortlist, not the LLM
    assert table["studies"][2]["outcomes"] == [{"metric": "Sensitivity", "value": 0.8, "unit": ""}]
    # Values not in the paper's own abstract are dropped and recorded.
    kuhl = table["studies"][1]
    assert [o["metric"] for o in kuhl["outcomes"]] == ["sensitivity"]
    assert kuhl["ungrounded_outcomes"] == [{"metric": "specificity", "value": 0.93, "unit": ""}]
    assert kuhl["data_population"] == "Melbourne cohort of n.r. patients"
    assert kuhl["ungrounded_numbers"] == ["15"]
    assert kuhl["validation"] == "held-out, 2012"  # the paper's own year (shortlist metadata)
    grounding = json.loads((s14 / "grounding_report.json").read_text())
    assert grounding["outcomes_kept"] == 3 and grounding["outcomes_dropped"] == 1
    reasons = {e["cite_key"]: e["exclusion_reason"] for e in table["excluded"]}
    assert reasons == {"off2020": "detection, not forecasting", "tpl2021": "no extractable information"}

    prisma = json.loads((s14 / "prisma_counts.json").read_text())
    assert prisma["identification"] == {
        "records_identified": 80, "by_source": {"openalex": 50, "arxiv": 30},
        "other_sources": 5, "duplicates_removed": 25,
    }
    assert prisma["screening"]["records_excluded"] == 55
    assert prisma["eligibility"]["reports_assessed"] == 5
    assert prisma["eligibility"]["reports_excluded"] == 2
    assert prisma["included"]["studies"] == 3

    charts = {p.name for p in (s14 / "charts").glob("*.png")}
    assert charts == {"fig_prisma_flow.png", "fig_studies_per_year.png",
                      "fig_studies_by_approach.png", "fig_performance_by_validation.png"}
    analysis = (s14 / "analysis.md").read_text()
    for heading in ("## PRISMA flow", "## Study characteristics", "## Evidence table",
                    "## Thematic synthesis"):
        assert heading in analysis
    assert "sensitivity: 0.65–0.8 across 3 studies" in analysis

    assert result.decision == "expand_search"
    gaps = json.loads((run_dir / "coverage_gaps.json").read_text())
    assert gaps["gaps"][0]["suggested_queries"] == ["wearable seizure forecasting"]
    assert "EXPAND_SEARCH" in (run_dir / "stage-15" / "decision.md").read_text()


def test_search_strategy_adds_coverage_gap_queries(run_dir: Path, review_config: RCConfig) -> None:
    from researchclaw.pipeline.stage_impls._literature import _execute_search_strategy

    (run_dir / "coverage_gaps.json").write_text(json.dumps(
        {"gaps": [{"suggested_queries": ["wearable seizure forecasting"]}]}
    ))
    d = run_dir / "stage-03"
    d.mkdir()
    _execute_search_strategy(d, run_dir, review_config, AdapterBundle(), llm=None)
    queries = json.loads((d / "queries.json").read_text())["queries"]
    assert queries[-1] == "wearable seizure forecasting"


def test_execute_stage_14_review_contract_uses_cards_not_runs(
    monkeypatch: pytest.MonkeyPatch, run_dir: Path, review_config: RCConfig
) -> None:
    from unittest.mock import MagicMock

    from researchclaw.pipeline import executor as rc_executor

    no_llm = MagicMock()
    no_llm.config.base_url = ""
    monkeypatch.setattr(rc_executor.LLMClient, "from_rc_config", lambda _c: no_llm)
    _cards_fixture(run_dir)
    (run_dir / "stage-06" / "cards").mkdir()
    _write(run_dir, 9, "exp_plan.yaml", "review_protocol: {}\n")

    result = rc_executor.execute_stage(
        Stage.RESULT_ANALYSIS, run_dir=run_dir, run_id="r", config=review_config,
        adapters=AdapterBundle(),
    )
    assert result.status == StageStatus.DONE, result.error
    assert (run_dir / "stage-14" / "evidence_table.json").exists()


def test_review_figures_skip_validation_plot_with_too_few_values(tmp_path: Path) -> None:
    from researchclaw.review.figures import make_review_figures
    from researchclaw.review.prisma import build_prisma_counts

    rows = [{"year": 2020, "approach_category": "x",
             "outcomes": [{"metric": "auc", "value": 0.9}]}]
    counts = build_prisma_counts({"total_candidates": 3}, {"candidates": 3, "shortlisted": 1}, rows, [])
    names = {p.name for p in make_review_figures(counts, rows, tmp_path)}
    assert names == {"fig_prisma_flow.png", "fig_studies_per_year.png", "fig_studies_by_approach.png"}


# ── Stages 16-20 writing and judging ──────────────────────────────────────


def test_review_overlay_replaces_writing_prompts() -> None:
    from researchclaw.prompts import PromptManager

    kw = dict(preamble="P", academic_style_guide="", topic_constraint="", feedback="",
              analysis="A", decision="D", venue_guidance="")
    research = PromptManager().for_stage("paper_outline", **kw)
    review = PromptManager(review_mode=True).for_stage("paper_outline", **kw)
    assert "catchy method name" in research.user
    assert "catchy method name" not in review.user
    assert "Review Methodology" in review.user
    pm = PromptManager(review_mode=True)
    assert "NO NEW METHOD" in pm.for_stage("paper_draft", preamble="", topic_constraint="",
                                           citation_instruction="", outline="",
                                           venue_guidance="").system
    assert "SEARCH AND SELECTION" in pm.for_stage("peer_review", topic="t", draft="d",
                                                  experiment_evidence="e").user
    assert "absence of new experiments" in pm.for_stage("quality_gate", quality_threshold="7",
                                                        revised="x").user


def test_review_draft_uses_review_record_and_structure(
    run_dir: Path, review_config: RCConfig
) -> None:
    from researchclaw.pipeline.stage_impls._paper_writing import _execute_paper_draft
    from researchclaw.prompts import PromptManager

    _write(run_dir, 16, "outline.md", "# Outline\n## Theme ML\n## Theme non-ML")
    _write(run_dir, 14, "prisma_counts.json", json.dumps({
        "identification": {"records_identified": 80, "by_source": {}, "other_sources": 0,
                           "duplicates_removed": 20},
        "screening": {"records_screened": 60, "records_excluded": 55, "exclusion_reasons": {}},
        "eligibility": {"reports_assessed": 5, "reports_excluded": 2, "exclusion_reasons": {}},
        "included": {"studies": 3},
    }))
    _write(run_dir, 14, "evidence_table.json", json.dumps({"studies": [
        {"cite_key": "cook2013", "title": "Prospective advisory", "year": 2013},
    ]}))
    _write(run_dir, 14, "evidence_table.md", "| Study |\n|---|\n| [cook2013] |")
    _write(run_dir, 14, "analysis.md", "# Evidence\n## Thematic synthesis\nML vs non-ML ...")
    _write(run_dir, 5, "shortlist.jsonl", json.dumps({"cite_key": "bg2019", "title": "Background"}))
    (run_dir / "stage-14" / "charts").mkdir()
    (run_dir / "stage-14" / "charts" / "fig_prisma_flow.png").write_bytes(b"png")

    sections = iter([
        "## Title\nSeizure forecasting: a critical review\n\n## Abstract\nx\n\n"
        "## Introduction\nx\n\n## Review Methodology\nx",
        "## Overview of Included Studies\nx\n\n## Machine-learning approaches\nx",
        "## Comparative Analysis\nx\n\n## Limitations of This Review\nx\n\n## Conclusion\nx",
    ])

    def respond(_user: str, _n: int) -> Any:
        return {}

    llm = _ScriptedLLM(respond)

    def chat(messages: list[dict[str, str]], **_kw: Any) -> Any:
        llm.calls.append(messages[-1]["content"])

        class _R:
            content = next(sections)
            finish_reason = "stop"
            truncated = False

        return _R()

    llm.chat = chat  # type: ignore[method-assign]
    stage_dir = run_dir / "stage-17"
    stage_dir.mkdir()
    result = _execute_paper_draft(
        stage_dir, run_dir, review_config, AdapterBundle(), llm=llm,
        prompts=PromptManager(review_mode=True),
    )

    assert result.status == StageStatus.DONE, result.error
    draft = (stage_dir / "paper_draft.md").read_text()
    assert "## Review Methodology" in draft and "## Limitations of This Review" in draft
    assert "## Method\n" not in draft and "## Experiments" not in draft
    first = llm.calls[0]
    assert "Records identified: 80" in first  # PRISMA counts from the record
    assert "[cook2013]" in first and "[bg2019]" in first
    assert first.index("[cook2013]") < first.index("[bg2019]")  # included studies first
    assert "fig_prisma_flow.png" in first
    assert "MethodName" not in first


# ── Stage 22 figure placement ─────────────────────────────────────────────


def test_insert_before_heading_is_line_anchored() -> None:
    from researchclaw.pipeline.stage_impls._review_publish import _insert_before_heading

    text = "## Results\nx\n\n## Conclusion\ny\n"
    out, ok = _insert_before_heading(text, "# Conclusion", "FIG\n")
    assert not ok and out == text  # "# Conclusion" must not match inside "## Conclusion"
    out, ok = _insert_before_heading(text, "## Conclusion", "FIG\n")
    assert ok and "FIG\n## Conclusion" in out


def test_insert_at_section_end() -> None:
    from researchclaw.pipeline.stage_impls._review_publish import _insert_at_section_end

    text = "## Review Methodology\nm\n### Search\ns\n## Overview of Included Studies\no\n"
    out, ok = _insert_at_section_end(text, "Review Methodology", "FIG")
    assert ok
    assert out.index("### Search") < out.index("FIG") < out.index("## Overview")
    assert _insert_at_section_end(text, "Missing", "FIG") == (text, False)


# ── End to end ────────────────────────────────────────────────────────────


def test_review_pipeline_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """All 23 stages in review mode with a scripted LLM and no network."""
    import re

    import researchclaw.literature.verify as rc_verify
    from researchclaw.literature.models import Author, Paper
    from researchclaw.llm import client as rc_client

    class _Resp:
        def __init__(self, content: str) -> None:
            self.content = content
            self.finish_reason = "stop"
            self.truncated = False
            self.model = "fake"
            self.prompt_tokens = self.completion_tokens = self.total_tokens = 0

    class FakeLLM:
        config = type("C", (), {"base_url": "http://fake", "api_key": "k", "primary_model": "fake"})()

        def chat(self, messages: list[dict[str, str]], *, json_mode: bool = False, **_kw: Any) -> _Resp:
            u = messages[-1]["content"]
            if "Candidates JSONL:" in u:
                return _Resp(json.dumps({"decisions": [
                    {"paper_id": r["paper_id"], "include": int(r["paper_id"].split("-")[1]) % 4 != 0,
                     "relevance_score": 0.9, "reason": "on topic"}
                    for r in _jsonl_rows(u, "Candidates JSONL:")]}))
            if "Papers JSONL:" in u:
                return _Resp(json.dumps({"cards": [
                    {"paper_id": r["paper_id"], "title": r.get("title"),
                     "approach_category": "deep learning" if i % 2 else "nonlinear dynamics",
                     "outcomes": [{"metric": "sensitivity", "value": 0.6 + 0.01 * i}]}
                    for i, r in enumerate(_jsonl_rows(u, "Papers JSONL:"))]}))
            if "Cards JSONL:" in u:
                return _Resp(json.dumps({"studies": [
                    {"card_id": c["card_id"], "include": c["card_id"] != "card-2",
                     "exclusion_reason": "detection only", "theme": c.get("approach_category"),
                     "approach_category": c.get("approach_category"),
                     "validation_level": "prospective" if i % 3 == 0 else "held-out",
                     "outcomes": c.get("outcomes", [])}
                    for i, c in enumerate(_jsonl_rows(u, "Cards JSONL:"))]}))
            if "Return JSON: {eligibility" in u:
                return _Resp(json.dumps({"themes": [{"name": "deep learning"},
                                                    {"name": "nonlinear dynamics"}]}))
            if "decision: 'proceed'|'expand_search'" in u:
                return _Resp(json.dumps({"decision": "proceed", "gaps": []}))
            if "score_1_to_10" in u:
                return _Resp(json.dumps({"score_1_to_10": 8, "verdict": "accept"}))
            if "Revise the review article" in u:
                return _Resp(u.split("Draft:\n", 1)[1])
            keys = re.findall(r"- \[([a-z]+\d{4}[a-z]*)\]", u)
            cite = f"[{keys[0]}]" if keys else ""
            if "Write the first sections of the review article" in u:
                return _Resp("## Title\nSeizure forecasting: a critical review\n\n## Abstract\nA.\n\n"
                             f"## Introduction\nForecasting {cite}.\n\n## Review Methodology\nSearch.")
            if "Write the next sections" in u:
                return _Resp(f"## Overview of Included Studies\nStudies {cite}.\n\n## Deep Learning\nX.")
            if "Write the final sections" in u:
                return _Resp("## Comparative Analysis\nY.\n\n## Limitations of This Review\nZ.\n\n"
                             "## Conclusion\nDone.")
            return _Resp("{}" if json_mode else "## Notes\nSeizure forecasting text.")

    def fake_search(queries: list[str], **kw: Any) -> list[Paper]:
        if kw.get("stats") is not None:
            kw["stats"].update({"records_identified": 40, "identified_by_source": {"openalex": 40},
                                "records_after_dedup": 24})
        return [Paper(paper_id=f"oa-{i}", title=f"Seizure forecasting study {i}", year=2000 + i,
                      abstract="Seizure forecasting from EEG; sensitivity 0.6, 0.61, 0.62, 0.63 or 0.64.",
                      authors=(Author(f"Author{i} Smith"),),
                      venue="Epilepsia", citation_count=10 + i, doi=f"10.1/{i}", source="openalex")
                for i in range(24)]

    def fake_verify(bib_text: str, **_kw: Any) -> Any:
        keys = re.findall(r"@\w+\{([^,]+),", bib_text)
        return rc_verify.VerificationReport(
            total=len(keys), verified=len(keys),
            results=[rc_verify.CitationResult(cite_key=k, title=k, status=rc_verify.VerifyStatus.VERIFIED,
                                              confidence=1.0, method="doi") for k in keys],
        )

    llm = FakeLLM()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rc_client.LLMClient, "from_rc_config", classmethod(lambda cls, c: llm))
    monkeypatch.setattr("researchclaw.literature.search.search_papers_multi_query", fake_search)
    monkeypatch.setattr(rc_verify, "verify_citations", fake_verify)
    monkeypatch.setattr("researchclaw.data.load_seminal_papers", lambda _t: [])
    data = _config_dict(tmp_path, paper_type="review")
    data["web_search"] = {"enabled": False}
    data["review"] = {"max_shortlist": 12, "card_batch_size": 5}
    cfg = RCConfig.from_dict(data, check_paths=False)
    run = tmp_path / "run"

    results = rc_runner.execute_pipeline(
        run_dir=run, run_id="e2e", config=cfg, adapters=AdapterBundle(), auto_approve_gates=True,
    )

    assert [r.status for r in results] == [StageStatus.DONE] * 23, [
        (r.stage.name, r.error) for r in results if r.status != StageStatus.DONE
    ]
    final = (run / "stage-22" / "paper_final.md").read_text()
    headings = re.findall(r"(?m)^#{1,2} (.+)$", final)
    assert "Review Methodology" in headings and "Conclusion" in headings
    assert not {"Method", "Experiments", "Results"} & set(headings)
    prisma = json.loads((run / "stage-14" / "prisma_counts.json").read_text())
    assert prisma["identification"]["duplicates_removed"] == 16
    assert prisma["screening"]["records_screened"] == 24
    assert prisma["included"]["studies"] == 11
    # each review figure sits at the end of its own section
    order = [final.index(s) for s in (
        "## Review Methodology", "fig_prisma_flow.png", "## Overview of Included Studies",
        "fig_studies_per_year.png", "## Comparative Analysis",
        "fig_performance_by_validation.png", "## Conclusion")]
    assert order == sorted(order)
    assert not (run / "stage-22" / "charts" / "framework_diagram_prompt.md").exists()
    sanitization = json.loads((run / "stage-22" / "review_number_sanitization.json").read_text())
    assert sanitization["mode"] == "review"


# ── Number grounding and paper-wide number check ──────────────────────────


def test_grounding_matches_source_text_forms() -> None:
    from researchclaw.review.evidence import is_grounded, source_numbers

    src = source_numbers("Sensitivity was 85%, AUC of 0.91. We studied 1,204 seizures.")
    assert is_grounded(0.85, src)  # fraction vs percent
    assert is_grounded(0.91, src)  # number at sentence end
    assert is_grounded(1204, src)  # thousands separator
    assert not is_grounded(0.93, src)
    assert not is_grounded(86, src)  # whole numbers must match exactly


PROSE_PAPER = """# Review
## Results
Of 120 records, 12 studies were included [cook2013; kuhl2018] (Figure 3, Section 4.1).
Cook et al. reported 65.5% sensitivity, while one model reached an AUC of 0.97 in 40 patients.
Features used 0.5-4 Hz bands with 95% CI reporting since 2015.
| Study | Sensitivity | FPR/h |
|---|---|---|
| cook2013 | 0.655 | 0.33 |
## References
1. Cook MJ. Lancet Neurol 2013;12:563-571. 0.99
"""


def test_paper_number_check_covers_prose_and_skips_noise() -> None:
    from researchclaw.review.evidence import check_paper_numbers

    known = {0.655, 120.0, 12.0}
    check = check_paper_numbers(PROSE_PAPER, known)
    unmatched = {(u["value"], u["where"]) for u in check.unmatched}
    # Years, figure/section numbers, citations, Hz bands, the CI level and
    # the References section are not checked.
    assert unmatched == {("0.97", "prose"), ("40", "prose"), ("0.33", "table")}
    assert check.matched == 4  # 120, 12, 65.5%, 0.655


def test_sanitize_paper_numbers_marks_unverified_values() -> None:
    from researchclaw.review.evidence import sanitize_paper_numbers

    out, report = sanitize_paper_numbers(PROSE_PAPER, {0.655, 120.0, 12.0})
    assert "an AUC of [value not verified] in [value not verified] patients" in out
    assert "| cook2013 | 0.655 | --- |" in out
    assert "65.5% sensitivity" in out and "2013;12:563-571. 0.99" in out
    assert report["numbers_replaced"] == 3 and report["numbers_kept"] == 4
    assert {r["value"] for r in report["replacements"]} == {"0.97", "40", "0.33"}


def test_review_known_values_include_counts_and_shares() -> None:
    from researchclaw.review.evidence import review_known_values

    rows = [{"cite_key": "a", "doi": "10.1016/j.x.2019.04", "card_id": "card-77",
             "outcomes": [{"metric": "auc", "value": 0.8}], "ungrounded_outcomes": [{"value": 0.99}]}]
    known = review_known_values(
        rows,
        {"identification": {"records_identified": 300}, "included": {"studies": 8}},
        {"n_studies": 8, "by_category": {"deep learning": 3}, "metrics": {}},
    )
    assert {0.8, 300.0, 8.0, 3.0, 37.5, 38} <= known  # 3/8 studies = 37.5%
    assert 5.0 in known  # the other 5 of 8 studies
    assert not {0.99, 77.0, 10.1016} & known  # rejected values and identifiers


def test_prisma_exclusion_reasons_are_shortened_and_merged() -> None:
    from researchclaw.review.figures import _reason_lines

    lines = _reason_lines({
        "No usable results, outcomes, or validation details available in the provided input.": 5,
        "No usable results; no abstract, outcomes, or validation details available.": 4,
        "not eligible (title/abstract)": 3,
        "Animal study only": 2, "Duplicate report": 1, "Conference abstract": 1,
    })
    assert lines.splitlines()[1:] == [
        "No usable results: 9", "not eligible (title/abstract): 3",
        "Animal study only: 2", "Duplicate report: 1", "other reasons: 1",
    ]


def test_citation_verify_keeps_included_studies_in_review_mode(
    monkeypatch: pytest.MonkeyPatch, run_dir: Path, review_config: RCConfig
) -> None:
    import researchclaw.literature.verify as rc_verify
    from researchclaw.pipeline.stage_impls import _review_publish as rp

    keys = ["lou2024mtlssu", "lemoine2026perse", "offtopic2020x"]
    bib = "\n".join(f"@article{{{k},\n  title = {{Paper {k}}},\n  year = {{2024}},\n}}" for k in keys)
    _write(run_dir, 22, "references.bib", bib)
    _write(run_dir, 22, "paper_final.md",
           "# Review\n\nPretraining [lou2024mtlssu; lemoine2026perse] and [offtopic2020x].\n")
    _write(run_dir, 14, "evidence_table.json", json.dumps({"studies": [
        {"cite_key": "lou2024mtlssu"}, {"cite_key": "lemoine2026perse"}]}))

    def fake_verify(bib_text: str, **_kw: Any) -> Any:
        return rc_verify.VerificationReport(
            total=3, verified=3,
            results=[rc_verify.CitationResult(cite_key=k, title=k, status=rc_verify.VerifyStatus.VERIFIED,
                                              confidence=1.0, method="doi") for k in keys],
        )

    monkeypatch.setattr(rc_verify, "verify_citations", fake_verify)
    monkeypatch.setattr(rp, "_check_citation_relevance", lambda *_a: {k: 0.1 for k in keys})
    stage_dir = run_dir / "stage-23"
    stage_dir.mkdir()

    rp._execute_citation_verify(stage_dir, run_dir, review_config, AdapterBundle(), llm=object())

    verified_bib = (stage_dir / "references_verified.bib").read_text()
    assert "lou2024mtlssu" in verified_bib and "lemoine2026perse" in verified_bib
    assert "offtopic2020x" not in verified_bib  # not an included study: filtered
    paper = (stage_dir / "paper_final_verified.md").read_text()
    assert "[lou2024mtlssu, lemoine2026perse]" in paper and "offtopic2020x" not in paper
