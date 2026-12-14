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
