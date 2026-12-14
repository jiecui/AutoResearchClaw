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
