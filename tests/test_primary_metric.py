"""Tests for researchclaw.pipeline.primary_metric."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from researchclaw.pipeline.primary_metric import MAP_FILE, resolve_primary_metric

PLAN = """
metrics:
  primary_metric:
    name: mean_lopo_auroc
    description: Mean AUROC across leave-one-patient-out folds for each method.
    direction: maximize
"""

REAL = {
    "rf_random_split/mean_auroc": 0.994,
    "rf_leave_one_patient_out/mean_auroc": 0.591,
    "rf_leave_one_patient_out/std_auroc": 0.015,
    "rf_leave_one_patient_out/per_patient_auroc/chb01": 0.62,
    "lr_leave_one_patient_out/mean_auroc": 0.460,
    "lr_leave_one_patient_out/ci_upper": 0.65,
}


class _LLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def chat(self, messages: list[dict[str, str]], **kwargs: Any):
        self.prompts.append(messages[-1]["content"])
        return type("R", (), {"content": self.reply})()


def _resolve(metrics: dict, run_dir: Path | None = None, llm: Any = None,
             direction: str = "maximize", plan: str = PLAN):
    return resolve_primary_metric(
        metrics, metric_key="primary_metric", metric_direction=direction,
        exp_plan=plan, run_dir=run_dir, llm=llm,
    )


def test_present_key_is_left_alone() -> None:
    m = {"rf/primary_metric": 0.7, "rf/auroc": 0.9}
    assert _resolve(m) is None
    assert m == {"rf/primary_metric": 0.7, "rf/auroc": 0.9}


def test_llm_choice_gives_best_method_value(tmp_path: Path) -> None:
    llm = _LLM(json.dumps({"keys": [
        "rf_leave_one_patient_out/mean_auroc", "lr_leave_one_patient_out/mean_auroc",
    ]}))
    m = dict(REAL)

    info = _resolve(m, run_dir=tmp_path, llm=llm)

    assert m["primary_metric"] == 0.591
    assert info["source_key"] == "rf_leave_one_patient_out/mean_auroc"
    assert info["method"] == "llm"
    assert "0.591" not in llm.prompts[0]  # names only, no values
    saved = json.loads((tmp_path / MAP_FILE).read_text())
    assert saved["keys"] == info["keys"]


def test_minimize_takes_smallest_value() -> None:
    llm = _LLM(json.dumps({"keys": ["a/loss", "b/loss"]}))
    m = {"a/loss": 0.3, "b/loss": 0.2}
    _resolve(m, llm=llm, direction="minimize", plan="")
    assert m["primary_metric"] == 0.2


def test_unknown_llm_keys_fall_back_to_name_match() -> None:
    llm = _LLM(json.dumps({"keys": ["made_up/auroc"]}))
    m = dict(REAL)

    info = _resolve(m, llm=llm)

    # Random-split, std, CI and per-patient keys are not headline LOPO AUROCs.
    assert info["method"] == "name_match"
    assert sorted(info["keys"]) == [
        "lr_leave_one_patient_out/mean_auroc", "rf_leave_one_patient_out/mean_auroc",
    ]
    assert m["primary_metric"] == 0.591


def test_saved_mapping_is_reused(tmp_path: Path) -> None:
    (tmp_path / MAP_FILE).write_text(json.dumps({
        "metric_key": "primary_metric", "method": "llm",
        "keys": ["lr_leave_one_patient_out/mean_auroc"],
    }))
    llm = _LLM(json.dumps({"keys": ["rf_leave_one_patient_out/mean_auroc"]}))
    m = dict(REAL)

    info = _resolve(m, run_dir=tmp_path, llm=llm)

    assert info["method"] == "cache"
    assert m["primary_metric"] == 0.460
    assert llm.prompts == []


def test_nothing_matching_leaves_metrics_unchanged() -> None:
    m = {"runtime_sec": 12.0, "n_windows": 3000}
    assert _resolve(m, llm=_LLM('{"keys": []}')) is None
    assert "primary_metric" not in m


def test_saved_mapping_extends_to_new_method_with_same_statistic(tmp_path: Path) -> None:
    (tmp_path / MAP_FILE).write_text(json.dumps({
        "metric_key": "primary_metric", "method": "llm",
        "keys": ["rf_leave_one_patient_out/mean_auroc", "lr_leave_one_patient_out/mean_auroc"],
    }))
    m = dict(REAL, **{
        "csd_leave_one_patient_out/mean_auroc": 0.72,
        "csd_leave_one_patient_out/std_auroc": 0.01,
        "csd_random_split/mean_auroc": 0.99,
    })

    info = _resolve(m, run_dir=tmp_path)

    assert info["method"] == "cache"
    assert m["primary_metric"] == 0.72
    assert info["source_key"] == "csd_leave_one_patient_out/mean_auroc"
    saved = json.loads((tmp_path / MAP_FILE).read_text())
    assert "csd_leave_one_patient_out/mean_auroc" in saved["keys"]
