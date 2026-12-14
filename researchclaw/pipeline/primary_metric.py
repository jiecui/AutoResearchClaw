"""Fill in the configured primary metric from metrics a run actually reported.

The pipeline scores each experiment run by ``experiment.metric_key`` (by
default ``primary_metric``). Generated code often reports its real results
under its own names instead (e.g. ``rf_leave_one_patient_out/mean_auroc``) and
never prints that key, so no run counts as successful and no best iteration
can be chosen.

When a finished run lacks the key, :func:`resolve_primary_metric` works out
which reported metrics measure the plan's primary metric and adds
``metrics[metric_key]`` as a copy of one of those real values (the best
method's). It never creates a new number. Key choice, in order:

1. the mapping saved earlier in this run (keeps iterations comparable);
2. an LLM pick from the reported key *names* (validated in code);
3. a name match against the plan's primary-metric name.

The chosen mapping is logged to ``primary_metric_map.json`` in the run dir.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MAP_FILE = "primary_metric_map.json"
_MAX_LLM_KEYS = 200

# Keys holding spread, intervals, per-unit breakdowns or bookkeeping, never a
# headline value.
_NON_HEADLINE_TOKENS = {
    "std", "stdev", "sd", "sem", "var", "variance", "ci", "lower", "upper",
    "per", "seed", "fold", "count", "elapsed", "runtime", "seconds",
    "duration", "steps", "epoch", "epochs", "iteration", "iterations",
}

# Equivalent spellings: a plan token matches a key if any alias appears in it.
_ALIASES: dict[str, tuple[str, ...]] = {
    "lopo": ("lopo", "leave_one_patient_out", "loso", "leave_one_subject_out", "lpo"),
    "auroc": ("auroc", "auc", "roc_auc", "auc_roc"),
    "auprc": ("auprc", "pr_auc", "average_precision", "ap"),
    "acc": ("acc", "accuracy"),
    "accuracy": ("acc", "accuracy"),
    "f1": ("f1", "f1_score"),
    "sens": ("sens", "sensitivity", "recall", "tpr"),
    "sensitivity": ("sens", "sensitivity", "recall", "tpr"),
    "spec": ("spec", "specificity", "tnr"),
    "specificity": ("spec", "specificity", "tnr"),
}


def has_metric(metrics: dict[str, Any], metric_key: str) -> bool:
    """True if *metrics* already reports *metric_key* (exact or ``cond/key``)."""
    return any(
        (k == metric_key or k.endswith(f"/{metric_key}")) and _as_float(v) is not None
        for k, v in metrics.items()
    )


def resolve_primary_metric(
    metrics: dict[str, Any],
    *,
    metric_key: str,
    metric_direction: str,
    exp_plan: str = "",
    run_dir: Path | None = None,
    llm: Any = None,
) -> dict[str, Any] | None:
    """Add ``metrics[metric_key]`` from the run's own metrics if it's missing.

    Mutates *metrics* in place. Returns a description of what was done
    (``value``, ``source_key``, ``keys``, ``method``), or ``None`` when the
    key was already present or nothing suitable was found. Never raises.
    """
    try:
        if not metric_key or not metrics or has_metric(metrics, metric_key):
            return None
        candidates = {
            k: v for k, v in ((k, _as_float(v)) for k, v in metrics.items())
            if v is not None
        }
        if not candidates:
            return None

        plan_metric = _plan_primary_metric(exp_plan)
        keys, method = _cached_keys(run_dir, metric_key, candidates)
        if not keys and llm is not None:
            keys = _llm_keys(llm, plan_metric, metric_key, metric_direction, candidates)
            method = "llm"
        if not keys:
            keys = _name_match_keys(plan_metric.get("name", ""), candidates)
            method = "name_match"
        if not keys:
            logger.info(
                "Primary metric %r not reported and no reported metric matched "
                "the plan's primary metric", metric_key,
            )
            return None

        maximize = (metric_direction or "maximize").lower() != "minimize"
        source_key = (max if maximize else min)(keys, key=lambda k: candidates[k])
        value = candidates[source_key]
        metrics[metric_key] = value
        info = {
            "metric_key": metric_key,
            "value": value,
            "source_key": source_key,
            "keys": keys,
            "method": method,
            "plan_metric": plan_metric.get("name", ""),
        }
        _save_map(run_dir, info)
        logger.info(
            "Primary metric %r not reported; using %s = %s (best of %d %s-selected key(s))",
            metric_key, source_key, value, len(keys), method,
        )
        return info
    except Exception:  # noqa: BLE001 — optional step, must not break a run
        logger.warning("Primary metric resolution failed", exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _plan_primary_metric(exp_plan: str) -> dict[str, str]:
    """``{"name", "description"}`` of the plan's primary metric, if declared."""
    if not exp_plan.strip():
        return {}
    try:
        import yaml

        data = yaml.safe_load(exp_plan)
    except Exception:  # noqa: BLE001
        data = None
    if isinstance(data, dict):
        for container in (data.get("metrics"), data):
            if not isinstance(container, dict):
                continue
            pm = container.get("primary_metric")
            if isinstance(pm, dict):
                return {
                    "name": str(pm.get("name", "")),
                    "description": " ".join(str(pm.get("description", "")).split()),
                }
            if isinstance(pm, str) and pm.strip():
                return {"name": pm.strip(), "description": ""}
    m = re.search(r"primary_metric:\s*\n(?:\s+.*\n){0,8}?\s+name:\s*(\S+)", exp_plan)
    return {"name": m.group(1).strip("'\""), "description": ""} if m else {}


def _cached_keys(
    run_dir: Path | None, metric_key: str, candidates: dict[str, float],
) -> tuple[list[str], str]:
    if run_dir is None:
        return [], ""
    path = Path(run_dir) / MAP_FILE
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], ""
    if not isinstance(saved, dict) or saved.get("metric_key") != metric_key:
        return [], ""
    saved_keys = [k for k in saved.get("keys", []) if isinstance(k, str)]
    keys = [k for k in saved_keys if k in candidates]
    if not keys:
        return [], ""
    # A method added in a later iteration reports the same statistic under the
    # same protocol, so its key ends like the saved ones
    # ("<method>_leave_one_patient_out/mean_auroc").
    suffix = os.path.commonprefix([k[::-1] for k in saved_keys])[::-1]
    if len(saved_keys) >= 2 and len(suffix) >= 8:
        for key in sorted(candidates):
            if key.endswith(suffix) and key not in keys and not _is_breakdown(key):
                keys.append(key)
    return keys, "cache"


def _save_map(run_dir: Path | None, info: dict[str, Any]) -> None:
    if run_dir is None:
        return
    try:
        path = Path(run_dir) / MAP_FILE
        record = dict(info)
        if info["method"] == "cache":
            try:
                prev = json.loads(path.read_text(encoding="utf-8"))
                record["method"] = prev.get("method", "cache")
                record["keys"] = list(dict.fromkeys(prev.get("keys", []) + info["keys"]))
            except (OSError, ValueError):
                pass
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    except OSError:
        logger.debug("Could not write %s", MAP_FILE, exc_info=True)


def _llm_keys(
    llm: Any,
    plan_metric: dict[str, str],
    metric_key: str,
    metric_direction: str,
    candidates: dict[str, float],
) -> list[str]:
    names = sorted(candidates)[:_MAX_LLM_KEYS]
    if plan_metric:
        target = (
            f"Name: {plan_metric.get('name', '')}\n"
            f"Definition: {plan_metric.get('description', '') or '(none)'}"
        )
    else:
        target = f"The experiment's headline metric ('{metric_key}'), direction={metric_direction}."
    prompt = (
        "An experiment finished but did not print its primary metric. Below are "
        "the metric names it did report (values hidden).\n\n"
        f"Primary metric to find:\n{target}\n\n"
        "Reported metric names:\n" + "\n".join(f"- {n}" for n in names) + "\n\n"
        "Select every reported name that IS this primary metric, one per "
        "method/condition (e.g. the same statistic for each compared method). "
        "Match the exact statistic and evaluation protocol in the definition: "
        "exclude spreads (std, CI bounds), per-patient/per-fold/per-seed "
        "breakdowns, other metrics, and other evaluation protocols (e.g. random "
        "splits when the definition says leave-one-patient-out). If none match, "
        "return an empty list.\n\n"
        'Answer with JSON only: {"keys": ["<name>", ...]}'
    )
    try:
        resp = llm.chat(
            [{"role": "user", "content": prompt}],
            system="You map experiment output names to a metric definition. Answer with JSON only.",
            max_tokens=1024,
        )
        text = getattr(resp, "content", resp) or ""
    except Exception:  # noqa: BLE001
        logger.warning("Primary metric LLM selection failed", exc_info=True)
        return []
    text = str(text).split("</think>")[-1]
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else {}
    except ValueError:
        data = {}
    picked = data.get("keys", []) if isinstance(data, dict) else []
    keys = [k for k in picked if isinstance(k, str) and k in candidates]
    dropped = [k for k in picked if k not in keys]
    if dropped:
        logger.info("Primary metric LLM picked unknown keys (ignored): %s", dropped[:5])
    return list(dict.fromkeys(keys))


def _norm(name: str) -> str:
    return "_" + "_".join(t for t in re.split(r"[^a-z0-9]+", name.lower()) if t) + "_"


def _is_breakdown(key: str) -> bool:
    """Spread, interval, per-unit or bookkeeping key (never a headline value)."""
    return bool(set(_norm(key).strip("_").split("_")) & _NON_HEADLINE_TOKENS)


def _name_match_keys(plan_name: str, candidates: dict[str, float]) -> list[str]:
    """Keys matching most tokens of the plan's metric name (at least two)."""
    tokens = [t for t in re.split(r"[^a-z0-9]+", plan_name.lower()) if t]
    if not tokens:
        return []
    groups = [_ALIASES.get(t, (t,)) for t in tokens]
    scored: dict[str, int] = {}
    for key in candidates:
        if _is_breakdown(key):
            continue
        norm = _norm(key)
        score = sum(any(f"_{a}_" in norm for a in group) for group in groups)
        if score >= min(2, len(groups)):
            scored[key] = score
    if not scored:
        return []
    top = max(scored.values())
    return sorted(k for k, s in scored.items() if s == top)
