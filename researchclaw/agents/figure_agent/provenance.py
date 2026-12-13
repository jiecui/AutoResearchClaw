"""Data provenance check for generated chart scripts.

Every number a data chart plots must come from the experiment results. The
LLM writing a plotting script tends to fill gaps with plausible numbers, so
this module finds the numeric data literals in a script (list/tuple/dict
literals assigned to variables or passed to plotting calls) and reports the
ones that match no real result value.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Iterable
from typing import Any

from researchclaw.pipeline.verified_registry import VerifiedRegistry

# Variables that hold styling/layout numbers, not data.
_STYLE_NAME_RE = re.compile(
    r"colou?r|palette|cmap|style|marker|size|width|height|alpha|tick|lim|pos"
    r"|offset|pad|anchor|font|dpi|bbox|zorder|rotation|margin|space|line|edge"
    r"|hatch|angle|theta|^xy|loc|ratio|scale|aspect|shift|jitter|extent|rc_",
    re.IGNORECASE,
)

# Plotting calls whose positional arguments are data.
_PLOT_CALLS = {
    "bar", "barh", "plot", "scatter", "errorbar", "imshow", "pcolormesh",
    "pcolor", "violinplot", "boxplot", "pie", "fill_between", "hist",
    "heatmap", "stackplot", "step", "stem", "contour", "contourf",
    "barplot", "lineplot", "scatterplot", "violinplot",
}

# Values too generic to signal invented data (axis anchors, unit scale).
_TRIVIAL = {0.0, 1.0}

_CONTAINERS = (ast.List, ast.Tuple, ast.Set, ast.Dict)


def collect_real_values(*sources: Any) -> list[float]:
    """Flatten every finite number (not bool) found in nested dicts/lists."""
    values: list[float] = []

    def _walk(obj: Any, depth: int) -> None:
        if depth > 12:
            return
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            if math.isfinite(float(obj)):
                values.append(float(obj))
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v, depth + 1)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _walk(v, depth + 1)

    for src in sources:
        _walk(src, 0)
    return values


def _target_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        key = node.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value
        return _target_name(node.value)
    return ""


def _number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
        if isinstance(node.value, (int, float)):
            return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
    ):
        inner = _number(node.operand)
        if inner is not None:
            return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _container_numbers(node: ast.AST, inside: bool = False) -> list[float]:
    """Numbers inside list/tuple/set/dict-value literals under *node*.

    Keyword arguments of calls (e.g. ``dtype=``, ``figsize=``) are skipped.
    """
    num = _number(node)
    if num is not None:
        return [num] if inside else []
    found: list[float] = []
    if isinstance(node, ast.Dict):
        for v in node.values:
            found.extend(_container_numbers(v, True))
        return found
    if isinstance(node, _CONTAINERS):
        for elt in node.elts:  # type: ignore[attr-defined]
            found.extend(_container_numbers(elt, True))
        return found
    if isinstance(node, ast.Call):
        for arg in node.args:
            found.extend(_container_numbers(arg, inside))
        return found
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.keyword):
            continue
        found.extend(_container_numbers(child, inside))
    return found


def data_literals(script: str) -> list[float]:
    """Numeric data literals in a plotting script (empty if it can't parse)."""
    try:
        tree = ast.parse(script)
    except SyntaxError:
        return []
    found: list[float] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [_target_name(t) for t in targets]
            if any(n and _STYLE_NAME_RE.search(n) for n in names):
                continue
            if node.value is None:
                continue
            nums = _container_numbers(node.value)
            if len(nums) >= 2:
                found.extend(nums)
        elif isinstance(node, ast.Call):
            func = node.func
            fname = func.attr if isinstance(func, ast.Attribute) else (
                func.id if isinstance(func, ast.Name) else ""
            )
            if fname in _PLOT_CALLS:
                for arg in node.args:
                    if isinstance(arg, _CONTAINERS):
                        nums = _container_numbers(arg)
                        if len(nums) >= 2:
                            found.extend(nums)
    return found


def find_unverified_data_values(
    script: str,
    real_values: Iterable[float],
    *,
    tolerance: float = 0.01,
) -> list[float]:
    """Return the script's data literals that match no real result value."""
    registry = VerifiedRegistry()
    for v in real_values:
        registry.add_value(v, "experiment")
    unverified: list[float] = []
    for value in data_literals(script):
        if value in _TRIVIAL or registry.is_verified(value, tolerance=tolerance):
            continue
        if value not in unverified:
            unverified.append(value)
    return unverified
