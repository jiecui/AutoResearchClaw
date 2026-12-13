"""Graphviz diagram agent — structured figures from LLM-written DOT code.

Diffusion image models garble labels and duplicate boxes in branching
diagrams. For graph-like figures (architecture diagrams, pipelines, method
flowcharts) this agent has the LLM write Graphviz DOT source and renders it
with the ``dot`` binary, so every label is exact and the layout is computed.

Enable with ``experiment.figure_agent.diagram_backend: "graphviz"``. Requires
Graphviz (``dot``) on PATH or at ``graphviz_dot_path``; when it is missing,
the orchestrator sends these figures to the image backend instead.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from researchclaw.agents.base import AgentStepResult, BaseAgent
from researchclaw.utils.sanitize import sanitize_figure_id

logger = logging.getLogger(__name__)

DEFAULT_DIAGRAM_FIGURE_TYPES = (
    "architecture_diagram",
    "system_diagram",
    "pipeline_overview",
    "method_flowchart",
)

_DOT_SYSTEM_PROMPT = """\
You write Graphviz DOT code for figures in scientific papers.
Return ONLY one ```dot code block containing a single `digraph`.

Style rules:
- graph [rankdir=LR, fontname="Helvetica", nodesep=0.4, ranksep=0.5, bgcolor="white"];
  use rankdir=TB only if the flow is naturally vertical.
- node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12,
  color="#4a5a6a", fillcolor="#e8eef5"]; edge [color="#4a5a6a", arrowsize=0.7, fontname="Helvetica", fontsize=10].
- Highlight the key/novel component with fillcolor="#f6c89f"; use
  shape=cylinder for data stores and shape=diamond for decisions.
- Use `subgraph cluster_*` with a short label and style="rounded,dashed" to
  group related components.
- Labels: 1-4 words each, no sentences; use \\n for a line break.
  Edge labels only when they add information.
- Show every component and connection from the description exactly once.
- No title, no legend, no comments, no image/shapefile/URL attributes.
"""

# Attributes that make Graphviz read or reference external files.
_UNSAFE_ATTR_RE = re.compile(
    r"\b(image|imagepath|shapefile|fontpath|fontnames|stylesheet)\s*=",
    re.IGNORECASE,
)
_CODE_BLOCK_RE = re.compile(r"```(?:dot|graphviz|gv)?\s*\n(.*?)```", re.DOTALL)


class GraphvizDiagramAgent(BaseAgent):
    """Generates graph-structured figures via LLM-written Graphviz DOT."""

    name = "graphviz_diagram"
    backend_label = "graphviz"

    def __init__(
        self,
        llm: Any,
        *,
        dot_path: str = "dot",
        timeout_sec: int = 60,
        dpi: int = 300,
        max_attempts: int = 2,
        vector_pdf: bool = False,
    ) -> None:
        super().__init__(llm)
        self._dot = shutil.which(dot_path or "dot") or ""
        self._timeout_sec = timeout_sec
        self._dpi = dpi
        self._max_attempts = max(1, max_attempts)
        self._vector_pdf = vector_pdf

    @property
    def available(self) -> bool:
        return bool(self._dot)

    def execute(self, context: dict[str, Any]) -> AgentStepResult:
        """Render ``context["image_figures"]`` as Graphviz diagrams.

        Returns the same ``generated``/``count`` structure as the image agents
        so the orchestrator and integrator can treat results uniformly.
        """
        figures = context.get("image_figures", [])
        topic = context.get("topic", "")
        output_dir = Path(context.get("output_dir", "charts"))
        output_dir.mkdir(parents=True, exist_ok=True)

        if not figures:
            return self._make_result(True, data={"generated": [], "count": 0})
        if not self.available:
            return self._make_result(
                False,
                error="Graphviz 'dot' executable not found",
                data={"generated": [], "count": 0},
            )

        generated: list[dict[str, Any]] = []
        for i, fig in enumerate(figures):
            figure_id = sanitize_figure_id(fig.get("figure_id", f"diagram_{i + 1}"))
            description = fig.get("description", "")
            entry: dict[str, Any] = {
                "figure_id": figure_id,
                "figure_type": fig.get("figure_type", "architecture_diagram"),
                "section": fig.get("section", "Method"),
                "description": description,
                "backend": self.backend_label,
            }
            try:
                out_path, dot_src = self._generate(
                    figure_id=figure_id,
                    description=description,
                    figure_type=entry["figure_type"],
                    topic=topic,
                    output_dir=output_dir,
                )
            except Exception as e:  # noqa: BLE001 - optional backend
                logger.warning("Graphviz diagram %s failed: %s", figure_id, e)
                out_path, dot_src = None, ""

            if out_path is None:
                entry.update(success=False, error="Graphviz rendering failed")
            else:
                entry.update(
                    success=True,
                    output_path=str(out_path),
                    path=str(out_path),
                    source_path=str(out_path.with_suffix(".dot")),
                    title=description[:80] if description else f"Figure {figure_id}",
                    caption=description,
                    prompt=dot_src,
                )
                pdf_path = out_path.with_suffix(".pdf")
                if pdf_path.exists():
                    entry["pdf_path"] = str(pdf_path)
            generated.append(entry)

        count = sum(1 for g in generated if g.get("success"))
        return self._make_result(
            success=count > 0,
            data={"generated": generated, "count": count,
                  "total_attempted": len(figures)},
        )

    def _generate(
        self,
        *,
        figure_id: str,
        description: str,
        figure_type: str,
        topic: str,
        output_dir: Path,
    ) -> tuple[Path | None, str]:
        user = (
            f"Paper topic: {topic}\n"
            f"Figure type: {figure_type.replace('_', ' ')}\n"
            f"Figure description: {description}"
        )
        error = ""
        dot_src = ""
        for _ in range(self._max_attempts):
            prompt = user
            if error:
                prompt += (
                    f"\n\nYour previous DOT code failed:\n```dot\n{dot_src}\n```\n"
                    f"Error: {error}\nReturn corrected DOT code."
                )
            dot_src = self._extract_dot(
                self._chat(_DOT_SYSTEM_PROMPT, prompt, max_tokens=4096, temperature=0.2)
            )
            if not dot_src:
                error = "no digraph found in the response"
                continue
            if _UNSAFE_ATTR_RE.search(dot_src):
                error = "file-referencing attributes (image, shapefile, ...) are not allowed"
                continue
            out_path = output_dir / f"{figure_id}.png"
            error = self._render(dot_src, out_path)
            if not error:
                out_path.with_suffix(".dot").write_text(dot_src, encoding="utf-8")
                if self._vector_pdf:
                    pdf_error = self._render(dot_src, out_path.with_suffix(".pdf"), "pdf")
                    if pdf_error:
                        logger.warning("Graphviz PDF for %s skipped: %s", figure_id, pdf_error)
                return out_path, dot_src
            logger.info("Graphviz render error for %s: %s", figure_id, error)
        return None, dot_src

    @staticmethod
    def _extract_dot(text: str) -> str:
        text = (text or "").split("</think>")[-1]
        match = _CODE_BLOCK_RE.search(text)
        candidate = match.group(1) if match else text
        start = candidate.find("digraph")
        end = candidate.rfind("}")
        if start < 0 or end <= start:
            return ""
        return candidate[start:end + 1].strip()

    def _render(self, dot_src: str, out_path: Path, fmt: str = "png") -> str:
        """Render DOT to *fmt*; return '' on success or an error message."""
        # dot runs in a temp cwd, so a relative path would resolve against it.
        out_path = out_path.resolve()
        args = [self._dot, f"-T{fmt}", "-o", str(out_path)]
        if fmt == "png":
            args.insert(2, f"-Gdpi={self._dpi}")
        with tempfile.TemporaryDirectory() as tmp:
            # SERVER_NAME + GV_FILE_PATH confine any file access to an empty dir.
            env = {**os.environ, "SERVER_NAME": "researchclaw", "GV_FILE_PATH": tmp}
            try:
                proc = subprocess.run(
                    args,
                    input=dot_src.encode("utf-8"),
                    capture_output=True,
                    timeout=self._timeout_sec,
                    cwd=tmp,
                    env=env,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return f"dot timed out after {self._timeout_sec}s"
            except OSError as e:
                return f"could not run dot: {e}"
        if proc.returncode != 0 or not out_path.exists():
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            return stderr[:500] or f"dot exited with code {proc.returncode}"
        return ""
