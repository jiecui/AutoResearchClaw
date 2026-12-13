"""Local image agent — conceptual figures from a self-hosted image server.

Drop-in alternative to :class:`NanoBananaAgent` (Gemini) for figures the
Decision Agent routes to the ``image`` backend (architecture diagrams,
method flowcharts, pipeline overviews, concept illustrations). Local diffusion
models garble long prompts, so the LLM first condenses each figure description
into a short prompt with a few quoted labels. It talks to any server exposing the
OpenAI-compatible ``POST {base_url}/images/generations`` endpoint, e.g.
stable-diffusion.cpp's ``sd-server`` running Ideogram 4.6 dev.

Enable with ``experiment.figure_agent.image_backend: "local"``.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from researchclaw.agents.base import BaseAgent
from researchclaw.agents.figure_agent.nano_banana import NanoBananaAgent

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_IMAGE_BASE_URL = "http://127.0.0.1:1234/v1"
DEFAULT_LOCAL_IMAGE_SIZE = "1536x1024"

_SIZE_RE = re.compile(r"^\d{2,5}x\d{2,5}$")

# Local diffusion models garble text when the prompt is long or doesn't name
# the labels, so the LLM rewrites each figure description into a short prompt
# with a few explicitly quoted labels.
_PROMPT_REWRITE_SYSTEM = (
    "You write prompts for a text-to-image model that draws figures for "
    "scientific papers. The model renders text well only when every label is "
    "short and written out in single quotes. Given a figure description, "
    "reply with ONE prompt of at most 70 words and nothing else. The prompt "
    "must: name the diagram type and layout direction; list at most 6 boxes "
    "or elements in flow order, each with a label of 1-3 common words in "
    "single quotes, each label used exactly once; describe the connections "
    "as one simple flow with at most one branch (never list arrows one by "
    "one); ask for a white background, flat vector style, large sans-serif "
    "text, and a muted blue/gray/orange palette; and say there is no title "
    "and no other text."
)
_MAX_PROMPT_CHARS = 900


class LocalImageAgent(NanoBananaAgent):
    """Generates conceptual figures via a local OpenAI-compatible image API."""

    name = "local_image"
    backend_label = "local_image"

    def __init__(
        self,
        llm: Any,
        *,
        base_url: str = DEFAULT_LOCAL_IMAGE_BASE_URL,
        model: str = "",
        size: str = DEFAULT_LOCAL_IMAGE_SIZE,
        timeout_sec: int = 900,
        api_key: str = "",
        output_dir: str | Path | None = None,
    ) -> None:
        # Skip NanoBananaAgent.__init__: it probes the Gemini SDK and warns
        # about a missing Gemini key, neither of which applies here.
        BaseAgent.__init__(self, llm)
        self._base_url = (base_url or "").rstrip("/")
        self._model = model
        if not _SIZE_RE.match(size or ""):
            logger.warning(
                "Invalid local_image_size %r; using %s",
                size, DEFAULT_LOCAL_IMAGE_SIZE,
            )
            size = DEFAULT_LOCAL_IMAGE_SIZE
        self._size = size
        self._timeout_sec = timeout_sec
        self._api_key = api_key
        self._output_dir = Path(output_dir) if output_dir else None

    def _missing_config_error(self) -> str:
        if not self._base_url:
            return "No local image server URL configured (local_image_base_url)"
        return ""

    def _build_prompt(
        self,
        *,
        description: str,
        figure_type: str,
        section: str,
        topic: str,
    ) -> str:
        figure_kind = figure_type.replace("_", " ")
        if self._llm is not None:
            try:
                rewritten = self._chat(
                    _PROMPT_REWRITE_SYSTEM,
                    f"Paper topic: {topic}\nFigure type: {figure_kind}\n"
                    f"Figure description: {description}",
                    max_tokens=1024,
                    temperature=0.3,
                )
                rewritten = (rewritten or "").split("</think>")[-1].strip().strip('"')
                if rewritten:
                    return rewritten[:_MAX_PROMPT_CHARS]
            except Exception as e:  # noqa: BLE001 - optional step, fall back
                logger.warning("Prompt rewrite failed, using template: %s", e)
        return (
            f"A clean flat-vector scientific {figure_kind} on a white "
            f"background illustrating: {description[:400]}. Few boxes with "
            "very short sans-serif labels, simple arrows, muted blue and gray "
            "palette, no title, no paragraphs of text."
        )

    def _generate_image(self, prompt: str, output_path: Path) -> bool:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n": 1,
            "size": self._size,
            "output_format": "png",
        }
        if self._model:
            payload["model"] = self._model

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(
            f"{self._base_url}/images/generations",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self._timeout_sec) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:500]
            logger.warning("Local image server error %d: %s", e.code, body)
            return False
        except (urllib.error.URLError, OSError, ValueError) as e:
            logger.warning(
                "Local image server at %s unavailable: %s", self._base_url, e,
            )
            return False

        items = result.get("data") if isinstance(result, dict) else None
        if not items:
            logger.warning("Local image server returned no images")
            return False

        image_bytes = self._decode_item(items[0])
        if not image_bytes:
            logger.warning("Local image server returned no image data")
            return False

        output_path.write_bytes(image_bytes)
        return True

    def _decode_item(self, item: dict[str, Any]) -> bytes:
        b64 = item.get("b64_json")
        if b64:
            return base64.b64decode(b64)
        url = item.get("url") or ""
        if url.startswith("data:"):
            return base64.b64decode(url.split(",", 1)[-1])
        if url.startswith(("http://", "https://")):
            try:
                with urllib.request.urlopen(url, timeout=self._timeout_sec) as resp:
                    return resp.read()
            except (urllib.error.URLError, OSError) as e:
                logger.warning("Failed to download generated image: %s", e)
        return b""
