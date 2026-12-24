"""Disk cache for model responses: one JSON file per call, named by a hash of the request.

Prompts and API keys are not written, but model answers are stored as plain text, so the
.evalbar/ folder ignores itself in git.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

DEFAULT_DIRECTORY = Path(".evalbar") / "cache"

# Arguments that change how a request is sent, not what the model is asked.
_NOT_IN_KEY = {"api_key", "timeout", "request_timeout", "max_retries", "num_retries", "mock_delay"}


class ResponseCache:
    def __init__(self, directory: str | Path = DEFAULT_DIRECTORY) -> None:
        self.directory = Path(directory)

    def key(self, request: dict[str, Any], occurrence: int = 1, repeat: int = 1) -> str:
        """Hash the request. Identical requests keep separate answers for each `occurrence` in a case
        and each `repeat` of the case.

        Raises TypeError for a request that has no stable JSON form.
        """
        asked = {name: value for name, value in request.items() if name not in _NOT_IN_KEY}
        text = json.dumps([asked, occurrence, repeat], sort_keys=True, default=_stable_json)
        return hashlib.sha256(text.encode()).hexdigest()

    def get(self, key: str) -> tuple[Any, float | None] | None:
        """The stored response and its original cost, or None. An unreadable file counts as a miss."""
        from litellm import ModelResponse  # llm.py must pin LiteLLM's price table before the first import

        try:
            stored = json.loads(self._path(key).read_text(encoding="utf-8"))
            return ModelResponse(**stored["response"]), stored["cost_usd"]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def put(self, key: str, response: Any, cost_usd: float | None) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        ignore = self.directory.parent / ".gitignore"
        if self.directory.parent.name == ".evalbar" and not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")
        # Write aside, then rename: a parallel worker or an interrupted run never sees half a file.
        partial = self.directory / f"{key}.{uuid.uuid4().hex}.tmp"
        partial.write_text(json.dumps({"cost_usd": cost_usd, "response": response.model_dump(mode="json")}),
                           encoding="utf-8")
        os.replace(partial, self._path(key))

    def clear(self) -> int:
        """Delete the cached responses, and nothing else, and return how many there were."""
        responses = list(self.directory.glob("*.json"))
        for path in [*responses, *self.directory.glob("*.tmp")]:
            path.unlink(missing_ok=True)
        return len(responses)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"


def _stable_json(value: Any) -> Any:
    """JSON form of request values json.dumps does not know: Pydantic models, as classes or instances."""
    if isinstance(value, type) and hasattr(value, "model_json_schema"):
        return value.model_json_schema()
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    # repr() would do for some types, but can hide a change or differ between runs.
    raise TypeError(f"{type(value).__name__} has no stable JSON form")
