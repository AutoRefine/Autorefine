"""Shared decoding of a text model's JSON response."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)


def parse_json_object(response: str, label: str) -> Mapping[str, Any]:
    """Decode one JSON object, tolerating a surrounding markdown fence.

    Both text-model callers share this so that the same model habit cannot be
    accepted in one place and rejected in the other.
    """

    normalized = response.strip()
    fenced = _FENCE.fullmatch(normalized)
    if fenced:
        normalized = fenced.group(1)
    try:
        value = json.loads(normalized)
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} response is not valid JSON") from error
    if not isinstance(value, dict):
        raise TypeError(f"{label} response must be a JSON object")
    return value
