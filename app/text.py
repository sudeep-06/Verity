"""Shared text tokenization helpers."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without single characters."""
    return [token for token in _TOKEN_RE.findall((text or "").lower()) if len(token) > 1]
