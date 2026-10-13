"""Route a small set of deterministic intents to explicitly enabled tools."""

from __future__ import annotations

import re
from collections.abc import Collection

from .runtime import ToolCall


_TIME_PATTERNS = (
    re.compile(r"\bwhat\s+time\s+is\s+it\b", re.IGNORECASE),
    re.compile(r"\bcurrent\s+time\b", re.IGNORECASE),
    re.compile(r"\btime\s+now\b", re.IGNORECASE),
    re.compile(r"\b(?:abhi\s+)?kitne\s+baje\b", re.IGNORECASE),
    re.compile(r"\b(?:samay|time)\s+(?:kya\s+)?batao\b", re.IGNORECASE),
    re.compile(r"\b(?:abhi\s+)?time\s+kya\s+hai\b", re.IGNORECASE),
)
_WAKE_WORD_PREFIX = re.compile(
    r"^\s*(?:(?:hey|ok)\s+)?(?:jarvis|ultron|prajapatt)\b[\s,:-]*",
    re.IGNORECASE,
)
_EXPRESSION_PATTERN = re.compile(r"[0-9\s()+\-*/%.]+")
_CALCULATION_PREFIX = re.compile(
    r"^\s*(?:please\s+)?(?:calculate|compute|evaluate|solve|what\s+is|what's|"
    r"kitna\s+hai|jodo|guna\s+karo)\s*:?\s*",
    re.IGNORECASE,
)
_ARITHMETIC_OPERATORS = re.compile(r"[+\-*/%]")


def _extract_expression(prompt: str) -> str | None:
    candidate = _CALCULATION_PREFIX.sub("", prompt, count=1)
    candidate = candidate.strip().rstrip("?").strip()
    if not candidate or not _EXPRESSION_PATTERN.fullmatch(candidate):
        return None
    if not _ARITHMETIC_OPERATORS.search(candidate):
        return None
    return candidate


def route_intent(prompt: str, available_tools: Collection[str]) -> ToolCall | None:
    """Return a tool call only for a recognized intent and registered tool."""
    if not prompt or not prompt.strip():
        return None

    command = _WAKE_WORD_PREFIX.sub("", prompt, count=1).strip()
    if not command:
        return None

    if "current_time" in available_tools and any(
        pattern.search(command) for pattern in _TIME_PATTERNS
    ):
        return ToolCall(name="current_time", arguments={})

    if "calculator" in available_tools:
        expression = _extract_expression(command)
        if expression is not None:
            return ToolCall(
                name="calculator",
                arguments={"expression": expression},
            )

    return None
