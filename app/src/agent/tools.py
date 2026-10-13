"""Explicit allowlist for actions the agent may invoke."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


class ToolExecutionDenied(PermissionError):
    """Raised when a tool is not approved or not registered."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    handler: Callable[[dict[str, Any]], str]
    requires_approval: bool = False


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, tool: ToolSpec) -> None:
        if not tool.name or not tool.name.strip():
            raise ValueError("Tool name cannot be empty.")
        if tool.name in self._tools:
            raise ValueError(f"Tool is already registered: {tool.name}")
        self._tools[tool.name] = tool

    def descriptions(self) -> tuple[tuple[str, str, bool], ...]:
        return tuple(
            (tool.name, tool.description, tool.requires_approval)
            for tool in self._tools.values()
        )

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        approve: Callable[[ToolSpec, dict[str, Any]], bool] | None = None,
    ) -> str:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolExecutionDenied(f"Tool is not registered: {name}")
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        if tool.requires_approval and (
            approve is None or not approve(tool, arguments)
        ):
            raise ToolExecutionDenied(f"Tool requires user approval: {name}")
        result = tool.handler(arguments)
        if not isinstance(result, str):
            raise TypeError(f"Tool must return text: {name}")
        return result
