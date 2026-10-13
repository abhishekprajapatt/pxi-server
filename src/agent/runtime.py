"""Bounded cognitive loop for a model-backed, memory-enabled assistant."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

from .memory import MemoryEntry, MemoryStore
from .tools import ToolRegistry, ToolSpec


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Decision:
    reply: str | None = None
    tool_call: ToolCall | None = None

    def __post_init__(self) -> None:
        has_reply = self.reply is not None
        has_tool_call = self.tool_call is not None
        if has_reply == has_tool_call:
            raise ValueError("A decision must contain either a reply or one tool call.")
        if has_reply and not self.reply.strip():
            raise ValueError("Assistant replies cannot be empty.")


@dataclass(frozen=True)
class AgentReply:
    text: str
    tool_calls: int
    memories_used: int


@dataclass(frozen=True)
class ConversationMessage:
    role: str
    content: str
    name: str | None = None
    images: tuple[str, ...] = ()


class Reasoner(Protocol):
    def decide(
        self,
        prompt: str,
        conversation: Sequence[ConversationMessage],
        memories: Sequence[MemoryEntry],
        tools: Sequence[tuple[str, str, bool]],
    ) -> Decision: ...


class CognitiveRuntime:
    """Coordinate reasoning, personal memory, and explicitly allowed tools."""

    def __init__(
        self,
        reasoner: Reasoner,
        memory: MemoryStore,
        tools: ToolRegistry,
        *,
        max_tool_calls: int = 4,
        memory_limit: int = 5,
        approve_tool: Callable[[ToolSpec, dict[str, Any]], bool] | None = None,
    ) -> None:
        if max_tool_calls < 0:
            raise ValueError("Maximum tool calls cannot be negative.")
        if memory_limit < 1:
            raise ValueError("Memory limit must be positive.")
        self.reasoner = reasoner
        self.memory = memory
        self.tools = tools
        self.max_tool_calls = max_tool_calls
        self.memory_limit = memory_limit
        self.approve_tool = approve_tool

    def respond(
        self,
        user_id: str,
        session_id: str,
        prompt: str,
        history: Sequence[ConversationMessage] = (),
        images: Sequence[str] = (),
    ) -> AgentReply:
        if not user_id or not user_id.strip():
            raise ValueError("An authenticated user ID is required.")
        if not session_id or not session_id.strip():
            raise ValueError("A non-empty session ID is required.")
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if any(message.role not in {"user", "assistant"} for message in history):
            raise ValueError("Conversation history has an unsupported role.")
        if any(not message.content.strip() for message in history):
            raise ValueError("Conversation history messages cannot be empty.")

        memories = self.memory.search(user_id, prompt, self.memory_limit)
        conversation = [
            ConversationMessage(
                role=message.role,
                content=message.content.strip(),
                images=message.images,
            )
            for message in history
        ]
        conversation.append(
            ConversationMessage(
                role="user",
                content=prompt.strip(),
                images=tuple(images),
            )
        )
        tool_calls = 0

        while True:
            decision = self.reasoner.decide(
                prompt.strip(),
                tuple(conversation),
                tuple(memories),
                self.tools.descriptions(),
            )
            if not isinstance(decision, Decision):
                raise TypeError("Reasoner must return a Decision.")

            if decision.reply is not None:
                answer = decision.reply.strip()
                self.memory.add_exchange(
                    user_id,
                    session_id,
                    prompt.strip(),
                    answer,
                )
                return AgentReply(
                    text=answer,
                    tool_calls=tool_calls,
                    memories_used=len(memories),
                )

            if tool_calls >= self.max_tool_calls:
                raise RuntimeError("Agent reached its maximum tool-call limit.")
            if decision.tool_call is None:
                raise RuntimeError("Reasoner produced an invalid tool decision.")

            call = decision.tool_call
            result = self.tools.execute(
                call.name,
                call.arguments,
                approve=self.approve_tool,
            )
            conversation.extend(
                [
                    ConversationMessage(
                        role="assistant",
                        content=f"Calling tool: {call.name}",
                    ),
                    ConversationMessage(
                        role="tool",
                        name=call.name,
                        content=result,
                    ),
                ]
            )
            tool_calls += 1
