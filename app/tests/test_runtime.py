from __future__ import annotations

import base64
import json
from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from typing import Sequence
from unittest.mock import MagicMock, patch

from PIL import Image

from app.api.main import ChatMessage, _calculate, _prepare_conversation
from app.src.agent.memory import MemoryEntry, MemoryStore
from app.src.agent.model_router import (
    HostedPrajapattReasoner,
    OllamaReasoner,
    PrimaryWithFallbackReasoner,
)
from app.src.agent.runtime import (
    CognitiveRuntime,
    ConversationMessage,
    Decision,
    ToolCall,
)
from app.src.agent.tools import ToolExecutionDenied, ToolRegistry, ToolSpec


class ScriptedReasoner:
    def __init__(self, decisions: list[Decision]) -> None:
        self.decisions = iter(decisions)
        self.seen_memories: Sequence[MemoryEntry] = ()
        self.seen_conversation: Sequence[ConversationMessage] = ()

    def decide(
        self,
        prompt: str,
        conversation: Sequence[ConversationMessage],
        memories: Sequence[MemoryEntry],
        tools: Sequence[tuple[str, str, bool]],
    ) -> Decision:
        self.seen_memories = memories
        self.seen_conversation = conversation
        return next(self.decisions)


class FailingReasoner:
    def decide(
        self,
        prompt: str,
        conversation: Sequence[ConversationMessage],
        memories: Sequence[MemoryEntry],
        tools: Sequence[tuple[str, str, bool]],
    ) -> Decision:
        raise RuntimeError("primary model is unavailable")


class CognitiveRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.memory = MemoryStore(Path(self.temp_dir.name) / "memory.sqlite3")

    def test_memory_search_is_scoped_to_user(self) -> None:
        self.memory.add_exchange("user-a", "session-1", "I like robotics", "Saved")
        self.memory.add_exchange("user-b", "session-2", "I like robotics", "Saved")

        matches = self.memory.search("user-a", "robotics")

        self.assertEqual([entry.content for entry in matches], ["I like robotics"])
        self.assertEqual(self.memory.search("user-c", "robotics"), [])

    def test_runtime_runs_allowlisted_tool_then_saves_answer(self) -> None:
        reasoner = ScriptedReasoner(
            [
                Decision(tool_call=ToolCall("clock", {})),
                Decision(reply="It is 10:00."),
            ]
        )
        tools = ToolRegistry()
        tools.register(ToolSpec("clock", "Read the current time.", lambda _: "10:00"))
        runtime = CognitiveRuntime(reasoner, self.memory, tools)

        result = runtime.respond("user-a", "session-1", "What time is it?")

        self.assertEqual(result.text, "It is 10:00.")
        self.assertEqual(result.tool_calls, 1)
        self.assertEqual(reasoner.seen_conversation[-1].content, "10:00")
        self.assertEqual(
            [entry.content for entry in self.memory.search("user-a", "time")],
            ["What time is it?"],
        )

    def test_destructive_tools_require_explicit_approval(self) -> None:
        tools = ToolRegistry()
        tools.register(
            ToolSpec(
                "delete_file",
                "Delete a file.",
                lambda _: "deleted",
                requires_approval=True,
            )
        )

        with self.assertRaises(ToolExecutionDenied):
            tools.execute("delete_file", {"path": "notes.txt"})

        result = tools.execute(
            "delete_file",
            {"path": "notes.txt"},
            approve=lambda _tool, _arguments: True,
        )

        self.assertEqual(result, "deleted")

    def test_tool_call_budget_stops_agent_loop(self) -> None:
        reasoner = ScriptedReasoner(
            [
                Decision(tool_call=ToolCall("clock", {})),
                Decision(tool_call=ToolCall("clock", {})),
            ]
        )
        tools = ToolRegistry()
        tools.register(ToolSpec("clock", "Read the current time.", lambda _: "10:00"))
        runtime = CognitiveRuntime(reasoner, self.memory, tools, max_tool_calls=1)

        with self.assertRaises(RuntimeError):
            runtime.respond("user-a", "session-1", "What time is it?")

    def test_invalid_or_empty_user_context_is_rejected(self) -> None:
        runtime = CognitiveRuntime(
            ScriptedReasoner([Decision(reply="hello")]),
            self.memory,
            ToolRegistry(),
        )

        with self.assertRaises(ValueError):
            runtime.respond("", "session-1", "hello")

    def test_runtime_passes_conversation_history_to_reasoner(self) -> None:
        reasoner = ScriptedReasoner([Decision(reply="The answer is 42.")])
        runtime = CognitiveRuntime(reasoner, self.memory, ToolRegistry())

        result = runtime.respond(
            "user-a",
            "session-1",
            "What is the answer?",
            history=[
                ConversationMessage(role="user", content="I have a question."),
                ConversationMessage(role="assistant", content="Go ahead."),
            ],
        )

        self.assertEqual(result.text, "The answer is 42.")
        self.assertEqual(len(reasoner.seen_conversation), 3)
        self.assertEqual(reasoner.seen_conversation[0].content, "I have a question.")

    def test_api_validates_and_extracts_base64_image_content(self) -> None:
        image_buffer = BytesIO()
        Image.new("RGB", (1, 1), color="white").save(image_buffer, format="PNG")
        encoded_image = base64.b64encode(image_buffer.getvalue()).decode("ascii")
        prompt, history, images = _prepare_conversation(
            [
                ChatMessage(
                    role="user",
                    content=[
                        {
                            "type": "text",
                            "text": "What is this?",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{encoded_image}"
                            },
                        },
                    ],
                )
            ]
        )

        self.assertEqual(prompt, "What is this?")
        self.assertEqual(history, [])
        self.assertEqual(images, (encoded_image,))

    def test_native_memory_ranker_fallback_matches_word_overlap(self) -> None:
        from app.src.agent.native_ranker import NativeMemoryRanker

        ranker = NativeMemoryRanker()

        self.assertEqual(
            ranker.scores("Robotics, memory!", ["robotics memory", "other topic"]),
            [2, 0],
        )

    def test_calculator_handles_arithmetic_without_eval(self) -> None:
        self.assertEqual(_calculate("(12 + 3) * 4"), "60")

        with self.assertRaises(ValueError):
            _calculate("__import__('os').system('echo unsafe')")
        with self.assertRaises(ValueError):
            _calculate("2 ** 100")

    def test_jax_generation_budget_reserves_prompt_context(self) -> None:
        from app.src.agent.jax_reasoner import _generation_budget

        prompt_tokens, output_tokens = _generation_budget(128, 512)

        self.assertEqual(prompt_tokens, 64)
        self.assertEqual(output_tokens, 64)

    def test_model_router_uses_custom_model_before_ollama(self) -> None:
        primary = ScriptedReasoner([Decision(reply="Prajapatt primary")])
        fallback = ScriptedReasoner([])
        reasoner = PrimaryWithFallbackReasoner(primary, fallback)

        result = reasoner.decide("hello", (), (), ())

        self.assertEqual(result.reply, "Prajapatt primary")

    def test_model_router_uses_ollama_when_custom_model_fails(self) -> None:
        fallback = ScriptedReasoner([Decision(reply="Ollama fallback")])
        reasoner = PrimaryWithFallbackReasoner(FailingReasoner(), fallback)

        result = reasoner.decide("hello", (), (), ())

        self.assertEqual(result.reply, "Ollama fallback")

    def test_ollama_reasoner_calls_configured_remote_chat_api(self) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = (
            b'{"message":{"role":"assistant","content":"Remote answer"}}'
        )
        reasoner = OllamaReasoner(
            "https://ollama.example/",
            "custom-model",
            max_new_tokens=64,
        )

        with patch("src.agent.model_router.urlopen", return_value=response) as request:
            decision = reasoner.decide(
                "hello",
                (ConversationMessage(role="user", content="hello"),),
                (),
                (),
            )

        self.assertEqual(decision.reply, "Remote answer")
        sent_request = request.call_args.args[0]
        self.assertEqual(sent_request.full_url, "https://ollama.example/api/chat")
        self.assertEqual(
            json.loads(sent_request.data),
            {
                "model": "custom-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
                "options": {"num_predict": 64},
            },
        )

    def test_ollama_reasoner_rejects_invalid_server_url(self) -> None:
        with self.assertRaises(ValueError):
            OllamaReasoner("localhost:11434", "model")

    def test_hosted_prajapatt_reasoner_uses_authenticated_model_endpoint(self) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = (
            b'{"choices":[{"message":{"role":"assistant","content":"Hosted answer"}}]}'
        )
        reasoner = HostedPrajapattReasoner(
            "https://models.example.com/v1",
            "prajapatt-lora",
            api_key="hosted-secret",
            max_new_tokens=48,
        )

        with patch(
            "src.agent.model_router.urlopen",
            return_value=response,
        ) as request:
            decision = reasoner.decide(
                "hello",
                (ConversationMessage(role="user", content="hello"),),
                (),
                (),
            )

        self.assertEqual(decision.reply, "Hosted answer")
        sent_request = request.call_args.args[0]
        self.assertEqual(
            sent_request.full_url,
            "https://models.example.com/v1/chat/completions",
        )
        self.assertEqual(
            sent_request.get_header("Authorization"),
            "Bearer hosted-secret",
        )
        self.assertEqual(
            json.loads(sent_request.data)["max_tokens"],
            48,
        )

    def test_hosted_prajapatt_reasoner_requires_https(self) -> None:
        with self.assertRaises(ValueError):
            HostedPrajapattReasoner("http://models.example.com", "prajapatt")

    def test_intent_router_routes_only_available_supported_tools(self) -> None:
        from app.src.agent.intent_router import route_intent

        time_call = route_intent("What time is it?", {"current_time"})
        wake_word_call = route_intent(
            "Hey Jarvis, calculate 2 + 2",
            {"calculator"},
        )
        math_call = route_intent("Calculate (12 + 3) * 4?", {"calculator"})

        self.assertEqual(time_call, ToolCall("current_time", {}))
        self.assertEqual(
            wake_word_call,
            ToolCall("calculator", {"expression": "2 + 2"}),
        )
        self.assertEqual(
            math_call,
            ToolCall("calculator", {"expression": "(12 + 3) * 4"}),
        )
        self.assertIsNone(route_intent("What time is it?", set()))
        self.assertIsNone(route_intent("Delete every file", {"calculator"}))
        self.assertIsNone(route_intent("What is the weather?", {"calculator"}))


if __name__ == "__main__":
    unittest.main()
