"""Authenticated OpenAI-compatible API for the PXI application server."""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import logging
import os
import re
import ast
import operator
import math
import threading
import time
import uuid
from io import BytesIO
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional, Union

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator
from PIL import Image, UnidentifiedImageError

from app.src.agent.jax_reasoner import JaxCheckpointReasoner
from app.src.agent.memory import MemoryStore
from app.src.agent.model_router import (
    HostedPrajapattReasoner,
    OllamaReasoner,
    PrimaryWithFallbackReasoner,
)
from app.src.agent.runtime import (
    CognitiveRuntime,
    ConversationMessage,
)
from app.src.agent.tools import ToolExecutionDenied, ToolRegistry, ToolSpec
from model_store import ModelStoreError, sync_current_model_release


def _load_api_keys() -> dict[str, str]:
    raw_keys = os.environ.get("PRAJAPATT_API_KEYS", "")
    single_key = os.environ.get("PRAJAPATT_API_KEY", "")
    if not raw_keys and not single_key:
        return {}
    if raw_keys:
        try:
            entries = json.loads(raw_keys)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                "PRAJAPATT_API_KEYS must contain a JSON object."
            ) from error
        if not isinstance(entries, dict):
            raise RuntimeError("PRAJAPATT_API_KEYS must contain a JSON object.")
    else:
        entries = {}
    if single_key:
        entries[single_key] = "prajapatt-user"
    for key, subject in entries.items():
        if (
            not isinstance(key, str)
            or len(key) < 32
            or not key.isascii()
            or key.strip() != key
            or any(character.isspace() for character in key)
            or not isinstance(subject, str)
            or not subject.strip()
        ):
            raise RuntimeError(
                "Each API key must be at least 32 characters and map to a subject."
            )
    return entries


_API_KEYS = _load_api_keys()
_MODEL_ID = os.environ.get("PRAJAPATT_PUBLIC_MODEL_ID", "prajapatt-1")
_JAX_MODEL_ID = os.environ.get("PRAJAPATT_JAX_MODEL_ID") or None
_PRIMARY_BASE_URL = os.environ.get("PRAJAPATT_PRIMARY_BASE_URL", "").strip()
_PRIMARY_MODEL = os.environ.get(
    "PRAJAPATT_PRIMARY_MODEL",
    "prajapatt-finetuned",
).strip()
_PRIMARY_API_KEY = os.environ.get("PRAJAPATT_PRIMARY_API_KEY", "")
_MODEL_DEPLOYMENT_KEY = os.environ.get("PXI_MODEL_DEPLOYMENT_KEY", "")
_OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "").strip()
_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2").strip()
_PRIMARY_TIMEOUT_SECONDS = float(
    os.environ.get("PRAJAPATT_PRIMARY_TIMEOUT_SECONDS", "120")
)
_OLLAMA_TIMEOUT_SECONDS = float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "120"))
_MEMORY_PATH = Path(
    os.environ.get(
        "PRAJAPATT_MEMORY_DB",
        str(Path(__file__).resolve().parents[1] / "data" / "memory.sqlite3"),
    )
)
_SERVER_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ROOT = Path(
    os.environ.get("PRAJAPATT_MODEL_ROOT", str(_SERVER_ROOT / "app"))
).resolve()
_MAX_TOOL_CALLS = int(os.environ.get("PRAJAPATT_MAX_TOOL_CALLS", "4"))
_MAX_NEW_TOKENS = int(os.environ.get("PRAJAPATT_MAX_NEW_TOKENS", "512"))
_MAX_CONTEXT_TOKENS = int(os.environ.get("PRAJAPATT_MAX_CONTEXT_TOKENS", "2048"))
_MAX_CONCURRENT_GENERATIONS = int(
    os.environ.get("PRAJAPATT_MAX_CONCURRENT_GENERATIONS", "1")
)
_MAX_INPUT_CHARACTERS = 12000
if not _MODEL_ID.strip():
    raise RuntimeError("PRAJAPATT_PUBLIC_MODEL_ID cannot be empty.")
if (
    not _PRIMARY_MODEL
    or not _OLLAMA_MODEL
    or _PRIMARY_TIMEOUT_SECONDS <= 0
    or _OLLAMA_TIMEOUT_SECONDS <= 0
):
    raise RuntimeError("Model names and model timeout settings must be valid.")
if (
    _MAX_TOOL_CALLS < 0
    or not 1 <= _MAX_NEW_TOKENS <= 2048
    or not 512 <= _MAX_CONTEXT_TOKENS <= 8192
    or _MAX_CONTEXT_TOKENS < _MAX_NEW_TOKENS
    or not 1 <= _MAX_CONCURRENT_GENERATIONS <= 8
):
    raise RuntimeError(
        "PRAJAPATT_MAX_TOOL_CALLS must be non-negative and "
        "PRAJAPATT_MAX_NEW_TOKENS must be between 1 and 2048, "
        "PRAJAPATT_MAX_CONTEXT_TOKENS between 512 and 8192, and "
        "PRAJAPATT_MAX_CONCURRENT_GENERATIONS between 1 and 8."
    )
_GENERATION_SLOTS = threading.BoundedSemaphore(_MAX_CONCURRENT_GENERATIONS)

app = FastAPI(
    title="PXI API",
    version="1.0.0",
    description=(
        "PXI (Prajapatt eXtreme Intelligence): authenticated API for its "
        "hosted reasoning and agent runtime."
    ),
)

_runtime: Optional[CognitiveRuntime] = None
_model_sync_lock = threading.Lock()
_model_sync_attempted = False
_logger = logging.getLogger(__name__)
_CALCULATOR_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _has_trained_jax_release() -> bool:
    models_dir = _MODEL_ROOT / "models"
    registry_path = models_dir / "training_registry.json"
    if not registry_path.is_file():
        return False
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(registry, dict) or not isinstance(registry.get("models"), list):
        return False
    model_id = _JAX_MODEL_ID or registry.get("current_model")
    release = next(
        (
            item
            for item in registry["models"]
            if isinstance(item, dict) and item.get("id") == model_id
        ),
        None,
    )
    if not release or not isinstance(release.get("path"), str):
        return False
    release_dir = (_MODEL_ROOT / release["path"]).resolve()
    try:
        release_dir.relative_to(models_dir.resolve())
    except ValueError:
        return False
    return all(
        (release_dir / filename).is_file()
        for filename in ("config.json", "tokenizer.json", "model.msgpack")
    )


def _sync_configured_model_release() -> None:
    global _model_sync_attempted
    if not os.environ.get("PXI_R2_BUCKET", "").strip():
        return
    with _model_sync_lock:
        if _model_sync_attempted:
            return
        try:
            sync_current_model_release(_MODEL_ROOT)
        except ModelStoreError as error:
            raise HTTPException(
                status_code=503,
                detail=f"Could not load the hosted Prajapatt model release: {error}",
            ) from error
        _model_sync_attempted = True


class ImageURL(BaseModel):
    url: str = Field(min_length=1, max_length=14_000_000)


class ChatContentPart(BaseModel):
    type: Literal["text", "image_url"]
    text: Optional[str] = Field(default=None, max_length=20000)
    image_url: Optional[ImageURL] = None


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: Union[str, list[ChatContentPart]] = Field(
        min_length=1,
        max_length=20000,
    )


class ChatCompletionRequest(BaseModel):
    model: str = Field(min_length=1, max_length=100)
    messages: list[ChatMessage] = Field(min_length=1, max_length=32)
    stream: bool = False
    user: Optional[str] = Field(default=None, max_length=200)
    session_id: Optional[str] = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def bound_image_payload(self) -> "ChatCompletionRequest":
        image_count = 0
        encoded_chars = 0
        text_characters = 0
        for message in self.messages:
            if isinstance(message.content, str):
                text_characters += len(message.content)
                continue
            for part in message.content:
                if part.text:
                    text_characters += len(part.text)
                if part.image_url:
                    image_count += 1
                    encoded_chars += len(part.image_url.url)
        if image_count > 4 or encoded_chars > 14_000_000:
            raise ValueError("A request may contain up to four images totaling 10 MB.")
        if text_characters > _MAX_INPUT_CHARACTERS:
            raise ValueError(
                f"Combined message text cannot exceed {_MAX_INPUT_CHARACTERS} characters."
            )
        return self


class ModelActivationRequest(BaseModel):
    release_id: str = Field(
        min_length=1,
        max_length=160,
        pattern=r"^[a-z0-9][a-z0-9-]{0,159}$",
    )


def _calculate(expression: str) -> str:
    if not expression or len(expression) > 256:
        raise ValueError("Calculator expression must contain 1-256 characters.")
    try:
        parsed = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError("Calculator accepts arithmetic expressions only.") from error
    nodes = list(ast.walk(parsed))
    if len(nodes) > 64:
        raise ValueError("Calculator expression is too complex.")

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _CALCULATOR_OPERATORS:
            return _CALCULATOR_OPERATORS[type(node.op)](evaluate(node.operand))
        if (
            isinstance(node, ast.BinOp)
            and type(node.op) in _CALCULATOR_OPERATORS
        ):
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("Exponent magnitude cannot exceed 12.")
            if isinstance(node.op, ast.Pow) and abs(left) > 1_000_000:
                raise ValueError("Exponent base magnitude cannot exceed 1,000,000.")
            return _CALCULATOR_OPERATORS[type(node.op)](left, right)
        raise ValueError("Calculator accepts numeric arithmetic only.")

    try:
        result = evaluate(parsed)
    except (OverflowError, ZeroDivisionError) as error:
        raise ValueError(
            "Calculator expression is outside the supported range."
        ) from error
    if (
        type(result) not in {int, float}
        or not math.isfinite(result)
        or abs(result) > 1e100
    ):
        raise ValueError("Calculator result is outside the supported range.")
    return str(result)


def _authenticate(
    authorization: Optional[str],
    x_api_key: Optional[str],
) -> str:
    if not _API_KEYS:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured on this server.",
        )
    bearer = None
    if authorization:
        scheme, separator, credential = authorization.partition(" ")
        if separator and scheme.lower() == "bearer":
            bearer = credential.strip()
    credential = x_api_key or bearer
    if not credential:
        raise HTTPException(status_code=401, detail="An API key is required.")
    if not credential.isascii():
        raise HTTPException(status_code=401, detail="Invalid API key.")

    for known_key, subject in _API_KEYS.items():
        if hmac.compare_digest(credential, known_key):
            return subject
    raise HTTPException(status_code=401, detail="Invalid API key.")


def _get_runtime() -> CognitiveRuntime:
    global _runtime
    if _runtime is None:
        _sync_configured_model_release()
        tools = ToolRegistry()
        tools.register(
            ToolSpec(
                name="current_time",
                description="Return the current UTC time in ISO 8601 format.",
                handler=lambda _arguments: datetime.now(timezone.utc).isoformat(),
            )
        )
        tools.register(
            ToolSpec(
                name="calculator",
                description=(
                    "Evaluate a numeric arithmetic expression. Arguments: "
                    '{"expression":"(12 + 3) * 4"}.'
                ),
                handler=lambda arguments: _calculate(
                    str(arguments.get("expression", ""))
                ),
            )
        )
        primary = None
        if _has_trained_jax_release():
            try:
                primary = JaxCheckpointReasoner(
                    server_root=_MODEL_ROOT,
                    model_id=_JAX_MODEL_ID,
                    max_new_tokens=_MAX_NEW_TOKENS,
                    max_context_tokens=_MAX_CONTEXT_TOKENS,
                )
            except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
                _logger.warning(
                    "Prajapatt primary model could not be loaded; trying configured endpoint or Ollama fallback (%s).",
                    type(error).__name__,
                )
        if primary is None and _PRIMARY_BASE_URL:
            try:
                primary = HostedPrajapattReasoner(
                    base_url=_PRIMARY_BASE_URL,
                    model=_PRIMARY_MODEL,
                    api_key=_PRIMARY_API_KEY,
                    timeout_seconds=_PRIMARY_TIMEOUT_SECONDS,
                    max_new_tokens=_MAX_NEW_TOKENS,
                )
            except ValueError as error:
                raise HTTPException(
                    status_code=503,
                    detail=f"Hosted Prajapatt primary configuration is invalid: {error}",
                ) from error
        fallback = None
        if _OLLAMA_BASE_URL:
            try:
                fallback = OllamaReasoner(
                    base_url=_OLLAMA_BASE_URL,
                    model=_OLLAMA_MODEL,
                    timeout_seconds=_OLLAMA_TIMEOUT_SECONDS,
                    max_new_tokens=_MAX_NEW_TOKENS,
                )
            except ValueError as error:
                raise HTTPException(
                    status_code=503,
                    detail=f"Ollama fallback configuration is invalid: {error}",
                ) from error
        try:
            reasoner = PrimaryWithFallbackReasoner(primary, fallback)
        except ValueError as error:
            raise HTTPException(
                status_code=503,
                detail=(
                    "No reasoning backend is available. Deploy a trained Prajapatt "
                    "checkpoint or configure OLLAMA_BASE_URL for the remote fallback."
                ),
            ) from error
        _runtime = CognitiveRuntime(
            reasoner=reasoner,
            memory=MemoryStore(_MEMORY_PATH),
            tools=tools,
            max_tool_calls=_MAX_TOOL_CALLS,
        )
    return _runtime


def _prepare_conversation(
    messages: list[ChatMessage],
) -> tuple[str, list[ConversationMessage], tuple[str, ...]]:
    if any(
        message.role == "system" and not isinstance(message.content, str)
        for message in messages
    ):
        raise HTTPException(
            status_code=422,
            detail="System messages must contain plain text.",
        )
    user_messages = [message for message in messages if message.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=422, detail="At least one user message is required.")
    final_user = user_messages[-1]
    if messages[-1] is not final_user:
        raise HTTPException(
            status_code=422,
            detail="The final message must be from the user.",
        )
    instructions = [
        message.content.strip()
        for message in messages
        if message.role == "system"
        and isinstance(message.content, str)
    ]
    prompt, images = _extract_content(final_user)
    if not prompt and images:
        prompt = "Please analyze the attached image."
    if not prompt:
        raise HTTPException(status_code=422, detail="The user message is empty.")
    if instructions:
        prompt = (
            "Caller-provided context:\n"
            + "\n\n".join(instructions)
            + "\n\nUser request:\n"
            + prompt
        )
    history = []
    for message in messages[:-1]:
        if message.role not in {"user", "assistant"}:
            continue
        content, history_images = _extract_content(message)
        if not content and history_images:
            content = "Image attachment."
        if content:
            history.append(
                ConversationMessage(
                    role=message.role,
                    content=content,
                    images=history_images,
                )
            )
    total_image_bytes = sum(
        len(base64.b64decode(image, validate=True))
        for image in images
    )
    total_image_bytes += sum(
        len(base64.b64decode(image, validate=True))
        for message in history
        for image in message.images
    )
    if total_image_bytes > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="All image attachments together must not exceed 10 MB.",
        )
    return prompt, history, images


def _extract_content(message: ChatMessage) -> tuple[str, tuple[str, ...]]:
    if isinstance(message.content, str):
        return message.content.strip(), ()

    text_parts: list[str] = []
    images: list[str] = []
    for part in message.content:
        if part.type == "text":
            if part.text:
                text_parts.append(part.text.strip())
            continue

        if message.role != "user" or not part.image_url:
            raise HTTPException(
                status_code=422,
                detail="Images are supported only in user messages.",
            )
        match = re.fullmatch(
            r"data:image/(?:png|jpeg|webp|gif);base64,([A-Za-z0-9+/]*={0,2})",
            part.image_url.url,
        )
        if not match:
            raise HTTPException(
                status_code=422,
                detail="Images must be base64-encoded PNG, JPEG, WEBP, or GIF data URLs.",
            )
        try:
            decoded = base64.b64decode(match.group(1), validate=True)
        except binascii.Error as error:
            raise HTTPException(
                status_code=422,
                detail="Image data is not valid base64.",
            ) from error
        if not decoded or len(decoded) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image must be between 1 byte and 10 MB.",
            )
        try:
            with Image.open(BytesIO(decoded)) as image:
                expected_format = match.group(0).split("/", 1)[1].split(";", 1)[0]
                actual_format = (image.format or "").lower()
                if actual_format != expected_format or image.width * image.height > 20_000_000:
                    raise HTTPException(
                        status_code=422,
                        detail="Image format or dimensions are not supported.",
                    )
                image.verify()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            raise HTTPException(
                status_code=422,
                detail="Image data is invalid or cannot be decoded.",
            ) from error
        images.append(match.group(1))
    return "\n".join(text_parts).strip(), tuple(images)


def _completion(
    request_id: str,
    text: str,
) -> dict[str, object]:
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": _MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }


def _stream_completion(request_id: str, text: str) -> Iterator[str]:
    created = int(time.time())
    for start in range(0, len(text), 64):
        chunk = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": _MODEL_ID,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": text[start : start + 64]},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
    ending = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": _MODEL_ID,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(ending)}\n\ndata: [DONE]\n\n"


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "authentication_configured": bool(_API_KEYS),
        "reasoning_backend": "hosted-prajapatt-primary-with-ollama-fallback",
        "reasoning_model_configured": bool(_PRIMARY_BASE_URL)
        or _has_trained_jax_release(),
        "model_storage_configured": bool(
            os.environ.get("PXI_R2_BUCKET", "").strip()
        ),
        "ollama_fallback_configured": bool(_OLLAMA_BASE_URL),
    }


@app.post("/internal/model-releases/activate")
def activate_model_release(
    body: ModelActivationRequest,
    authorization: Optional[str] = Header(default=None),
) -> dict[str, str]:
    global _runtime, _model_sync_attempted
    scheme, separator, credential = (authorization or "").partition(" ")
    if (
        not _MODEL_DEPLOYMENT_KEY
        or not separator
        or scheme.lower() != "bearer"
        or not credential.isascii()
        or not hmac.compare_digest(credential.strip(), _MODEL_DEPLOYMENT_KEY)
    ):
        raise HTTPException(status_code=401, detail="Invalid deployment credential.")
    with _model_sync_lock:
        try:
            release_id = sync_current_model_release(
                _MODEL_ROOT,
                expected_release_id=body.release_id,
            )
        except ModelStoreError as error:
            raise HTTPException(
                status_code=503,
                detail=f"Could not activate model release: {error}",
            ) from error
        if release_id is None:
            raise HTTPException(
                status_code=404,
                detail="No published model release is available in model storage.",
            )
        _runtime = None
        _model_sync_attempted = True
    return {"status": "activated", "release_id": release_id}


@app.get("/v1/models")
def list_models(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None),
) -> dict[str, object]:
    _authenticate(authorization, x_api_key)
    _sync_configured_model_release()
    if not (_PRIMARY_BASE_URL or _has_trained_jax_release() or _OLLAMA_BASE_URL):
        raise HTTPException(
            status_code=503,
            detail=(
                "No reasoning backend is configured. Set PRAJAPATT_PRIMARY_BASE_URL, "
                "deploy a trained Prajapatt checkpoint, or configure OLLAMA_BASE_URL."
            ),
        )
    return {
        "object": "list",
        "data": [
            {
                "id": _MODEL_ID,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "prajapatt",
            }
        ],
    }


@app.post("/v1/chat/completions")
def create_chat_completion(
    body: ChatCompletionRequest,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None),
) -> Union[JSONResponse, StreamingResponse]:
    tenant_id = _authenticate(authorization, x_api_key)
    if body.model != _MODEL_ID:
        raise HTTPException(
            status_code=404,
            detail=f"Model not found: {body.model}",
        )
    prompt, history, images = _prepare_conversation(body.messages)
    if images or any(message.images for message in history):
        raise HTTPException(
            status_code=422,
            detail="The configured chat backends currently support text only.",
        )
    subject_id = tenant_id
    session_id = body.session_id.strip() if body.session_id else "default"
    if not session_id:
        raise HTTPException(status_code=422, detail="session_id cannot be blank.")
    if not _GENERATION_SLOTS.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="The configured AI model is busy; retry the request shortly.",
            headers={"Retry-After": "2"},
        )

    try:
        result = _get_runtime().respond(
            user_id=subject_id,
            session_id=session_id,
            prompt=prompt,
            history=history,
            images=images,
        )
    except HTTPException:
        raise
    except ConnectionError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ToolExecutionDenied as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    finally:
        _GENERATION_SLOTS.release()

    request_id = f"chatcmpl-{uuid.uuid4().hex}"
    if body.stream:
        return StreamingResponse(
            _stream_completion(request_id, result.text),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )
    return JSONResponse(_completion(request_id, result.text))
