from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Protocol, runtime_checkable


@dataclass(slots=True)
class File:
    """In-memory attachment passed to a model provider."""

    name: str = ""
    mime: str = ""
    data: bytes = b""


@dataclass(slots=True)
class StreamChunk:
    """One chunk from a streaming model response."""

    delta: str = ""
    done: bool = False
    full_text: str = ""
    error: Optional[BaseException] = None


@dataclass(slots=True)
class ToolSpec:
    """JSON-schema-like description of a tool."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    examples: list[dict[str, Any]] = field(default_factory=list)
    output_schema: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ToolRequest:
    session_id: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ToolResponse:
    content: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class Model(Protocol):
    def generate(self, prompt: str) -> Any: ...

    def generate_with_files(self, prompt: str, files: list[File]) -> Any: ...

    def generate_stream(self, prompt: str) -> Iterable[StreamChunk]: ...


@runtime_checkable
class Tool(Protocol):
    def spec(self) -> ToolSpec: ...

    def invoke(self, request: ToolRequest) -> ToolResponse: ...


@runtime_checkable
class SubAgent(Protocol):
    def name(self) -> str: ...

    def description(self) -> str: ...

    def run(self, input_text: str) -> str: ...


class UTCPClient(Protocol):
    def call_tool(self, tool_name: str, args: dict[str, Any]) -> Any: ...

    def call_tool_stream(self, tool_name: str, args: dict[str, Any]) -> Iterable[Any]: ...

    def search_tools(self, query: str = "", limit: int = 50) -> list[Any]: ...


class SafetyPolicy(Protocol):
    def validate(self, response: str) -> None: ...


class FormatEnforcer(Protocol):
    def enforce(self, response: str) -> str: ...


class InputSafetyPolicy(Protocol):
    def validate(self, input_text: str) -> None: ...


class InputTransformer(Protocol):
    def transform(self, input_text: str) -> str: ...


ToolHandler = Callable[[dict[str, Any]], Any]
