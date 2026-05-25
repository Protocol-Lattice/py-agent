from __future__ import annotations

import base64
import asyncio
import inspect
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

from py_agent.guardrails import InputGuardrails, OutputGuardrails
from py_agent.memory import MemoryRecord, SessionMemory, SharedSession, decode_metadata
from py_agent.models import is_text_mime, normalize_mime
from py_agent.types import File, StreamChunk, Tool, ToolRequest, ToolResponse, ToolSpec

DEFAULT_SYSTEM_PROMPT = (
    "You are the primary coordinator for an AI agent team. Provide concise, accurate answers "
    "and explain when you call tools or delegate work to specialist sub-agents."
)

ROLE_USER_RE = re.compile(r"(?mi)^(?:User|User\s*\(quoted\))\s*:")
ROLE_SYSTEM_RE = re.compile(r"(?mi)^(?:System|System\s*\(quoted\))\s*:")
ROLE_ASSISTANT_RE = re.compile(r"(?mi)^(?:Assistant|Assistant\s*\(quoted\))\s*:")
ROLE_MEMORY_RE = re.compile(r"(?mi)^Conversation memory")
SIMPLE_MATH_RE = re.compile(r"^\s*\d+(\s*[+\-*/]\s*\d+)+\s*$")
SHORT_FACT_RE = re.compile(r"^[\w\s?!.,-]{1,32}$", re.UNICODE)


@dataclass
class Options:
    model: Any
    memory: SessionMemory
    system_prompt: str = ""
    context_limit: int = 8
    tools: list[Tool] = field(default_factory=list)
    subagents: list[Any] = field(default_factory=list)
    tool_catalog: Any = None
    subagent_directory: Any = None
    utcp_client: Any = None
    code_mode: Any = None
    shared: SharedSession | None = None
    code_chain: Any = None
    allow_unsafe_tools: bool = False
    guardrails: OutputGuardrails | None = None
    input_guardrails: InputGuardrails | None = None


class StaticToolCatalog:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        self._specs: dict[str, ToolSpec] = {}
        self._order: list[str] = []
        for tool in tools or []:
            try:
                self.register(tool)
            except ValueError:
                continue

    def register(self, tool: Tool) -> None:
        if tool is None:
            raise ValueError("tool is nil")
        spec = tool.spec()
        key = spec.name.strip().lower()
        if not key:
            raise ValueError("tool name is empty")
        if key in self._tools:
            raise ValueError(f"tool {spec.name} already registered")
        self._tools[key] = tool
        self._specs[key] = spec
        self._order.append(key)

    def lookup(self, name: str) -> tuple[Tool | None, ToolSpec | None, bool]:
        key = name.strip().lower()
        tool = self._tools.get(key)
        return tool, self._specs.get(key), tool is not None

    def specs(self) -> list[ToolSpec]:
        return [self._specs[key] for key in self._order]

    def tools(self) -> list[Tool]:
        return [self._tools[key] for key in self._order]


class StaticSubAgentDirectory:
    def __init__(self, subagents: list[Any] | None = None):
        self._subagents: dict[str, Any] = {}
        self._order: list[str] = []
        for subagent in subagents or []:
            try:
                self.register(subagent)
            except ValueError:
                continue

    def register(self, subagent: Any) -> None:
        if subagent is None:
            raise ValueError("sub-agent is nil")
        key = _subagent_name(subagent).strip().lower()
        if not key:
            raise ValueError("sub-agent name is empty")
        if key in self._subagents:
            raise ValueError(f"sub-agent {_subagent_name(subagent)} already registered")
        self._subagents[key] = subagent
        self._order.append(key)

    def lookup(self, name: str) -> tuple[Any | None, bool]:
        key = name.strip().lower()
        subagent = self._subagents.get(key)
        return subagent, subagent is not None

    def all(self) -> list[Any]:
        return [self._subagents[key] for key in self._order]


class SubAgentTool:
    def __init__(self, subagent: Any):
        self.subagent = subagent

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=_subagent_name(self.subagent),
            description=_subagent_description(self.subagent),
            input_schema={
                "type": "object",
                "properties": {
                    "instruction": {
                        "type": "string",
                        "description": "The instruction or query for the sub-agent.",
                    }
                },
                "required": ["instruction"],
            },
        )

    def invoke(self, request: ToolRequest) -> ToolResponse:
        instruction = request.arguments.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("missing or invalid 'instruction' argument")
        return ToolResponse(content=str(_subagent_run(self.subagent, instruction)))


class AgentToolAdapter:
    def __init__(self, name: str, description: str, agent: "Agent"):
        self.name = name
        self.description = description
        self.agent = agent

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema={
                "type": "object",
                "properties": {
                    "instruction": {
                        "type": "string",
                        "description": "The instruction or query for the sub-agent.",
                    }
                },
                "required": ["instruction"],
            },
        )

    def invoke(self, request: ToolRequest) -> ToolResponse:
        instruction = request.arguments.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("missing or invalid 'instruction' argument")
        sub_session_id = f"{request.session_id}.sub.{self.name}"
        result = self.agent.generate(sub_session_id, instruction)
        return ToolResponse(content=str(result))


@dataclass
class UTCPTool:
    name: str
    description: str
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    handler: Any
    tags: list[str] = field(default_factory=list)
    tool_call_template: dict[str, Any] | None = None

    def call(self, inputs: dict[str, Any]) -> Any:
        return self.handler(inputs)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "tags": list(self.tags),
            "inputs": self.inputs,
            "outputs": self.outputs,
        }
        if self.tool_call_template is not None:
            payload["tool_call_template"] = dict(self.tool_call_template)
        return payload

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        return self.to_dict()

    def as_utcp_model(self) -> Any:
        """Return a real `utcp.data.tool.Tool` if the optional SDK is installed."""

        payload = self.to_dict()
        try:
            from utcp.data.tool import Tool as NativeTool
        except ImportError as exc:
            raise RuntimeError(
                "install protocol-lattice-py-agent[utcp] to build native UTCP models"
            ) from exc

        validator = getattr(NativeTool, "model_validate", None)
        if validator is not None:
            return validator(payload)
        return NativeTool(**payload)


class CodeModeTool:
    """Expose a Code Mode client as one regular protocol-lattice-py-agent tool."""

    def __init__(self, client: Any, name: str = "codemode.run_code"):
        self.client = client
        self.name = name

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description="Execute Python Code Mode code with access to registered UTCP tools.",
            input_schema={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute in Code Mode.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Execution timeout in seconds.",
                    },
                },
                "required": ["code"],
            },
            output_schema={
                "type": "object",
                "properties": {
                    "result": {"type": "object"},
                    "logs": {"type": "array", "items": {"type": "string"}},
                },
            },
        )

    def invoke(self, request: ToolRequest) -> ToolResponse:
        code = request.arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("missing or invalid 'code' argument")
        timeout = request.arguments.get("timeout", 30)
        try:
            timeout = int(timeout)
        except (TypeError, ValueError):
            timeout = 30
        result = _sync_await(self.client.call_tool_chain(code, timeout=timeout))
        if isinstance(result, str):
            content = result
        else:
            content = json.dumps(result, ensure_ascii=False, default=str)
        return ToolResponse(content=content, metadata={"tool": self.name})


class Agent:
    def __init__(self, options: Options):
        if options.model is None:
            raise ValueError("agent requires a language model")
        if options.memory is None:
            raise ValueError("agent requires session memory")

        self.model = options.model
        self.memory = options.memory
        self.system_prompt = options.system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
        self.context_limit = options.context_limit if options.context_limit > 0 else 8
        self.utcp_client = options.utcp_client
        self.code_mode = options.code_mode
        self.shared = options.shared
        self.code_chain = options.code_chain
        self.allow_unsafe_tools = options.allow_unsafe_tools
        self.guardrails = options.guardrails
        self.input_guardrails = options.input_guardrails

        self.tool_catalog = options.tool_catalog or StaticToolCatalog()
        tolerant_tools = options.tool_catalog is None
        for tool in options.tools:
            if tool is None:
                continue
            try:
                self.tool_catalog.register(tool)
            except ValueError:
                if not tolerant_tools:
                    raise

        self.subagent_directory = options.subagent_directory or StaticSubAgentDirectory()
        tolerant_subagents = options.subagent_directory is None
        for subagent in options.subagents:
            if subagent is None:
                continue
            try:
                self.subagent_directory.register(subagent)
            except ValueError:
                if not tolerant_subagents:
                    raise

        self._tool_specs_cache: list[ToolSpec] | None = None
        self._tool_specs_expiry = 0.0

    def generate(self, session_id: str, user_input: str) -> Any:
        if self.input_guardrails is not None:
            user_input = self.input_guardrails.validate_and_transform(user_input)

        trimmed = user_input.strip()
        if not trimmed:
            raise ValueError("user input is empty")

        records = self._retrieve_context(session_id, user_input, self.context_limit)
        self.tool_specs()

        direct = self._detect_direct_tool_call(trimmed)
        if direct is not None:
            tool_name, args = direct
            return str(self._execute_tool(session_id, tool_name, args))

        handled, output, meta = self._handle_command(session_id, user_input)
        if handled:
            self._store_memory(session_id, "subagent", output, meta)
            return output

        if self.code_mode is not None and hasattr(self.code_mode, "call_tool"):
            handled, output = self.code_mode.call_tool(user_input)
            if handled:
                return output

        handled, output = self._tool_orchestrator(session_id, user_input, records)
        if handled:
            return output

        self._store_memory(session_id, "user", user_input, None)
        if self._user_looks_like_tool_call(trimmed):
            return ""

        prompt = self._build_prompt_from_records(session_id, user_input, records)
        files = self.retrieve_attachment_files(session_id, self.context_limit)
        if files:
            completion = self.model.generate_with_files(prompt, files)
        else:
            completion = self.model.generate(prompt)

        final_text = str(completion)
        if self.guardrails is not None:
            final_text = self.guardrails.validate_and_repair(final_text)
            completion = final_text

        self._store_memory(session_id, "assistant", final_text, None)
        return completion

    def generate_stream(self, session_id: str, user_input: str) -> Iterable[StreamChunk]:
        try:
            if self.input_guardrails is not None:
                user_input = self.input_guardrails.validate_and_transform(user_input)
            trimmed = user_input.strip()
            if not trimmed:
                raise ValueError("user input is empty")

            direct = self._detect_direct_tool_call(trimmed)
            if direct is not None:
                tool_name, args = direct
                text = str(self._execute_tool(session_id, tool_name, args))
                yield StreamChunk(delta=text, done=True, full_text=text)
                return

            records = self._retrieve_context(session_id, user_input, self.context_limit)
            handled, output, meta = self._handle_command(session_id, user_input)
            if handled:
                self._store_memory(session_id, "subagent", output, meta)
                yield StreamChunk(delta=output, done=True, full_text=output)
                return

            handled, output = self._tool_orchestrator(session_id, user_input, records)
            if handled:
                yield StreamChunk(delta=output, done=True, full_text=output)
                return

            self._store_memory(session_id, "user", user_input, None)
            prompt = self._build_prompt_from_records(session_id, user_input, records)
            full = ""
            chunks = list(self.model.generate_stream(prompt))
            if self.guardrails is not None:
                for chunk in chunks:
                    if chunk.error is not None:
                        yield chunk
                        return
                    full += chunk.delta
                full = self.guardrails.validate_and_repair(full)
                yield StreamChunk(delta=full, done=True, full_text=full)
                self._store_memory(session_id, "assistant", full, None)
                return

            for chunk in chunks:
                if chunk.error is not None:
                    yield chunk
                    return
                full += chunk.delta
                yield chunk
            if chunks and chunks[-1].full_text:
                full = chunks[-1].full_text
            self._store_memory(session_id, "assistant", full, None)
        except Exception as exc:
            yield StreamChunk(done=True, error=exc)

    def generate_with_files(self, session_id: str, user_input: str, files: list[File]) -> str:
        if self.input_guardrails is not None:
            user_input = self.input_guardrails.validate_and_transform(user_input)
        if not user_input.strip() and not files:
            raise ValueError("both user input and files are empty")

        if user_input.strip():
            self._store_memory(session_id, "user", user_input, None)

        prompt = self.build_prompt(session_id, user_input)
        if files:
            self._store_attachment_memories(session_id, files)
            prompt += self._build_attachment_prompt("Files provided for this turn", files)

        existing = self.retrieve_attachment_files(session_id, self.context_limit)
        if existing:
            prompt += self._build_attachment_prompt("Session attachments (rehydrated)", existing)

        completion = self.model.generate_with_files(prompt, existing + files)
        response = str(completion)
        full = f"{response}\n\n.toon:\n{encode_toon_block(completion)}"
        self._store_memory(session_id, "assistant", full, None)
        return full

    def flush(self, session_id: str) -> None:
        self.memory.flush_to_long_term(session_id)

    def checkpoint(self) -> bytes:
        payload: dict[str, Any] = {
            "system_prompt": self.system_prompt,
            "short_term": self.memory.export_short_term(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if self.shared is not None:
            payload["joined_spaces"] = self.shared.export_joined_spaces()
        return json.dumps(payload).encode("utf-8")

    def restore(self, data: bytes | str) -> None:
        payload = json.loads(data.decode("utf-8") if isinstance(data, bytes) else data)
        self.system_prompt = payload.get("system_prompt") or self.system_prompt
        self.memory.import_short_term(payload.get("short_term") or {})
        if self.shared is not None and payload.get("joined_spaces"):
            self.shared.import_joined_spaces(payload["joined_spaces"])

    def build_prompt(self, session_id: str, user_input: str) -> str:
        query_type = classify_query(user_input)
        if query_type == "math":
            records: list[MemoryRecord] = []
        elif query_type == "short_factoid":
            records = self._retrieve_context(session_id, user_input, min(self.context_limit // 2, 3))
        else:
            records = self._retrieve_context(session_id, user_input, self.context_limit)
        return self._build_prompt_from_records(session_id, user_input, records)

    def _build_prompt_from_records(
        self, session_id: str, user_input: str, records: list[MemoryRecord]
    ) -> str:
        prompt = (
            f"{self.system_prompt}\n\n"
            f"Conversation memory (TOON):\n{self._render_memory(records)}"
            f"\n\nUser: {sanitize_input(user_input)}\n\n"
        )
        attachments = self.retrieve_attachment_files(session_id, self.context_limit)
        if attachments:
            prompt += self._build_attachment_prompt("Session attachments (rehydrated)", attachments)
        return prompt

    def _render_memory(self, records: list[MemoryRecord]) -> str:
        entries = []
        for index, record in enumerate(records, start=1):
            content = record.content.strip()
            if not content:
                continue
            entries.append(
                {
                    "id": index,
                    "role": metadata_role(record.metadata),
                    "space": record.space or record.session_id,
                    "score": record.score,
                    "importance": record.importance,
                    "source": record.source,
                    "summary": record.summary,
                    "content": escape_prompt_content(content),
                }
            )
        if not entries:
            return "(no stored memory)\n"
        return encode_toon_block({"memories": entries}) + "\n"

    def _handle_command(self, session_id: str, user_input: str) -> tuple[bool, str, dict[str, str]]:
        trimmed = user_input.strip()
        if not trimmed.lower().startswith("subagent:"):
            return False, "", {}
        payload = trimmed[len("subagent:") :].strip()
        if not payload:
            raise ValueError("subagent name is missing")
        name, args = split_command(payload)
        subagent, ok = self.subagent_directory.lookup(name)
        if not ok:
            raise ValueError(f"unknown subagent: {name}")
        result = str(_subagent_run(subagent, args))
        return True, result, {"subagent": _subagent_name(subagent)}

    def _tool_orchestrator(
        self, session_id: str, user_input: str, records: list[MemoryRecord]
    ) -> tuple[bool, str]:
        del records
        lower = user_input.strip().lower()
        if not likely_needs_tool_call(lower):
            return False, ""
        tools = self.tool_specs()
        if not tools:
            return False, ""
        tool_prompt = render_tools_for_prompt(tools)
        prompt = f"""Decide whether to use a tool for this request.

USER REQUEST:
{json.dumps(user_input)}

AVAILABLE TOOLS:
{tool_prompt}

Respond only with JSON:
{{"use_tool": true, "tool_name": "<exact tool name>", "arguments": {{}}}}
or
{{"use_tool": false, "answer": ""}}
"""
        raw = str(self.model.generate(prompt))
        payload = extract_json(raw)
        if not payload:
            return False, ""
        try:
            choice = json.loads(payload)
        except json.JSONDecodeError:
            return False, ""
        if not choice.get("use_tool"):
            answer = str(choice.get("answer") or "")
            return (True, answer) if answer else (False, "")
        tool_name = str(choice.get("tool_name") or "").strip()
        args = choice.get("arguments") or {}
        if not isinstance(args, dict):
            args = {"input": args}
        normalized = self._normalize_tool_name(tool_name)
        if normalized is None:
            raise ValueError(f"unknown tool: {tool_name}")
        if normalized == "codemode.run_code" and not self.allow_unsafe_tools:
            raise ValueError("unauthorized tool execution: codemode.run_code is restricted")
        output = str(self._execute_tool(session_id, normalized, args))
        self._store_memory(session_id, "assistant", output, {"source": "tool", "tool": normalized})
        return True, output

    def _execute_tool(self, session_id: str, tool_name: str, args: dict[str, Any] | None) -> Any:
        arguments = dict(args or {})
        tool, _spec, ok = self.tool_catalog.lookup(tool_name)
        if ok and tool is not None:
            response = tool.invoke(ToolRequest(session_id=session_id, arguments=arguments))
            return response.content if isinstance(response, ToolResponse) else response

        if self.utcp_client is not None:
            if arguments.get("stream") is True:
                stream = _call_any(self.utcp_client, ["call_tool_stream", "CallToolStream"], tool_name, arguments)
                return "".join(str(chunk) for chunk in stream)
            return _call_any(self.utcp_client, ["call_tool", "CallTool"], tool_name, arguments)

        raise ValueError(f"unknown tool: {tool_name}")

    def _detect_direct_tool_call(self, text: str) -> tuple[str, dict[str, Any]] | None:
        if text.startswith("{") and '"tool"' in text:
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict) and payload.get("tool"):
                real = self._normalize_tool_name(str(payload["tool"]))
                if real is not None:
                    args = payload.get("arguments") or {}
                    return real, args if isinstance(args, dict) else {"input": args}
                return None

        lower = text.lower()
        if lower.startswith("tool:"):
            rest = text[len("tool:") :].strip()
            name, raw_args = split_command(rest)
            real = self._normalize_tool_name(name)
            if real is not None:
                return real, parse_tool_arguments(raw_args)
            return None

        name, raw_args = split_command(text)
        if name and raw_args.strip().startswith(("{", "[")):
            real = self._normalize_tool_name(name)
            if real is not None:
                return real, parse_tool_arguments(raw_args)
        return None

    def _normalize_tool_name(self, name: str) -> str | None:
        needle = name.strip().lower()
        if not needle:
            return None
        specs = self.tool_specs()
        valid = {spec.name.lower(): spec.name for spec in specs}
        if needle in valid:
            return valid[needle]
        for lower, exact in valid.items():
            if lower.endswith("." + needle):
                return exact
        bases: dict[str, list[str]] = {}
        for spec in specs:
            bases.setdefault(spec.name.split(".")[-1].lower(), []).append(spec.name)
        matches = bases.get(needle)
        return matches[0] if matches else None

    def _user_looks_like_tool_call(self, text: str) -> bool:
        lower = text.strip().lower()
        if "{" in lower and "}" in lower:
            name = lower.split(None, 1)[0] if lower.split(None, 1) else ""
            return self._normalize_tool_name(name) is not None
        return lower.startswith("tool:") or (lower.startswith("{") and '"tool"' in lower)

    def _retrieve_context(self, session_id: str, query: str, limit: int) -> list[MemoryRecord]:
        if self.shared is not None:
            return self.shared.retrieve(query, limit)
        return self.memory.retrieve_context(session_id, query, limit)

    def _store_memory(
        self, session_id: str, role: str, content: str, extra: dict[str, str] | None = None
    ) -> None:
        if not content.strip():
            return
        metadata: dict[str, str] = {"role": role.strip()} if role.strip() else {}
        for key, value in (extra or {}).items():
            if str(key).strip() and str(value).strip():
                metadata[str(key).strip()] = str(value).strip()

        if self.shared is not None:
            for space in self.shared.spaces():
                try:
                    self.shared.add_short_to(space, content, metadata)
                except Exception:
                    continue

        embedding = self.memory.embed(content)
        self.memory.add_short_term(session_id, content, metadata, embedding)

    def _store_attachment_memories(self, session_id: str, files: list[File]) -> None:
        for index, file in enumerate(files, start=1):
            name = file.name.strip() or f"file_{index}"
            mime = file.mime.strip()
            metadata = {
                "source": "file_upload",
                "filename": name,
                "mime": mime,
                "size_bytes": str(len(file.data)),
                "data_base64": base64.b64encode(file.data).decode("ascii"),
                "text": "true" if is_text_attachment(mime, file.data) else "false",
            }
            self._store_memory(session_id, "attachment", build_attachment_memory_content(name, mime, file.data), metadata)

    def retrieve_attachment_files(self, session_id: str, limit: int = 8) -> list[File]:
        records = self.memory.retrieve_context(session_id, "", limit if limit > 0 else self.context_limit)
        files: list[File] = []
        for record in records:
            if metadata_role(record.metadata) != "attachment":
                continue
            file = attachment_from_record(record)
            if file is not None:
                files.append(file)
        return files

    def _build_attachment_prompt(self, title: str, files: list[File]) -> str:
        if not files:
            return ""
        entries = []
        for index, file in enumerate(files, start=1):
            name = file.name.strip() or f"attachment_{index}"
            mime = file.mime.strip() or "application/octet-stream"
            is_text = is_text_attachment(mime, file.data)
            entry: dict[str, Any] = {
                "id": index,
                "name": name,
                "mime": mime,
                "size_bytes": len(file.data),
                "text": is_text,
            }
            if is_text and file.data:
                entry["preview"] = preview_text(file.data)
            entries.append(entry)
        return f"\n\n{title}:\n  {encode_toon_block({'files': entries}).replace(chr(10), chr(10) + '  ')}\n"

    def tool_specs(self) -> list[ToolSpec]:
        now = time.time()
        if self._tool_specs_cache is not None and now < self._tool_specs_expiry:
            return list(self._tool_specs_cache)

        specs: list[ToolSpec] = []
        seen: set[str] = set()
        for spec in self.tool_catalog.specs():
            key = spec.name.strip().lower()
            if key and key not in seen:
                specs.append(spec)
                seen.add(key)

        if self.utcp_client is not None:
            try:
                limit = int(os.getenv("utcp_search_tools_limit", "50"))
            except ValueError:
                limit = 50
            for raw in _call_any(self.utcp_client, ["search_tools", "SearchTools"], "", limit) or []:
                spec = normalize_tool_spec(raw)
                key = spec.name.strip().lower()
                if key and key not in seen:
                    specs.append(spec)
                    seen.add(key)

        self._tool_specs_cache = list(specs)
        self._tool_specs_expiry = now + tool_cache_ttl()
        return specs

    def tools(self) -> list[Tool]:
        return self.tool_catalog.tools()

    def subagents(self) -> list[Any]:
        return self.subagent_directory.all()

    def as_tool(self, name: str, description: str) -> Tool:
        return AgentToolAdapter(name, description, self)

    def as_utcp_tool(
        self,
        name: str,
        description: str,
        *,
        base_url: str | None = None,
        endpoint_path: str | None = None,
        manual_name: str | None = None,
        tags: list[str] | None = None,
    ) -> UTCPTool:
        parsed_manual_name, tool_name = split_utcp_tool_name(name, manual_name)
        default_session = f"{parsed_manual_name}.session"

        def handler(inputs: dict[str, Any]) -> str:
            instruction = inputs.get("instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("missing or invalid 'instruction'")
            session_id = str(inputs.get("session_id") or default_session).strip() or default_session
            return str(self.generate(session_id, instruction))

        tool_call_template = None
        if base_url:
            path = endpoint_path or f"/tools/{tool_name}"
            if not path.startswith("/"):
                path = "/" + path
            tool_call_template = {
                "call_template_type": "http",
                "url": base_url.rstrip("/") + path,
                "http_method": "POST",
                "content_type": "application/json",
                "body_field": "body",
            }

        return UTCPTool(
            name=tool_name,
            description=description,
            tags=list(tags or ["agent"]),
            inputs={
                "type": "object",
                "properties": {
                    "instruction": {
                        "type": "string",
                        "description": "Instruction or query for the agent.",
                    },
                    "session_id": {
                        "type": "string",
                        "description": "Optional session id. Defaults to a tool-scoped session.",
                    },
                },
                "required": ["instruction"],
            },
            outputs={"type": "object", "properties": {"response": {"type": "string"}}},
            tool_call_template=tool_call_template,
            handler=handler,
        )

    def as_utcp_manual(
        self,
        manual_name: str,
        description: str,
        *,
        base_url: str,
        tool_name: str = "run",
        endpoint_path: str | None = None,
        manual_version: str = "1.0.0",
        utcp_version: str = "1.1.2",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        tool = self.as_utcp_tool(
            tool_name,
            description,
            base_url=base_url,
            endpoint_path=endpoint_path,
            manual_name=manual_name,
            tags=tags,
        )
        return {
            "manual_version": manual_version,
            "utcp_version": utcp_version,
            "tools": [tool.to_dict()],
        }

    def as_utcp_http_call_template(
        self,
        manual_name: str,
        manual_url: str,
        *,
        allowed_communication_protocols: list[str] | None = None,
    ) -> dict[str, Any]:
        template: dict[str, Any] = {
            "name": manual_name,
            "call_template_type": "http",
            "url": manual_url,
            "http_method": "GET",
            "content_type": "application/json",
        }
        if allowed_communication_protocols is not None:
            template["allowed_communication_protocols"] = list(allowed_communication_protocols)
        return template

    def as_utcp_client_config(self, manual_name: str, manual_url: str) -> dict[str, Any]:
        return {
            "manual_call_templates": [
                self.as_utcp_http_call_template(manual_name, manual_url)
            ]
        }

    def register_as_utcp_provider(
        self,
        client: Any,
        name: str,
        description: str,
        *,
        base_url: str | None = None,
        manual_url: str | None = None,
    ) -> None:
        if client is None:
            raise ValueError("utcp client is nil")
        tool = self.as_utcp_tool(name, description)
        if hasattr(client, "register_tool"):
            _sync_await(client.register_tool(tool))
            return
        if hasattr(client, "RegisterTool"):
            _sync_await(client.RegisterTool(tool))
            return
        if hasattr(client, "register_manual"):
            manual_name, _tool_name = split_utcp_tool_name(name)
            if manual_url is None:
                if base_url is None:
                    raise ValueError(
                        "python-utcp register_manual requires a discovery URL; pass base_url or manual_url"
                    )
                manual_url = base_url.rstrip("/") + "/utcp"
            template = self.as_utcp_http_call_template(manual_name, manual_url)
            _sync_await(client.register_manual(build_utcp_call_template(template)))
            return
        raise ValueError("utcp client does not support in-process tool registration")

    SessionMemory = property(lambda self: self.memory)
    ToolSpecs = tool_specs
    Tools = tools
    SubAgents = subagents
    Generate = generate
    GenerateStream = generate_stream
    GenerateWithFiles = generate_with_files
    Flush = flush
    Checkpoint = checkpoint
    Restore = restore
    AsTool = as_tool
    AsUTCPTool = as_utcp_tool
    AsUTCPManual = as_utcp_manual
    AsUTCPHTTPCallTemplate = as_utcp_http_call_template
    AsUTCPClientConfig = as_utcp_client_config
    RegisterAsUTCPProvider = register_as_utcp_provider


@dataclass
class AgentUTCPBinding:
    name: str
    agent: Agent
    description: str
    endpoint_path: str | None = None
    tags: list[str] | None = None


class AgentUTCPRegistry:
    """Publish multiple agents as tools in one UTCP manual."""

    def __init__(
        self,
        manual_name: str,
        bindings: list[AgentUTCPBinding],
        *,
        base_url: str,
        manual_version: str = "1.0.0",
        utcp_version: str = "1.1.2",
    ):
        if not manual_name.strip():
            raise ValueError("manual name is empty")
        self.manual_name = manual_name.strip()
        self.base_url = base_url.rstrip("/")
        self.manual_version = manual_version
        self.utcp_version = utcp_version
        self._bindings: dict[str, AgentUTCPBinding] = {}
        for binding in bindings:
            key = binding.name.strip().split(".")[-1]
            if not key:
                raise ValueError("agent UTCP binding name is empty")
            if key in self._bindings:
                raise ValueError(f"agent UTCP binding {key} already registered")
            self._bindings[key] = AgentUTCPBinding(
                name=key,
                agent=binding.agent,
                description=binding.description,
                endpoint_path=binding.endpoint_path,
                tags=binding.tags,
            )

    def tools(self) -> list[UTCPTool]:
        result: list[UTCPTool] = []
        for binding in self._bindings.values():
            result.append(
                binding.agent.as_utcp_tool(
                    binding.name,
                    binding.description,
                    base_url=self.base_url,
                    endpoint_path=binding.endpoint_path or f"/tools/{binding.name}",
                    manual_name=self.manual_name,
                    tags=binding.tags,
                )
            )
        return result

    def manual(self) -> dict[str, Any]:
        return {
            "manual_version": self.manual_version,
            "utcp_version": self.utcp_version,
            "tools": [tool.to_dict() for tool in self.tools()],
        }

    def client_config(self, manual_url: str) -> dict[str, Any]:
        return {
            "manual_call_templates": [
                {
                    "name": self.manual_name,
                    "call_template_type": "http",
                    "url": manual_url,
                    "http_method": "GET",
                    "content_type": "application/json",
                }
            ]
        }

    def call(self, tool_name: str, inputs: dict[str, Any]) -> Any:
        key = tool_name.strip().split(".")[-1]
        binding = self._bindings.get(key)
        if binding is None:
            raise ValueError(f"unknown agent UTCP tool: {tool_name}")
        return binding.agent.as_utcp_tool(
            binding.name,
            binding.description,
            manual_name=self.manual_name,
            tags=binding.tags,
        ).call(inputs)

    Tools = tools
    Manual = manual
    ClientConfig = client_config
    Call = call


def split_command(payload: str) -> tuple[str, str]:
    parts = payload.split(None, 1)
    if not parts:
        return "", ""
    return parts[0], parts[1].strip() if len(parts) > 1 else ""


def parse_tool_arguments(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {"input": raw}
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, list):
        return {"items": payload}
    return {"input": payload}


def metadata_role(metadata: str) -> str:
    role = decode_metadata(metadata).get("role")
    return role if isinstance(role, str) and role else "unknown"


def classify_query(input_text: str) -> str:
    text = input_text.strip()
    if not text:
        return "complex"
    if SIMPLE_MATH_RE.match(text):
        return "math"
    if len(text) <= 32 and SHORT_FACT_RE.match(text):
        return "short_factoid"
    if len(text.split()) == 1:
        return "short_factoid"
    return "complex"


def sanitize_input(text: str) -> str:
    text = text.strip()
    text = ROLE_USER_RE.sub("User (quoted):", text)
    text = ROLE_SYSTEM_RE.sub("System (quoted):", text)
    text = ROLE_ASSISTANT_RE.sub("Assistant (quoted):", text)
    text = ROLE_MEMORY_RE.sub("Conversation memory (quoted):", text)
    return text


def escape_prompt_content(text: str) -> str:
    return sanitize_input(text.replace("`", "'"))


def encode_toon_block(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def extract_json(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    start = stripped.find("{")
    if start < 0:
        return ""
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(stripped)):
        char = stripped[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return stripped[start : index + 1]
    return ""


def likely_needs_tool_call(lower_input: str) -> bool:
    keywords = [
        "tool",
        "call",
        "calculate",
        "fetch",
        "lookup",
        "search",
        "run",
        "execute",
        "timestamp",
        "weather",
        "http",
        "database",
    ]
    return any(keyword in lower_input for keyword in keywords) or lower_input.startswith("{")


def render_tools_for_prompt(specs: list[ToolSpec]) -> str:
    lines: list[str] = []
    for spec in specs:
        lines.append(f"TOOL: {spec.name}")
        lines.append(f"DESCRIPTION: {spec.description}")
        lines.append("INPUT SCHEMA:")
        lines.append(json.dumps(spec.input_schema or {"type": "object"}, indent=2))
        if spec.output_schema:
            lines.append("OUTPUT SCHEMA:")
            lines.append(json.dumps(spec.output_schema, indent=2))
        lines.append("---")
    return "\n".join(lines)


def normalize_tool_spec(raw: Any) -> ToolSpec:
    if isinstance(raw, ToolSpec):
        return raw
    if isinstance(raw, dict):
        return ToolSpec(
            name=str(raw.get("name") or raw.get("Name") or ""),
            description=str(raw.get("description") or raw.get("Description") or ""),
            input_schema=dict(raw.get("input_schema") or raw.get("inputs") or raw.get("Inputs") or {}),
            output_schema=dict(raw.get("output_schema") or raw.get("outputs") or raw.get("Outputs") or {}),
        )
    return ToolSpec(
        name=str(getattr(raw, "name", getattr(raw, "Name", ""))),
        description=str(getattr(raw, "description", getattr(raw, "Description", ""))),
        input_schema=dict(getattr(raw, "input_schema", getattr(raw, "inputs", {})) or {}),
        output_schema=dict(getattr(raw, "output_schema", getattr(raw, "outputs", {})) or {}),
    )


def tool_cache_ttl() -> float:
    try:
        value = int(os.getenv("utcp_tool_cache_ttl_ms", "30000"))
    except ValueError:
        value = 30000
    return max(value, 1) / 1000.0


def is_text_attachment(mime: str, data: bytes) -> bool:
    mt = normalize_mime("", mime)
    if is_text_mime(mt):
        return True
    if not data:
        return True
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def build_attachment_memory_content(name: str, mime: str, data: bytes) -> str:
    descriptor = name if not mime else f"{name} ({mime})"
    if not data:
        return f"Attachment {descriptor} [empty file]"
    if is_text_attachment(mime, data):
        return f"Attachment {descriptor}:\n{data.decode('utf-8', errors='replace')}"
    return f"Attachment {descriptor} [{len(data)} bytes of non-text content]"


def attachment_from_record(record: MemoryRecord) -> File | None:
    meta = decode_metadata(record.metadata)
    name = str(meta.get("filename") or "attachment")
    mime = str(meta.get("mime") or "")
    data_b64 = str(meta.get("data_base64") or "")
    if data_b64:
        try:
            data = base64.b64decode(data_b64)
        except Exception:
            return None
    else:
        marker = ":\n"
        data = record.content.split(marker, 1)[1].encode("utf-8") if marker in record.content else b""
    return File(name=name, mime=mime, data=data)


def preview_text(data: bytes, max_bytes: int = 1024) -> str:
    text = data.decode("utf-8", errors="replace")
    return text if len(text) <= max_bytes else text[: max_bytes - 3] + "..."


def _subagent_name(subagent: Any) -> str:
    value = subagent.name
    return str(value() if callable(value) else value)


def _subagent_description(subagent: Any) -> str:
    value = subagent.description
    return str(value() if callable(value) else value)


def _subagent_run(subagent: Any, input_text: str) -> Any:
    return subagent.run(input_text)


def _call_any(target: Any, names: list[str], *args: Any) -> Any:
    for name in names:
        method = getattr(target, name, None)
        if method is not None:
            return _sync_await(method(*args))
    raise AttributeError(f"{target!r} has none of {names}")


def _sync_await(value: Any) -> Any:
    if not inspect.isawaitable(value):
        return value
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(value)

    result: dict[str, Any] = {}

    def runner() -> None:
        try:
            result["value"] = asyncio.run(value)
        except BaseException as exc:
            result["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


def split_utcp_tool_name(name: str, manual_name: str | None = None) -> tuple[str, str]:
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("UTCP tool name is empty")
    if manual_name:
        return manual_name.strip(), cleaned.split(".")[-1]
    if "." in cleaned:
        first, rest = cleaned.split(".", 1)
        return first.strip(), rest.strip()
    return cleaned, cleaned


def build_utcp_call_template(template: dict[str, Any]) -> Any:
    """Return a native CallTemplate when `utcp` is installed, otherwise the dict."""

    try:
        from utcp.data.call_template import CallTemplateSerializer
    except ImportError:
        return template
    serializer = CallTemplateSerializer()
    validator = getattr(serializer, "validate_dict", None)
    if validator is not None:
        return validator(template)
    return template


def new_static_tool_catalog(tools: list[Tool] | None = None) -> StaticToolCatalog:
    return StaticToolCatalog(tools)


def new_static_subagent_directory(subagents: list[Any] | None = None) -> StaticSubAgentDirectory:
    return StaticSubAgentDirectory(subagents)


def new_subagent_tool(subagent: Any) -> Tool:
    return SubAgentTool(subagent)


def new_agent_tool(name: str, description: str, agent: Agent) -> Tool:
    return AgentToolAdapter(name, description, agent)


def new_code_mode_tool(client: Any, name: str = "codemode.run_code") -> Tool:
    return CodeModeTool(client, name)


def new_agent_utcp_registry(
    manual_name: str,
    bindings: list[AgentUTCPBinding],
    *,
    base_url: str,
) -> AgentUTCPRegistry:
    return AgentUTCPRegistry(manual_name, bindings, base_url=base_url)


New = Agent
NewStaticToolCatalog = new_static_tool_catalog
NewStaticSubAgentDirectory = new_static_subagent_directory
NewSubAgentTool = new_subagent_tool
NewAgentTool = new_agent_tool
NewCodeModeTool = new_code_mode_tool
NewAgentUTCPRegistry = new_agent_utcp_registry
