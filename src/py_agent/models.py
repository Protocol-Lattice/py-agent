from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable

from py_agent.cache import LRUCache, hash_key
from py_agent.types import File, StreamChunk

MIME_EXT_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
    ".heic": "image/heic",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".txt": "text/plain",
    ".log": "text/plain",
    ".md": "text/markdown",
    ".json": "application/json",
    ".yaml": "application/x-yaml",
    ".yml": "application/x-yaml",
    ".xml": "application/xml",
}

MIME_ALIAS_MAP = {
    "image/jpg": "image/jpeg",
    "image/pjpeg": "image/jpeg",
    "image/x-png": "image/png",
    "video/mov": "video/quicktime",
}


def normalize_mime(name: str, mime: str = "") -> str:
    def strip(value: str) -> str:
        return value.split(";", 1)[0].strip().lower()

    def from_ext() -> str:
        ext = Path(name or "").suffix.lower()
        if ext in MIME_EXT_MAP:
            return MIME_EXT_MAP[ext]
        guessed, _ = mimetypes.guess_type(name or "")
        return strip(guessed or "")

    raw = strip(mime or "")
    if not raw:
        return from_ext()

    while raw.startswith("image/image/") or raw.startswith("video/video/"):
        raw = raw.replace("image/image/", "image/", 1)
        raw = raw.replace("video/video/", "video/", 1)

    if raw in MIME_ALIAS_MAP:
        return MIME_ALIAS_MAP[raw]
    if "/" not in raw or raw.endswith("/"):
        return from_ext() or raw
    return raw


def sanitize_for_gemini(mime: str) -> str:
    mt = normalize_mime("", mime)
    if mt in {"image/png", "image/jpeg", "image/webp", "image/gif", "video/mp4", "video/webm"}:
        return mt
    if mt == "video/quicktime":
        return mt
    return ""


def is_text_mime(mime: str) -> bool:
    mt = (mime or "").strip().lower()
    return mt.startswith("text/") or mt in {
        "application/json",
        "application/xml",
        "application/x-yaml",
        "application/yaml",
        "text/markdown",
        "text/x-markdown",
    }


def is_image_or_video_mime(mime: str) -> bool:
    mt = (mime or "").strip().lower()
    return mt.startswith("image/") or mt.startswith("video/")


def combine_prompt_with_files(base: str, files: list[File]) -> str:
    if not files:
        return base

    lines = [base, "", "---", "ATTACHMENTS CONTEXT (inline for text files) - BEGIN"]
    for index, file in enumerate(files, start=1):
        title = (file.name or "").strip() or f"file_{index}"
        mt = normalize_mime(title, file.mime)
        if is_text_mime(mt) and file.data:
            text = file.data.decode("utf-8", errors="replace")
            lines.append(f"\n<<<FILE {title}" + (f" [{mt}]" if mt else "") + ">>>:")
            lines.append(text)
            lines.append(f"<<<END FILE {title}>>>")
        else:
            suffix = f" ({mt})" if mt else ""
            lines.append(f"\n[Non-text attachment] {title}{suffix}")
    lines.extend(["", "ATTACHMENTS CONTEXT - END", "---"])
    return "\n".join(lines)


class DummyLLM:
    """Local model useful for tests and wiring checks."""

    def __init__(self, prefix: str = "Dummy response:"):
        self.prefix = prefix.strip() or "Dummy response:"

    def generate(self, prompt: str) -> str:
        last = ""
        for line in reversed(prompt.splitlines()):
            candidate = line.strip()
            if candidate:
                last = candidate
                break
        if not last:
            last = "<empty prompt>"
        return f"{self.prefix} {last}"

    def generate_with_files(self, prompt: str, files: list[File]) -> str:
        return f"{self.prefix} {combine_prompt_with_files(prompt, files)}"

    def generate_stream(self, prompt: str) -> Iterable[StreamChunk]:
        text = self.generate(prompt)
        parts = text.split()
        full = ""
        for index, part in enumerate(parts):
            delta = part if index == 0 else f" {part}"
            full += delta
            yield StreamChunk(delta=delta)
        yield StreamChunk(done=True, full_text=full)


class CachedLLM:
    """Caches model responses for deterministic prompts."""

    def __init__(
        self,
        model: Any,
        size: int = 128,
        ttl_seconds: float = 300,
        file_path: str | None = None,
    ):
        self.model = model
        self.cache = LRUCache(size, ttl_seconds)
        self.file_path = file_path
        if file_path:
            self._load()

    def _load(self) -> None:
        if not self.file_path:
            return
        try:
            payload = json.loads(Path(self.file_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        self.cache.restore(payload)

    def _save(self) -> None:
        if not self.file_path:
            return
        path = Path(self.file_path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            tmp.write_text(json.dumps(self.cache.dump()), encoding="utf-8")
            tmp.replace(path)
        except OSError:
            return

    def generate(self, prompt: str) -> Any:
        key = hash_key(prompt)
        value, ok = self.cache.get(key)
        if ok:
            return value
        result = self.model.generate(prompt)
        self.cache.set(key, result)
        self._save()
        return result

    def generate_with_files(self, prompt: str, files: list[File]) -> Any:
        digest = hashlib.sha256(prompt.encode("utf-8"))
        for file in files:
            digest.update(file.name.encode("utf-8"))
            digest.update(file.mime.encode("utf-8"))
            digest.update(file.data)
        key = digest.hexdigest()
        value, ok = self.cache.get(key)
        if ok:
            return value
        result = self.model.generate_with_files(prompt, files)
        self.cache.set(key, result)
        self._save()
        return result

    def generate_stream(self, prompt: str) -> Iterable[StreamChunk]:
        key = hash_key(prompt)
        value, ok = self.cache.get(key)
        if ok:
            text = str(value)
            yield StreamChunk(delta=text, done=True, full_text=text)
            return

        full = ""
        for chunk in self.model.generate_stream(prompt):
            if chunk.error is not None:
                yield chunk
                return
            full += chunk.delta
            yield chunk
            if chunk.done and chunk.full_text:
                full = chunk.full_text
        if full:
            self.cache.set(key, full)
            self._save()


class OpenAILLM:
    def __init__(self, model: str = "gpt-4o-mini", prompt_prefix: str = ""):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("install protocol-lattice-py-agent[providers] to use OpenAI") from exc
        self.model = model or "gpt-4o-mini"
        self.prompt_prefix = prompt_prefix
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY"))

    def generate(self, prompt: str) -> str:
        response = self.client.responses.create(
            model=self.model,
            input=f"{self.prompt_prefix}{prompt}",
        )
        return response.output_text

    def generate_with_files(self, prompt: str, files: list[File]) -> str:
        return self.generate(combine_prompt_with_files(prompt, files))

    def generate_stream(self, prompt: str) -> Iterable[StreamChunk]:
        text = self.generate(prompt)
        yield StreamChunk(delta=text, done=True, full_text=text)


class AnthropicLLM:
    def __init__(self, model: str = "claude-3-5-haiku-latest", prompt_prefix: str = ""):
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("install protocol-lattice-py-agent[providers] to use Anthropic") from exc
        self.model = model or "claude-3-5-haiku-latest"
        self.prompt_prefix = prompt_prefix
        self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    def generate(self, prompt: str) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            messages=[{"role": "user", "content": f"{self.prompt_prefix}{prompt}"}],
        )
        return "".join(getattr(block, "text", "") for block in message.content)

    def generate_with_files(self, prompt: str, files: list[File]) -> str:
        return self.generate(combine_prompt_with_files(prompt, files))

    def generate_stream(self, prompt: str) -> Iterable[StreamChunk]:
        text = self.generate(prompt)
        yield StreamChunk(delta=text, done=True, full_text=text)


class OllamaLLM:
    def __init__(self, model: str = "llama3.2", prompt_prefix: str = "", host: str | None = None):
        self.model = model or "llama3.2"
        self.prompt_prefix = prompt_prefix
        self.host = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")

    def generate(self, prompt: str) -> str:
        body = json.dumps(
            {"model": self.model, "prompt": f"{self.prompt_prefix}{prompt}", "stream": False}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"ollama request failed: {exc}") from exc
        return str(payload.get("response", ""))

    def generate_with_files(self, prompt: str, files: list[File]) -> str:
        return self.generate(combine_prompt_with_files(prompt, files))

    def generate_stream(self, prompt: str) -> Iterable[StreamChunk]:
        text = self.generate(prompt)
        yield StreamChunk(delta=text, done=True, full_text=text)


class GeminiLLM:
    def __init__(self, model: str = "gemini-1.5-flash", prompt_prefix: str = ""):
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise RuntimeError("install protocol-lattice-py-agent[providers] to use Gemini") from exc
        key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        genai.configure(api_key=key)
        self.model_name = model or "gemini-1.5-flash"
        self.prompt_prefix = prompt_prefix
        self.model = genai.GenerativeModel(self.model_name)

    def generate(self, prompt: str) -> str:
        response = self.model.generate_content(f"{self.prompt_prefix}{prompt}")
        return str(getattr(response, "text", ""))

    def generate_with_files(self, prompt: str, files: list[File]) -> str:
        parts: list[Any] = [f"{self.prompt_prefix}{prompt}"]
        for file in files:
            mt = sanitize_for_gemini(file.mime or normalize_mime(file.name))
            if mt and file.data:
                parts.append({"mime_type": mt, "data": file.data})
            elif is_text_mime(normalize_mime(file.name, file.mime)) and file.data:
                parts.append(file.data.decode("utf-8", errors="replace"))
        response = self.model.generate_content(parts)
        return str(getattr(response, "text", ""))

    def generate_stream(self, prompt: str) -> Iterable[StreamChunk]:
        text = self.generate(prompt)
        yield StreamChunk(delta=text, done=True, full_text=text)


def new_llm_provider(provider: str, model: str = "", prompt_prefix: str = "") -> Any:
    name = (provider or "").strip().lower()
    if name == "openai":
        agent = OpenAILLM(model, prompt_prefix)
    elif name in {"gemini", "google"}:
        agent = GeminiLLM(model, prompt_prefix)
    elif name == "ollama":
        agent = OllamaLLM(model, prompt_prefix)
    elif name in {"anthropic", "claude"}:
        agent = AnthropicLLM(model, prompt_prefix)
    else:
        raise ValueError(f"unknown provider: {provider}")
    return try_create_cached_llm(agent)


def try_create_cached_llm(model: Any) -> Any:
    size_raw = os.getenv("AGENT_LLM_CACHE_SIZE")
    if not size_raw:
        return model
    try:
        size = int(size_raw)
    except ValueError:
        return model
    if size <= 0:
        return model

    try:
        ttl = int(os.getenv("AGENT_LLM_CACHE_TTL", "300"))
    except ValueError:
        ttl = 300
    path = os.getenv("AGENT_LLM_CACHE_PATH", ".agent_cache.json")
    return CachedLLM(model, size=size, ttl_seconds=ttl, file_path=path)


def file_to_data_uri(file: File) -> str:
    mime = normalize_mime(file.name, file.mime) or "application/octet-stream"
    data = base64.b64encode(file.data).decode("ascii")
    return f"data:{mime};base64,{data}"


NewDummyLLM = DummyLLM
NewCachedLLM = CachedLLM
NewLLMProvider = new_llm_provider
TryCreateCachedLLM = try_create_cached_llm
