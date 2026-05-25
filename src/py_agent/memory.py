from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Embedder(Protocol):
    """Protocol implemented by text embedding providers."""

    def embed(self, text: str) -> list[float]:
        ...


class EmbeddingProviderError(RuntimeError):
    pass


class EmbeddingNotSupportedError(EmbeddingProviderError):
    pass


def dummy_embedding(text: str) -> list[float]:
    vector = [0.0] * 768
    for index, byte in enumerate(text.encode("utf-8", errors="ignore")):
        vector[index % 768] += byte / 255.0
    return vector


class DummyEmbedder:
    def embed(self, text: str) -> list[float]:
        return dummy_embedding(text)


class FastEmbedder:
    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str = "",
        text_embedding_cls: Any | None = None,
        embedding_model: Any | None = None,
    ):
        self.model = model or "BAAI/bge-small-en-v1.5"
        self.cache_dir = cache_dir or os.getenv("FASTEMBED_CACHE_DIR", "")
        self.text_embedding_cls = text_embedding_cls
        self.embedding_model = embedding_model

    def _model(self) -> Any:
        if self.embedding_model is None:
            cls = self.text_embedding_cls
            if cls is None:
                try:
                    from fastembed import TextEmbedding
                except ImportError as exc:
                    raise RuntimeError("pip install fastembed to use FastEmbedder") from exc
                cls = TextEmbedding

            kwargs: dict[str, Any] = {"model_name": self.model}
            if self.cache_dir:
                kwargs["cache_dir"] = self.cache_dir
            self.embedding_model = cls(**kwargs)
        return self.embedding_model

    def embed(self, text: str) -> list[float]:
        embeddings = list(self._model().embed([text]))
        vector = _coerce_embedding(embeddings[0] if embeddings else [])
        if not vector:
            raise EmbeddingNotSupportedError("FastEmbed embedding response was empty")
        return vector


FastEmbeeder = FastEmbedder


def _coerce_embedding(raw: Any) -> list[float]:
    if raw is None:
        return []
    try:
        return [float(value) for value in raw]
    except (TypeError, ValueError):
        return []


def _get_attr_or_item(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _first_embedding_from_data(payload: Any) -> list[float]:
    data = _get_attr_or_item(payload, "data", [])
    if not data:
        return []
    first = data[0]
    return _coerce_embedding(_get_attr_or_item(first, "embedding", []))


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 60,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8")
    decoded = json.loads(raw or "{}")
    if not isinstance(decoded, dict):
        raise EmbeddingNotSupportedError("embedding response was not an object")
    return decoded


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", client: Any | None = None):
        self.model = model or "text-embedding-3-small"
        self.client = client

    def _client(self) -> Any:
        if self.client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "install protocol-lattice-py-agent[providers] to use OpenAI embeddings"
                ) from exc
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY"))
        return self.client

    def embed(self, text: str) -> list[float]:
        response = self._client().embeddings.create(model=self.model, input=[text])
        vector = _first_embedding_from_data(response)
        if not vector:
            raise EmbeddingNotSupportedError("OpenAI embedding response was empty")
        return vector


class GeminiEmbedder:
    def __init__(
        self,
        model: str = "text-embedding-004",
        task_type: str = "",
        genai_module: Any | None = None,
    ):
        self.model = model or "text-embedding-004"
        self.task_type = task_type or os.getenv("ADK_EMBED_TASK_TYPE", "")
        self.genai = genai_module

    def _genai(self) -> Any:
        if self.genai is None:
            try:
                import google.generativeai as genai
            except ImportError as exc:
                raise RuntimeError(
                    "install protocol-lattice-py-agent[providers] to use Gemini embeddings"
                ) from exc
            key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            genai.configure(api_key=key)
            self.genai = genai
        return self.genai

    def _model_name(self) -> str:
        return self.model if "/" in self.model else f"models/{self.model}"

    def embed(self, text: str) -> list[float]:
        request: dict[str, Any] = {"model": self._model_name(), "content": text}
        if self.task_type:
            request["task_type"] = self.task_type
        response = self._genai().embed_content(**request)
        vector = _coerce_embedding(_get_attr_or_item(response, "embedding", []))
        if not vector:
            raise EmbeddingNotSupportedError("Gemini embedding response was empty")
        return vector


class VertexAIEmbedder(GeminiEmbedder):
    pass


class OllamaEmbedder:
    def __init__(
        self,
        model: str = "nomic-embed-text",
        host: str | None = None,
        timeout: float = 60,
    ):
        self.model = model or "nomic-embed-text"
        self.host = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        try:
            payload = _post_json(
                f"{self.host}/api/embed",
                {"model": self.model, "input": text},
                timeout=self.timeout,
            )
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                detail = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"ollama embeddings HTTP {exc.code}: {detail}") from exc
            payload = _post_json(
                f"{self.host}/api/embeddings",
                {"model": self.model, "prompt": text},
                timeout=self.timeout,
            )
        except urllib.error.URLError as exc:
            raise RuntimeError(f"ollama embedding request failed: {exc}") from exc

        embeddings = payload.get("embeddings")
        vector = []
        if isinstance(embeddings, list) and embeddings:
            vector = _coerce_embedding(embeddings[0])
        if not vector:
            vector = _coerce_embedding(payload.get("embedding"))
        if not vector:
            raise EmbeddingNotSupportedError("Ollama embedding response was empty")
        return vector


class ClaudeEmbedder:
    """Voyage AI-backed embedder for Claude/Anthropic workflows."""

    def __init__(
        self,
        model: str = "voyage-3.5",
        api_key: str | None = None,
        endpoint: str | None = None,
        input_type: str = "",
        timeout: float = 60,
    ):
        self.model = model or "voyage-3.5"
        self.api_key = api_key or os.getenv("VOYAGE_API_KEY", "")
        self.endpoint = (
            endpoint or os.getenv("VOYAGE_API_BASE") or "https://api.voyageai.com/v1/embeddings"
        )
        self.input_type = input_type or os.getenv("ADK_EMBED_INPUT_TYPE") or "document"
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        if not self.api_key:
            raise RuntimeError(
                "ClaudeEmbedder: VOYAGE_API_KEY not set; Anthropic does not offer "
                "first-party embeddings"
            )
        payload = _post_json(
            self.endpoint,
            {"input": [text], "model": self.model, "input_type": self.input_type},
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        vector = _first_embedding_from_data(payload)
        if not vector:
            raise EmbeddingNotSupportedError("Voyage embedding response was empty")
        return vector


VoyageAIEmbedder = ClaudeEmbedder


def new_openai_embedder(model: str = "") -> OpenAIEmbedder:
    return OpenAIEmbedder(model or "text-embedding-3-small")


def new_fast_embedder(model: str = "") -> FastEmbedder:
    return FastEmbedder(model or "BAAI/bge-small-en-v1.5")


def new_fast_embeeder(model: str = "") -> FastEmbedder:
    return new_fast_embedder(model)


def new_vertex_ai_embedder(model: str = "") -> VertexAIEmbedder:
    return VertexAIEmbedder(model or "text-embedding-004")


def new_gemini_embedder(model: str = "") -> GeminiEmbedder:
    return GeminiEmbedder(model or "text-embedding-004")


def new_ollama_embedder(model: str = "") -> OllamaEmbedder:
    return OllamaEmbedder(model or "nomic-embed-text")


def new_claude_embedder(model: str = "") -> ClaudeEmbedder:
    return ClaudeEmbedder(model or "voyage-3.5")


def new_embedder_provider(provider: str, model: str = "") -> Embedder:
    name = (provider or "").strip().lower()
    if name == "openai":
        return new_openai_embedder(model)
    if name in {"fastembed", "fast_embed", "fastembedder", "fastembeeder"}:
        return new_fast_embedder(model)
    if name in {"google", "gemini"}:
        return new_gemini_embedder(model)
    if name in {"vertex", "vertexai"}:
        return new_vertex_ai_embedder(model)
    if name == "ollama":
        return new_ollama_embedder(model)
    if name in {"anthropic", "claude", "voyage", "voyageai"}:
        return new_claude_embedder(model)
    if name in {"", "dummy", "local"}:
        return DummyEmbedder()
    raise ValueError(f"unknown embedding provider: {provider}")


def _inferred_embedder_providers() -> list[str]:
    providers: list[str] = []
    if os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY"):
        providers.append("openai")
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        providers.append("gemini")
    if os.getenv("OLLAMA_HOST"):
        providers.append("ollama")
    if os.getenv("VOYAGE_API_KEY"):
        providers.append("claude")
    return providers


def auto_embedder() -> Embedder:
    provider = os.getenv("ADK_EMBED_PROVIDER", "").strip()
    model = os.getenv("ADK_EMBED_MODEL", "").strip()
    candidates = [provider] if provider else _inferred_embedder_providers()
    for candidate in candidates:
        try:
            return new_embedder_provider(candidate, model)
        except Exception:
            continue
    return DummyEmbedder()


def safe_embed(embedder: Embedder | None, text: str) -> list[float]:
    if embedder is None:
        return dummy_embedding(text)
    try:
        vector = embedder.embed(text)
    except Exception:
        vector = []
    vector = _coerce_embedding(vector)
    return vector if vector else dummy_embedding(text)


@dataclass
class GraphEdge:
    source_id: int = 0
    target_id: int = 0
    type: str = ""
    weight: float = 0.0


@dataclass
class MemoryRecord:
    id: int = 0
    session_id: str = ""
    space: str = ""
    content: str = ""
    metadata: str = ""
    embedding: list[float] = field(default_factory=list)
    embedding_matrix: list[list[float]] = field(default_factory=list)
    score: float = 0.0
    keyword_score: float = 0.0
    importance: float = 0.0
    source: str = ""
    summary: str = ""
    created_at: datetime = field(default_factory=utcnow)
    last_embedded: datetime | None = None
    weighted_score: float = 0.0
    graph_edges: list[GraphEdge] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["created_at"] = self.created_at.isoformat()
        payload["last_embedded"] = self.last_embedded.isoformat() if self.last_embedded else None
        return payload

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "MemoryRecord":
        data = dict(payload)
        created = data.get("created_at")
        if isinstance(created, str):
            data["created_at"] = datetime.fromisoformat(created)
        elif created is None:
            data["created_at"] = utcnow()
        last = data.get("last_embedded")
        if isinstance(last, str):
            data["last_embedded"] = datetime.fromisoformat(last)
        edges = data.get("graph_edges") or []
        data["graph_edges"] = [edge if isinstance(edge, GraphEdge) else GraphEdge(**edge) for edge in edges]
        return cls(**data)


def decode_metadata(metadata: str | dict[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if isinstance(metadata, dict):
        return dict(metadata)
    if not str(metadata).strip():
        return {}
    try:
        raw = json.loads(str(metadata))
    except json.JSONDecodeError:
        return {}
    return raw if isinstance(raw, dict) else {}


def encode_metadata(metadata: str | dict[str, Any] | None) -> str:
    if isinstance(metadata, str):
        return metadata
    return json.dumps(metadata or {}, separators=(",", ":"), sort_keys=True)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    size = min(len(left), len(right))
    dot = sum(left[i] * right[i] for i in range(size))
    mag_left = math.sqrt(sum(v * v for v in left[:size]))
    mag_right = math.sqrt(sum(v * v for v in right[:size]))
    if mag_left == 0 or mag_right == 0:
        return 0.0
    return dot / (mag_left * mag_right)


class InMemoryStore:
    def __init__(self):
        self._records: dict[int, MemoryRecord] = {}
        self._next_id = 0

    def store_memory(
        self,
        session_id: str,
        content: str,
        metadata: dict[str, Any] | str | None = None,
        embedding: list[float] | None = None,
    ) -> None:
        meta = decode_metadata(metadata)
        space = str(meta.get("space") or session_id)
        now = utcnow()
        self._next_id += 1
        record = MemoryRecord(
            id=self._next_id,
            session_id=session_id,
            space=space,
            content=content,
            metadata=encode_metadata(meta),
            embedding=list(embedding or []),
            importance=float(meta.get("importance") or 0.0),
            source=str(meta.get("source") or ""),
            summary=str(meta.get("summary") or ""),
            created_at=now,
            last_embedded=now if embedding else None,
        )
        self._records[record.id] = record

    def search_memory(
        self, session_id: str, query_embedding: list[float], limit: int
    ) -> list[MemoryRecord]:
        if limit <= 0:
            return []
        records: list[MemoryRecord] = []
        for record in self._records.values():
            if session_id and record.session_id != session_id:
                continue
            copy = MemoryRecord.from_json(record.to_json())
            copy.score = cosine_similarity(query_embedding, copy.embedding)
            records.append(copy)
        records.sort(key=lambda item: item.score, reverse=True)
        return records[:limit]

    def count(self) -> int:
        return len(self._records)


class MemoryBank:
    def __init__(self, store: InMemoryStore | None = None):
        self.store = store

    def store_memory(
        self,
        session_id: str,
        content: str,
        metadata: str | dict[str, Any] | None,
        embedding: list[float] | None,
    ) -> None:
        if self.store is None:
            return
        meta = decode_metadata(metadata)
        meta.setdefault("space", session_id)
        self.store.store_memory(session_id, content, meta, embedding or [])

    def search_memory(
        self, session_id: str, query_embedding: list[float], limit: int
    ) -> list[MemoryRecord]:
        if self.store is None:
            return []
        return self.store.search_memory(session_id, query_embedding, limit)

    def create_schema(self, schema_path: str = "") -> None:
        return None

    def close(self) -> None:
        return None


class SessionMemory:
    def __init__(self, bank: MemoryBank | None, short_term_size: int = 8):
        self.bank = bank
        self.short_term_size = short_term_size if short_term_size > 0 else 8
        self.embedder = auto_embedder()
        self.spaces = SpaceRegistry()
        self._short_term: dict[str, list[MemoryRecord]] = {}

    def with_embedder(self, embedder: Any) -> "SessionMemory":
        if embedder is not None:
            self.embedder = embedder
        return self

    def add_short_term(
        self, session_id: str, content: str, metadata: str | dict[str, Any], embedding: list[float]
    ) -> None:
        record = MemoryRecord(
            session_id=session_id,
            space=session_id,
            content=content,
            metadata=encode_metadata(decode_metadata(metadata)),
            embedding=list(embedding or []),
            created_at=utcnow(),
            last_embedded=utcnow() if embedding else None,
        )
        bucket = self._short_term.setdefault(session_id, [])
        bucket.append(record)
        if len(bucket) > self.short_term_size:
            self._short_term[session_id] = bucket[-self.short_term_size :]

    def flush_to_long_term(self, session_id: str) -> None:
        records = list(self._short_term.get(session_id, []))
        for record in records:
            if self.bank is not None:
                self.bank.store_memory(session_id, record.content, record.metadata, record.embedding)
        self._short_term.pop(session_id, None)

    def embed(self, text: str) -> list[float]:
        if self.embedder is None:
            self.embedder = auto_embedder()
        return safe_embed(self.embedder, text)

    def retrieve_context(self, session_id: str, query: str = "", limit: int = 8) -> list[MemoryRecord]:
        if limit <= 0:
            return []
        query_embedding = self.embed(query)
        long_term = self.bank.search_memory(session_id, query_embedding, limit) if self.bank else []
        short_term = list(self._short_term.get(session_id, []))
        return short_term + long_term

    def export_short_term(self) -> dict[str, list[dict[str, Any]]]:
        return {
            session_id: [record.to_json() for record in records]
            for session_id, records in self._short_term.items()
        }

    def import_short_term(self, data: dict[str, list[dict[str, Any] | MemoryRecord]]) -> None:
        restored: dict[str, list[MemoryRecord]] = {}
        for session_id, records in (data or {}).items():
            restored[session_id] = [
                record if isinstance(record, MemoryRecord) else MemoryRecord.from_json(record)
                for record in records
            ]
        self._short_term = restored


class SpaceError(Exception):
    pass


class SpaceUnknownError(SpaceError):
    pass


class SpaceExpiredError(SpaceError):
    pass


class SpaceForbiddenError(SpaceError):
    pass


SPACE_ROLE_READER = "reader"
SPACE_ROLE_WRITER = "writer"
SPACE_ROLE_ADMIN = "admin"
ROLE_ORDER = {SPACE_ROLE_READER: 1, SPACE_ROLE_WRITER: 2, SPACE_ROLE_ADMIN: 3}


@dataclass
class Space:
    name: str
    acl: dict[str, str] = field(default_factory=dict)
    expires_at: float | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def expired(self) -> bool:
        return self.expires_at is not None and time.time() > self.expires_at


class SpaceRegistry:
    def __init__(self, default_ttl_seconds: float = 0):
        self.default_ttl_seconds = default_ttl_seconds
        self._spaces: dict[str, Space] = {}

    def upsert(self, name: str, ttl_seconds: float = 0, acl: dict[str, str] | None = None) -> Space:
        name = name.strip()
        if not name:
            raise ValueError("space name is empty")
        now = time.time()
        space = self._spaces.get(name) or Space(name=name, created_at=now)
        space.updated_at = now
        ttl = ttl_seconds if ttl_seconds > 0 else self.default_ttl_seconds
        space.expires_at = now + ttl if ttl > 0 else None
        for principal, role in (acl or {}).items():
            if principal.strip() and role in ROLE_ORDER:
                space.acl[principal.strip()] = role
        self._spaces[name] = space
        return Space(
            name=space.name,
            acl=dict(space.acl),
            expires_at=space.expires_at,
            created_at=space.created_at,
            updated_at=space.updated_at,
        )

    def grant(self, space_name: str, principal: str, role: str, ttl_seconds: float = 0) -> None:
        if role not in ROLE_ORDER:
            raise ValueError("invalid space role")
        space = self.upsert(space_name, ttl_seconds)
        self._spaces[space.name].acl[principal.strip()] = role

    def revoke(self, space_name: str, principal: str) -> None:
        space = self._spaces.get(space_name)
        if space is not None:
            space.acl.pop(principal.strip(), None)

    def check(self, space_name: str, principal: str, require_write: bool = False) -> None:
        name = space_name.strip()
        principal = principal.strip()
        if not name:
            raise SpaceUnknownError("space not registered")
        if not principal:
            raise SpaceForbiddenError("space access denied")
        space = self._spaces.get(name)
        if space is None:
            raise SpaceUnknownError("space not registered")
        if space.expired():
            self._spaces.pop(name, None)
            raise SpaceExpiredError("space expired")
        role = space.acl.get(principal)
        if not role:
            raise SpaceForbiddenError("space access denied")
        if require_write and ROLE_ORDER[role] < ROLE_ORDER[SPACE_ROLE_WRITER]:
            raise SpaceForbiddenError("space access denied")
        if not require_write and ROLE_ORDER[role] < ROLE_ORDER[SPACE_ROLE_READER]:
            raise SpaceForbiddenError("space access denied")

    def can_read(self, space_name: str, principal: str) -> bool:
        try:
            self.check(space_name, principal, False)
            return True
        except SpaceError:
            return False

    def can_write(self, space_name: str, principal: str) -> bool:
        try:
            self.check(space_name, principal, True)
            return True
        except SpaceError:
            return False

    def list(self, principal: str) -> list[str]:
        result: list[str] = []
        for name, space in list(self._spaces.items()):
            if space.expired():
                continue
            if self.can_read(name, principal):
                result.append(name)
        return sorted(result)

    def prune(self) -> list[str]:
        removed: list[str] = []
        for name, space in list(self._spaces.items()):
            if space.expired():
                removed.append(name)
                self._spaces.pop(name, None)
        return removed


class SharedSession:
    def __init__(self, base: SessionMemory, local: str, *spaces: str):
        self.base = base
        self.local = local
        self.registry = base.spaces if base else None
        self._joined = {space for space in spaces if space.strip()}

    def join(self, space: str) -> None:
        space = space.strip()
        if not space:
            raise ValueError("space is empty")
        if self.registry is not None:
            self.registry.check(space, self.local, False)
        self._joined.add(space)

    def leave(self, space: str) -> None:
        self._joined.discard(space)

    def spaces(self) -> list[str]:
        return sorted(space for space in self._joined if self.can_read(space))

    def export_joined_spaces(self) -> list[str]:
        return self.spaces()

    def import_joined_spaces(self, spaces: list[str]) -> None:
        for space in spaces or []:
            try:
                self.join(space)
            except Exception:
                continue

    def can_read(self, space: str) -> bool:
        return space == self.local or self.registry is None or self.registry.can_read(space, self.local)

    def can_write(self, space: str) -> bool:
        return space == self.local or self.registry is None or self.registry.can_write(space, self.local)

    def add_short_local(self, content: str, metadata: dict[str, str] | None = None) -> None:
        if not content.strip():
            return
        embedding = self.base.embed(content)
        self.base.add_short_term(self.local, content, metadata or {}, embedding)

    def add_short_to(self, space: str, content: str, metadata: dict[str, str] | None = None) -> None:
        space = space.strip()
        if not self.can_write(space):
            raise SpaceForbiddenError("space access denied")
        embedding = self.base.embed(content)
        self.base.add_short_term(space, content, metadata or {}, embedding)

    def flush_local(self) -> None:
        self.base.flush_to_long_term(self.local)

    def flush_space(self, space: str) -> None:
        if not self.can_write(space):
            raise SpaceForbiddenError("space access denied")
        self.base.flush_to_long_term(space)

    def store_long_to(
        self, session_id: str, content: str, metadata: dict[str, Any] | None = None
    ) -> MemoryRecord:
        if session_id != self.local and not self.can_write(session_id):
            raise SpaceForbiddenError("space access denied")
        embedding = self.base.embed(content)
        if self.base.bank is not None:
            self.base.bank.store_memory(session_id, content, metadata or {}, embedding)
        return MemoryRecord(
            session_id=session_id,
            content=content,
            metadata=encode_metadata(metadata or {}),
            embedding=embedding,
        )

    def retrieve(self, query: str, limit: int = 8, include_local: bool = True) -> list[MemoryRecord]:
        if limit <= 0:
            return []
        allowed = self._allowed_read_sessions(include_local)
        short: list[MemoryRecord] = []
        for session_id in allowed:
            short.extend(self.base._short_term.get(session_id, []))

        long: list[MemoryRecord] = []
        if self.base.bank is not None:
            embedding = self.base.embed(query)
            for record in self.base.bank.search_memory("", embedding, limit * 6):
                if record.session_id in allowed:
                    long.append(record)

        seen: set[tuple[int, str, str]] = set()
        result: list[MemoryRecord] = []
        for record in short + long:
            key = (record.id, record.session_id, record.content)
            if key in seen:
                continue
            seen.add(key)
            result.append(record)
            if len(result) >= limit:
                break
        return result

    def retrieve_shared(self, query: str, limit: int = 8) -> list[MemoryRecord]:
        return self.retrieve(query, limit, include_local=False)

    def _allowed_read_sessions(self, include_local: bool) -> set[str]:
        sessions = set(self.spaces())
        if include_local:
            sessions.add(self.local)
        return sessions


def chunk_text(text: str, chunk_size: int = 2000) -> list[str]:
    if chunk_size <= 0:
        chunk_size = 2000
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for line in text.splitlines():
        if size + len(line) > chunk_size and buf:
            chunks.append("\n".join(buf) + "\n")
            buf = []
            size = 0
        buf.append(line)
        size += len(line)
    if buf:
        chunks.append("\n".join(buf) + "\n")
    return chunks or [text]


NewInMemoryStore = InMemoryStore
NewMemoryBankWithStore = MemoryBank
NewSessionMemory = SessionMemory
NewSharedSession = SharedSession
NewSpaceRegistry = SpaceRegistry
DummyEmbedding = dummy_embedding
AutoEmbedder = auto_embedder
SafeEmbed = safe_embed
NewFastEmbedder = new_fast_embedder
NewFastEmbeeder = new_fast_embeeder
NewFastEmbeed = new_fast_embeeder
NewOpenAIEmbedder = new_openai_embedder
NewVertexAIEmbedder = new_vertex_ai_embedder
NewGeminiEmbedder = new_gemini_embedder
NewOllamaEmbedder = new_ollama_embedder
NewClaudeEmbedder = new_claude_embedder
NewEmbedderProvider = new_embedder_provider
ErrNotSupported = EmbeddingNotSupportedError
ChunkText = chunk_text
SpaceRoleReader = SPACE_ROLE_READER
SpaceRoleWriter = SPACE_ROLE_WRITER
SpaceRoleAdmin = SPACE_ROLE_ADMIN
