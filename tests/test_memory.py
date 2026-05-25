from py_agent.memory import (
    ClaudeEmbedder,
    DummyEmbedder,
    FastEmbeeder,
    FastEmbedder,
    GeminiEmbedder,
    InMemoryStore,
    MemoryBank,
    OllamaEmbedder,
    OpenAIEmbedder,
    SessionMemory,
    SpaceRoleWriter,
    SharedSession,
    auto_embedder,
    dummy_embedding,
    new_embedder_provider,
    safe_embed,
)


class FailingEmbedder:
    def embed(self, text: str) -> list[float]:
        raise RuntimeError(f"cannot embed {text}")


def test_dummy_embedding_is_deterministic():
    assert dummy_embedding("abc") == dummy_embedding("abc")
    assert len(dummy_embedding("abc")) == 768


def test_safe_embed_falls_back_to_dummy_embedding():
    assert safe_embed(None, "fallback") == dummy_embedding("fallback")
    assert safe_embed(FailingEmbedder(), "fallback") == dummy_embedding("fallback")


def test_new_embedder_provider_selects_provider_aliases():
    assert isinstance(new_embedder_provider("openai", "model-a"), OpenAIEmbedder)
    assert isinstance(new_embedder_provider("fastembed", "model-fast"), FastEmbedder)
    assert isinstance(new_embedder_provider("fastembeeder", "model-fast"), FastEmbeeder)
    assert isinstance(new_embedder_provider("google", "model-b"), GeminiEmbedder)
    assert isinstance(new_embedder_provider("vertex", "model-c"), GeminiEmbedder)
    assert isinstance(new_embedder_provider("ollama", "model-d"), OllamaEmbedder)
    assert isinstance(new_embedder_provider("anthropic", "model-e"), ClaudeEmbedder)
    assert isinstance(new_embedder_provider("dummy"), DummyEmbedder)


def test_auto_embedder_uses_env_provider(monkeypatch):
    monkeypatch.setenv("ADK_EMBED_PROVIDER", "openai")
    monkeypatch.setenv("ADK_EMBED_MODEL", "test-model")

    embedder = auto_embedder()

    assert isinstance(embedder, OpenAIEmbedder)
    assert embedder.model == "test-model"


def test_auto_embedder_falls_back_to_dummy(monkeypatch):
    for key in (
        "ADK_EMBED_PROVIDER",
        "ADK_EMBED_MODEL",
        "OPENAI_API_KEY",
        "OPENAI_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "OLLAMA_HOST",
        "VOYAGE_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    assert isinstance(auto_embedder(), DummyEmbedder)


def test_openai_embedder_uses_embeddings_api():
    class Embeddings:
        def create(self, model: str, input: list[str]):
            assert model == "test-embedding-model"
            assert input == ["hello"]
            return {"data": [{"embedding": [1, 2.5, "3"]}]}

    class Client:
        embeddings = Embeddings()

    embedder = OpenAIEmbedder("test-embedding-model", client=Client())

    assert embedder.embed("hello") == [1.0, 2.5, 3.0]


def test_fastembedder_uses_text_embedding_api():
    class TextEmbedding:
        def __init__(self, **kwargs):
            assert kwargs == {"model_name": "BAAI/bge-small-en-v1.5", "cache_dir": ".fastembed"}

        def embed(self, documents: list[str]):
            assert documents == ["hello"]
            yield [0.5, "0.25"]

    embedder = FastEmbedder(
        "BAAI/bge-small-en-v1.5",
        cache_dir=".fastembed",
        text_embedding_cls=TextEmbedding,
    )

    assert embedder.embed("hello") == [0.5, 0.25]


def test_gemini_embedder_uses_embed_content():
    class GenAI:
        def embed_content(self, **request):
            assert request == {
                "model": "models/text-embedding-004",
                "content": "hello",
                "task_type": "retrieval_document",
            }
            return {"embedding": [0.25, 0.75]}

    embedder = GeminiEmbedder(
        "text-embedding-004",
        task_type="retrieval_document",
        genai_module=GenAI(),
    )

    assert embedder.embed("hello") == [0.25, 0.75]


def test_session_memory_trims_short_term_and_flushes():
    store = InMemoryStore()
    memory = SessionMemory(MemoryBank(store), short_term_size=2).with_embedder(DummyEmbedder())

    memory.add_short_term("s", "one", {"role": "user"}, memory.embed("one"))
    memory.add_short_term("s", "two", {"role": "user"}, memory.embed("two"))
    memory.add_short_term("s", "three", {"role": "user"}, memory.embed("three"))

    records = memory.retrieve_context("s", "three", 10)
    assert [record.content for record in records] == ["two", "three"]

    memory.flush_to_long_term("s")
    assert store.count() == 2
    assert memory.retrieve_context("s", "three", 10)


def test_shared_session_uses_space_acl():
    memory = SessionMemory(MemoryBank(InMemoryStore()), short_term_size=4).with_embedder(DummyEmbedder())
    memory.spaces.grant("team:alpha", "agent-1", SpaceRoleWriter)
    shared = SharedSession(memory, "agent-1")

    shared.join("team:alpha")
    shared.add_short_to("team:alpha", "shared note", {"role": "tool"})

    records = shared.retrieve("note", 4)
    assert any(record.content == "shared note" for record in records)
