import json

import pytest

from py_agent import (
    Agent,
    AgentUTCPBinding,
    AgentUTCPRegistry,
    Options,
    ToolRequest,
    ToolResponse,
    ToolSpec,
    new_code_mode_tool,
)
from py_agent.memory import DummyEmbedder, InMemoryStore, MemoryBank, SessionMemory, SpaceRoleWriter, SharedSession
from py_agent.models import DummyLLM
from py_agent.types import File


class EchoTool:
    def __init__(self):
        self.last_request = None

    def spec(self):
        return ToolSpec(
            name="echo",
            description="Echo input",
            input_schema={"type": "object", "properties": {"input": {"type": "string"}}},
        )

    def invoke(self, request: ToolRequest):
        self.last_request = request
        return ToolResponse(content=str(request.arguments.get("input", "")))


class StubModel:
    def __init__(self, response="ok"):
        self.response = response
        self.last_prompt = ""

    def generate(self, prompt):
        self.last_prompt = prompt
        return f"{self.response} | {prompt}"

    def generate_with_files(self, prompt, files):
        self.last_prompt = prompt
        return self.generate(prompt)

    def generate_stream(self, prompt):
        text = self.generate(prompt)
        yield type("Chunk", (), {"delta": text, "done": True, "full_text": text, "error": None})()


class StubSubAgent:
    def name(self):
        return "researcher"

    def description(self):
        return "research helper"

    def run(self, input_text):
        return f"researched {input_text}"


def make_memory():
    return SessionMemory(MemoryBank(InMemoryStore()), short_term_size=8).with_embedder(DummyEmbedder())


def test_agent_defaults_and_validation():
    with pytest.raises(ValueError):
        Agent(Options(model=None, memory=make_memory()))
    with pytest.raises(ValueError):
        Agent(Options(model=DummyLLM(), memory=None))

    agent = Agent(Options(model=DummyLLM(), memory=make_memory()))
    assert agent.context_limit == 8
    assert agent.system_prompt


def test_direct_tool_invocation():
    tool = EchoTool()
    agent = Agent(Options(model=DummyLLM(), memory=make_memory(), tools=[tool]))

    assert agent.generate("s", 'tool: echo {"input": "hello"}') == "hello"
    assert tool.last_request.session_id == "s"


def test_subagent_command_and_agent_as_tool():
    agent = Agent(
        Options(model=StubModel("agent response"), memory=make_memory(), subagents=[StubSubAgent()])
    )

    assert agent.generate("s", "subagent: researcher topic") == "researched topic"

    as_tool = agent.as_tool("agent_tool", "Agent as a tool")
    response = as_tool.invoke(ToolRequest(session_id="main", arguments={"instruction": "hello"}))
    assert "agent response" in response.content


def test_checkpoint_restore_with_shared_spaces():
    memory = make_memory()
    memory.spaces.grant("team:alpha", "agent-1", SpaceRoleWriter)
    shared = SharedSession(memory, "agent-1")
    shared.join("team:alpha")
    agent = Agent(Options(model=DummyLLM(), memory=memory, shared=shared, system_prompt="Initial"))
    agent.generate("agent-1", "hello")

    data = agent.checkpoint()

    new_memory = make_memory()
    new_memory.spaces.grant("team:alpha", "agent-1", SpaceRoleWriter)
    new_shared = SharedSession(new_memory, "agent-1")
    restored = Agent(Options(model=DummyLLM(), memory=new_memory, shared=new_shared))
    restored.restore(data)

    assert restored.system_prompt == "Initial"
    assert "team:alpha" in restored.shared.spaces()
    assert restored.memory.retrieve_context("agent-1", "", 10)


def test_generate_with_files_stores_and_recovers_binary_attachment():
    agent = Agent(Options(model=StubModel("file response"), memory=make_memory()))
    result = agent.generate_with_files(
        "s",
        "summarize",
        [File(name="image.png", mime="image/png", data=b"\x89PNG")],
    )

    assert "file response" in result
    files = agent.retrieve_attachment_files("s", 10)
    assert files[0].name == "image.png"
    assert files[0].data == b"\x89PNG"


def test_direct_json_tool_call_with_remote_utcp():
    class Client:
        def __init__(self):
            self.calls = []

        def search_tools(self, query, limit):
            return [ToolSpec(name="http.echo", description="Echo", input_schema={"type": "object"})]

        def call_tool(self, name, args):
            self.calls.append((name, args))
            return "remote ok"

        def call_tool_stream(self, name, args):
            return ["stream ", "ok"]

    client = Client()
    agent = Agent(Options(model=DummyLLM(), memory=make_memory(), utcp_client=client))
    out = agent.generate("s", json.dumps({"tool": "echo", "arguments": {"input": "x"}}))

    assert out == "remote ok"
    assert client.calls == [("http.echo", {"input": "x"})]


def test_agent_as_utcp_tool_and_manual_use_current_schema():
    agent = Agent(Options(model=StubModel("agent response"), memory=make_memory()))

    tool = agent.as_utcp_tool(
        "assistant.run",
        "Run the assistant agent",
        base_url="https://agents.example.com",
    )
    payload = tool.to_dict()

    assert payload["name"] == "run"
    assert payload["inputs"]["required"] == ["instruction"]
    assert payload["tool_call_template"] == {
        "call_template_type": "http",
        "url": "https://agents.example.com/tools/run",
        "http_method": "POST",
        "content_type": "application/json",
        "body_field": "body",
    }
    assert "provider" not in payload

    manual = agent.as_utcp_manual(
        "assistant",
        "Run the assistant agent",
        base_url="https://agents.example.com",
    )
    assert manual["manual_version"] == "1.0.0"
    assert manual["utcp_version"] == "1.1.2"
    assert manual["tools"][0]["name"] == "run"

    assert tool.call({"instruction": "hello", "session_id": "custom"}).startswith("agent response")


def test_register_as_utcp_provider_supports_async_python_utcp_register_manual():
    class Client:
        def __init__(self):
            self.registered = []

        async def register_manual(self, template):
            self.registered.append(template)

    client = Client()
    agent = Agent(Options(model=DummyLLM(), memory=make_memory()))

    agent.register_as_utcp_provider(
        client,
        "assistant.run",
        "Run the assistant agent",
        base_url="https://agents.example.com",
    )

    assert client.registered == [
        {
            "name": "assistant",
            "call_template_type": "http",
            "url": "https://agents.example.com/utcp",
            "http_method": "GET",
            "content_type": "application/json",
        }
    ]


def test_code_mode_tool_wraps_call_tool_chain():
    class CodeModeClient:
        def __init__(self):
            self.calls = []

        async def call_tool_chain(self, code, timeout=30):
            self.calls.append((code, timeout))
            return {"result": 42, "logs": ["ok"]}

    client = CodeModeClient()
    tool = new_code_mode_tool(client)

    response = tool.invoke(ToolRequest(arguments={"code": "return 42", "timeout": 5}))

    assert client.calls == [("return 42", 5)]
    assert json.loads(response.content) == {"result": 42, "logs": ["ok"]}


def test_agent_utcp_registry_publishes_multiple_agents_as_tools():
    researcher = Agent(Options(model=StubModel("research"), memory=make_memory()))
    writer = Agent(Options(model=StubModel("write"), memory=make_memory()))

    registry = AgentUTCPRegistry(
        "team",
        [
            AgentUTCPBinding("researcher", researcher, "Run the researcher agent"),
            AgentUTCPBinding("writer", writer, "Run the writer agent"),
        ],
        base_url="https://agents.example.com",
    )

    manual = registry.manual()

    assert [tool["name"] for tool in manual["tools"]] == ["researcher", "writer"]
    assert manual["tools"][0]["tool_call_template"]["url"] == (
        "https://agents.example.com/tools/researcher"
    )
    assert registry.call("team.researcher", {"instruction": "find facts"}).startswith("research")
    assert registry.call("writer", {"instruction": "draft copy"}).startswith("write")
