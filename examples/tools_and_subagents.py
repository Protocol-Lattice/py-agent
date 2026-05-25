from __future__ import annotations

import _bootstrap  # noqa: F401

from py_agent import Agent, Options, ToolRequest, ToolResponse, ToolSpec
from py_agent.memory import InMemoryStore, MemoryBank, SessionMemory
from py_agent.models import DummyLLM


class EchoTool:
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="echo",
            description="Return the input text.",
            input_schema={
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
            },
        )

    def invoke(self, request: ToolRequest) -> ToolResponse:
        return ToolResponse(content=str(request.arguments.get("input", "")))


class ResearchSubAgent:
    def name(self) -> str:
        return "researcher"

    def description(self) -> str:
        return "Drafts short research notes."

    def run(self, input_text: str) -> str:
        return f"research note: {input_text.strip()}"


def build_agent() -> Agent:
    memory = SessionMemory(MemoryBank(InMemoryStore()), short_term_size=8)
    return Agent(
        Options(
            model=DummyLLM("coordinator:"),
            memory=memory,
            tools=[EchoTool()],
            subagents=[ResearchSubAgent()],
        )
    )


def main() -> None:
    agent = build_agent()
    print("tool:", agent.generate("demo", 'tool: echo {"input": "hello from a tool"}'))
    print("subagent:", agent.generate("demo", "subagent: researcher summarize py-agent"))

    agent_tool = agent.as_tool("coordinator", "Run the coordinator agent.")
    response = agent_tool.invoke(
        ToolRequest(session_id="demo", arguments={"instruction": "write a short status"})
    )
    print("agent-as-tool:", response.content)


if __name__ == "__main__":
    main()
