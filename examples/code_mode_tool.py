from __future__ import annotations

import json

import _bootstrap  # noqa: F401

from py_agent import Agent, Options, ToolRequest, new_code_mode_tool
from py_agent.memory import InMemoryStore, MemoryBank, SessionMemory
from py_agent.models import DummyLLM


class DemoCodeModeClient:
    """Small stand-in for `code-mode` so the example runs without optional deps."""

    async def call_tool_chain(self, code: str, timeout: int = 30) -> dict[str, object]:
        return {
            "result": "accepted",
            "timeout": timeout,
            "code": code,
            "logs": ["replace DemoCodeModeClient with CodeModeUtcpClient for real execution"],
        }


def build_agent() -> Agent:
    memory = SessionMemory(MemoryBank(InMemoryStore()), short_term_size=8)
    code_tool = new_code_mode_tool(DemoCodeModeClient())
    return Agent(Options(model=DummyLLM("coder:"), memory=memory, tools=[code_tool]))


def main() -> None:
    agent = build_agent()
    tool = agent.tools()[0]
    response = tool.invoke(
        ToolRequest(arguments={"code": "result = await call_tool('team.researcher', {...})", "timeout": 5})
    )
    print(json.dumps(json.loads(response.content), indent=2))


if __name__ == "__main__":
    main()
