from __future__ import annotations

import json

import _bootstrap  # noqa: F401

from py_agent import Agent, AgentUTCPBinding, AgentUTCPRegistry, Options
from py_agent.memory import InMemoryStore, MemoryBank, SessionMemory
from py_agent.models import DummyLLM


def make_agent(prefix: str, system_prompt: str) -> Agent:
    memory = SessionMemory(MemoryBank(InMemoryStore()), short_term_size=8)
    return Agent(Options(model=DummyLLM(prefix), memory=memory, system_prompt=system_prompt))


def build_registry(base_url: str = "http://127.0.0.1:8765") -> AgentUTCPRegistry:
    researcher = make_agent(
        "researcher:",
        "You are a researcher. Produce compact factual notes.",
    )
    writer = make_agent(
        "writer:",
        "You are a writer. Produce concise polished text.",
    )
    return AgentUTCPRegistry(
        "team",
        [
            AgentUTCPBinding("researcher", researcher, "Run the researcher agent."),
            AgentUTCPBinding("writer", writer, "Run the writer agent."),
        ],
        base_url=base_url,
    )


def main() -> None:
    registry = build_registry()
    manual = registry.manual()

    print("manual tools:", ", ".join(tool["name"] for tool in manual["tools"]))
    print(json.dumps(manual, indent=2))
    print(
        "researcher:",
        registry.call(
            "team.researcher",
            {"instruction": "List two facts about py-agent.", "session_id": "demo"},
        ),
    )
    print(
        "writer:",
        registry.call(
            "team.writer",
            {"instruction": "Draft a one-line release note.", "session_id": "demo"},
        ),
    )


if __name__ == "__main__":
    main()
