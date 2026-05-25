from __future__ import annotations

import json

import _bootstrap  # noqa: F401

from py_agent import Agent, Options
from py_agent.memory import InMemoryStore, MemoryBank, SessionMemory
from py_agent.models import DummyLLM


def build_agent() -> Agent:
    memory = SessionMemory(MemoryBank(InMemoryStore()), short_term_size=8)
    return Agent(
        Options(
            model=DummyLLM("assistant:"),
            memory=memory,
            system_prompt="You are a UTCP-callable assistant.",
        )
    )


def main() -> None:
    agent = build_agent()
    tool = agent.as_utcp_tool(
        "assistant.run",
        "Run the assistant agent.",
        base_url="http://127.0.0.1:8765",
    )
    manual = agent.as_utcp_manual(
        "assistant",
        "Run the assistant agent.",
        base_url="http://127.0.0.1:8765",
    )

    print("tool:")
    print(json.dumps(tool.to_dict(), indent=2))
    print("manual:")
    print(json.dumps(manual, indent=2))
    print("call:", tool.call({"instruction": "Give me one sentence.", "session_id": "demo"}))


if __name__ == "__main__":
    main()
