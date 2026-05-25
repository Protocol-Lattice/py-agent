from __future__ import annotations

import _bootstrap  # noqa: F401

from py_agent import Agent, Options
from py_agent.memory import InMemoryStore, MemoryBank, SessionMemory
from py_agent.models import DummyLLM


def build_agent() -> Agent:
    memory = SessionMemory(MemoryBank(InMemoryStore()), short_term_size=8)
    return Agent(
        Options(
            model=DummyLLM("local:"),
            memory=memory,
            system_prompt="You are concise and helpful.",
        )
    )


def main() -> None:
    agent = build_agent()
    print(agent.generate("demo-session", "Say hello in one sentence."))


if __name__ == "__main__":
    main()
