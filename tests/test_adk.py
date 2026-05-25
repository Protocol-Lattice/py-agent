from py_agent.adk import (
    AgentDevelopmentKit,
    in_memory_memory_module,
    model_module,
    static_model_provider,
    with_default_context_limit,
    with_default_system_prompt,
    with_modules,
    with_subagents,
)
from py_agent.models import DummyLLM


class Sub:
    def name(self):
        return "helper"

    def description(self):
        return "helper"

    def run(self, input_text):
        return input_text


def test_kit_build_agent_and_shared_session():
    kit = AgentDevelopmentKit.new(
        with_default_system_prompt("custom"),
        with_default_context_limit(3),
        with_modules(
            model_module("llm", static_model_provider(DummyLLM("local:"))),
            in_memory_memory_module(window=4),
        ),
        with_subagents(Sub()),
    )

    agent = kit.build_agent()

    assert agent.system_prompt == "custom"
    assert agent.context_limit == 3
    assert len(agent.subagents()) == 1
    assert kit.new_shared_session("agent-1") is not None
