from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def run_example(name: str) -> str:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / name)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return result.stdout


def test_quickstart_example_runs():
    assert "local:" in run_example("quickstart.py")


def test_tools_and_subagents_example_runs():
    output = run_example("tools_and_subagents.py")
    assert "tool: hello from a tool" in output
    assert "subagent: research note: summarize py-agent" in output
    assert "agent-as-tool:" in output


def test_agent_as_utcp_tool_example_runs():
    output = run_example("agent_as_utcp_tool.py")
    assert '"manual_version": "1.0.0"' in output
    assert '"tool_call_template"' in output
    assert "call: assistant:" in output


def test_agents_as_utcp_tools_example_runs():
    output = run_example("agents_as_utcp_tools.py")
    assert "manual tools: researcher, writer" in output
    assert "researcher: researcher:" in output
    assert "writer: writer:" in output


def test_code_mode_tool_example_runs():
    output = run_example("code_mode_tool.py")
    payload = json.loads(output)
    assert payload["result"] == "accepted"
    assert payload["timeout"] == 5


def test_static_utcp_manual_matches_generated_registry():
    sys.path.insert(0, str(ROOT / "examples"))
    from agents_as_utcp_tools import build_registry

    static_manual = json.loads((ROOT / "examples" / "utcp_manual.json").read_text())
    generated_manual = build_registry("http://127.0.0.1:8765").manual()

    assert static_manual == generated_manual


def test_fastmcp_client_demo_runs_when_installed():
    pytest.importorskip("fastmcp")

    output = run_example("fastmcp_client_demo.py")

    assert "tools: researcher, writer" in output
    assert "researcher: researcher:" in output
    assert "writer: writer:" in output
    assert "utcp-tools: researcher, writer" in output
