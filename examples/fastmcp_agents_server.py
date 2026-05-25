from __future__ import annotations

import json
import os

import _bootstrap  # noqa: F401
from agents_as_utcp_tools import build_registry

try:
    from fastmcp import FastMCP
except ImportError as exc:  # pragma: no cover - exercised only without optional deps
    raise SystemExit('Install FastMCP with: pip install "protocol-lattice-py-agent[mcp]"') from exc


registry = build_registry("http://127.0.0.1:8765")
mcp = FastMCP(
    "py-agent-team",
    instructions="Call the researcher and writer tools to delegate work to py-agent agents.",
)


@mcp.tool
def researcher(instruction: str, session_id: str = "fastmcp-demo") -> str:
    """Run the researcher py-agent."""

    return str(
        registry.call(
            "team.researcher",
            {"instruction": instruction, "session_id": session_id},
        )
    )


@mcp.tool
def writer(instruction: str, session_id: str = "fastmcp-demo") -> str:
    """Run the writer py-agent."""

    return str(
        registry.call(
            "team.writer",
            {"instruction": instruction, "session_id": session_id},
        )
    )


@mcp.resource(
    "utcp://manual",
    name="utcp_manual",
    description="UTCP JSON manual for the same py-agent team.",
    mime_type="application/json",
)
def utcp_manual() -> str:
    return json.dumps(registry.manual(), indent=2)


def run() -> None:
    transport = os.getenv("FASTMCP_TRANSPORT", "stdio")
    kwargs = {}
    if transport == "streamable-http":
        kwargs["host"] = os.getenv("FASTMCP_HOST", "127.0.0.1")
        kwargs["port"] = int(os.getenv("FASTMCP_PORT", "8000"))
    mcp.run(transport=transport, **kwargs)


if __name__ == "__main__":
    run()
