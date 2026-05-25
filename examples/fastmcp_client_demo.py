from __future__ import annotations

import asyncio
import json

import _bootstrap  # noqa: F401

try:
    from fastmcp import Client
except ImportError as exc:  # pragma: no cover - exercised only without optional deps
    raise SystemExit('Install FastMCP with: pip install "protocol-lattice-py-agent[mcp]"') from exc

from fastmcp_agents_server import mcp


async def main_async() -> None:
    async with Client(mcp) as client:
        tools = await client.list_tools()
        print("tools:", ", ".join(tool.name for tool in tools))

        research = await client.call_tool(
            "researcher",
            {"instruction": "List one fact about py-agent.", "session_id": "demo"},
        )
        print("researcher:", research.data)

        writing = await client.call_tool(
            "writer",
            {"instruction": "Write a short release note.", "session_id": "demo"},
        )
        print("writer:", writing.data)

        manual = await client.read_resource("utcp://manual")
        payload = json.loads(manual[0].text)
        print("utcp-tools:", ", ".join(tool["name"] for tool in payload["tools"]))


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
