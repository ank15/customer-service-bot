"""The MCP server, tested through a REAL MCP client over stdio (the same way Claude
Desktop or any other MCP client would launch and talk to it)."""

import asyncio
import json
import os
import sys

from mcp import Client, StdioServerParameters

from app.config import ROOT


def with_client(fn, customer="C001"):
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "app.mcp_server"], cwd=str(ROOT),
        env={**os.environ, "SHOPASSIST_CUSTOMER": customer})

    async def main():
        async with Client(params) as client:
            return await fn(client)
    return asyncio.run(main())


def test_exposes_only_read_only_tools():
    names = with_client(lambda c: c.list_tools())
    names = {t.name for t in names.tools}
    assert names == {"list_customer_orders", "get_order", "search_products",
                     "check_exchange_eligibility", "search_knowledge_base"}
    assert not names & {"propose_exchange", "execute_exchange"}     # least privilege


def test_tool_call_and_ownership_check():
    async def calls(c):
        return (await c.call_tool("get_order", {"order_id": "O1001"}),
                await c.call_tool("get_order", {"order_id": "O1004"}))   # C002's order
    mine, theirs = with_client(calls)
    assert not mine.is_error and json.loads(mine.content[0].text)["order_id"] == "O1001"
    assert theirs.is_error and "No order O1004" in theirs.content[0].text
