"""MCP server: the store's tools exposed over the Model Context Protocol.

    .venv/bin/python -m app.mcp_server                     # stdio (how MCP clients launch it)
    SHOPASSIST_CUSTOMER=C003 .venv/bin/python -m app.mcp_server

What MCP is: a standard way for AI apps to discover and call tools. Our harness calls
tools with its own code (app/tools.py). With MCP, ANY MCP client (Claude Desktop,
IDE assistants, another agent) can list these tools and call them, without
custom code for each app. "USB-C for AI tools": write the tool once, plug in anywhere.

Design choices:
- Thin wrapper: every tool calls the SAME app.tools.dispatch, so ownership checks and
  policy rules are identical to the chat bot's. No duplicated logic.
- Least privilege: only READ-ONLY tools are exposed. Exchanges need a human pressing
  Approve in our UI, and a generic MCP client has no such button, so propose and
  execute are deliberately not offered here.
- Identity: MCP over stdio has no login, so the customer comes from an environment
  variable set by whoever launches the server (simulated login, like the CLI).
- Its own in-memory mock store, so it never touches the web app's database.
"""

from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from app import config, db
from app.tools import ToolContext, dispatch

server = MCPServer(
    "shopassist",
    instructions="Read-only tools for an online clothing store: orders, products, "
                 "exchange-policy checks and the store's help documents.",
)
_ctx: ToolContext | None = None


def ctx() -> ToolContext:
    global _ctx
    if _ctx is None:
        conn = db.connect(":memory:")
        db.init_db(conn)
        _ctx = ToolContext(conn=conn, session_id="mcp", today=config.today(),
                           customer_id=os.environ.get("SHOPASSIST_CUSTOMER", "C001"))
    return _ctx


def run(name: str, **args) -> dict:
    result, is_error = dispatch(ctx(), name, args)
    if is_error:
        raise ToolError(result["error"])     # MCP clients see is_error=True + the message
    return result


@server.tool()
def list_customer_orders() -> dict:
    """List all orders of the logged-in customer."""
    return run("list_customer_orders")


@server.tool()
def get_order(order_id: str) -> dict:
    """One order's details: items, sizes, prices, final-sale flags. order_id e.g. O1001."""
    return run("get_order", order_id=order_id)


@server.tool()
def search_products(query: str) -> dict:
    """Search the catalog, e.g. 'tee large black'. Returns variants with price and stock."""
    return run("search_products", query=query)


@server.tool()
def check_exchange_eligibility(order_item_id: str, new_variant_id: str) -> dict:
    """Read-only policy check: could this item be exchanged for that variant?"""
    return run("check_exchange_eligibility", order_item_id=order_item_id,
               new_variant_id=new_variant_id)


@server.tool()
def search_knowledge_base(query: str) -> dict:
    """Search the store's help docs (shipping, returns, sizing, care, FAQ). Cites sources."""
    return run("search_knowledge_base", query=query)


if __name__ == "__main__":
    server.run("stdio")
