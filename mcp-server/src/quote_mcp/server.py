"""MCP server exposing the quoting tools.

python -m quote_mcp.server                       # stdio (default)
MCP_TRANSPORT=streamable-http python -m quote_mcp.server   # http://0.0.0.0:8000/mcp
"""

from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from sqlalchemy import Engine

from . import tools
from .db import get_engine
from .tools import CreatedQuote, Material, PartSpec, PriceQuote, Shape, StockSearchResult

INSTRUCTIONS = (
    "Tools for quoting cut-to-size plastic and metal parts. Resolve the material "
    "with get_material, look for offcuts with search_stock, price the part with "
    "price_cut, and only call create_quote after a human approved the draft."
)


def build_server(engine: Engine | None = None) -> MCPServer:
    engine = engine or get_engine()
    server = MCPServer("quote-copilot", instructions=INSTRUCTIONS)

    def guarded(fn, *args, **kwargs):
        try:
            return fn(engine, *args, **kwargs)
        except tools.ToolInputError as e:
            raise ToolError(str(e)) from e

    @server.tool()
    def get_material(query: str) -> Material:
        """Look up a material by code, name or alias (e.g. 'inox', 'acetal', 'PE 500').
        Returns density, price per kg, cutting cost, stocked shapes and datasheet notes."""
        return guarded(tools.get_material, query)

    @server.tool()
    def search_stock(
        material: str,
        shape: Shape,
        length_mm: float,
        thickness_mm: float | None = None,
        width_mm: float | None = None,
        diameter_mm: float | None = None,
        inner_diameter_mm: float | None = None,
        quantity: int = 1,
        limit: int = 10,
    ) -> StockSearchResult:
        """Find available offcut pieces the requested part can be cut from, with how
        many parts each piece yields and whether offcuts cover the full quantity."""
        part = PartSpec(
            material=material,
            shape=shape,
            length_mm=length_mm,
            thickness_mm=thickness_mm,
            width_mm=width_mm,
            diameter_mm=diameter_mm,
            inner_diameter_mm=inner_diameter_mm,
            quantity=quantity,
        )
        return guarded(tools.search_stock, part, limit=limit)

    @server.tool()
    def price_cut(
        material: str,
        shape: Shape,
        length_mm: float,
        quantity: int,
        thickness_mm: float | None = None,
        width_mm: float | None = None,
        diameter_mm: float | None = None,
        inner_diameter_mm: float | None = None,
        tolerance_mm: float | None = None,
        from_offcut: bool = False,
    ) -> PriceQuote:
        """Price cut-to-size parts: weight = density x volume; price = weight x price/kg
        (-30% from offcut) + saw cuts, +15% if the tolerance needs machining."""
        part = PartSpec(
            material=material,
            shape=shape,
            length_mm=length_mm,
            quantity=quantity,
            thickness_mm=thickness_mm,
            width_mm=width_mm,
            diameter_mm=diameter_mm,
            inner_diameter_mm=inner_diameter_mm,
            tolerance_mm=tolerance_mm,
            from_offcut=from_offcut,
        )
        return guarded(tools.price_cut, part)

    @server.tool()
    def create_quote(
        customer_email: str,
        lines: list[PartSpec],
        customer_name: str | None = None,
        notes: str | None = None,
    ) -> CreatedQuote:
        """Save an approved quote and return its number. Line prices are recomputed
        server-side. Only call this after a human approved the draft."""
        return guarded(
            tools.create_quote,
            customer_email,
            lines,
            customer_name=customer_name,
            notes=notes,
        )

    return server


def main() -> None:
    transport = os.environ.get("MCP_TRANSPORT", "stdio")
    server = build_server()
    if transport == "streamable-http":
        # DNS-rebinding protection: only accept the Host headers we expect
        # (e.g. "mcp:*" inside docker compose).
        allowed = os.environ.get("MCP_ALLOWED_HOSTS", "127.0.0.1:*,localhost:*").split(",")
        server.run(
            "streamable-http",
            host=os.environ.get("MCP_HOST", "127.0.0.1"),
            port=int(os.environ.get("MCP_PORT", "8000")),
            transport_security=TransportSecuritySettings(
                allowed_hosts=[h.strip() for h in allowed if h.strip()]
            ),
        )
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
