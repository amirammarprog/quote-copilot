"""Exercise the tools through the real MCP protocol (in-process client)."""

from mcp import Client

from quote_mcp.server import build_server


async def test_lists_exactly_the_four_tools(engine):
    async with Client(build_server(engine)) as client:
        result = await client.list_tools()
    tools = {t.name: t for t in result.tools}
    assert set(tools) == {"search_stock", "get_material", "price_cut", "create_quote"}
    for t in tools.values():
        assert t.description, f"{t.name} needs a description for the model"
        assert t.output_schema is not None, f"{t.name} should return structured output"


async def test_end_to_end_tool_flow(engine):
    async with Client(build_server(engine)) as client:
        m = await client.call_tool("get_material", {"query": "acetal"})
        assert not m.is_error
        assert m.structured_content["code"] == "POM-C"

        args = {
            "material": "POM-C",
            "shape": "rod",
            "diameter_mm": 50,
            "length_mm": 120,
            "quantity": 6,
        }
        stock = await client.call_tool("search_stock", args)
        assert not stock.is_error
        assert stock.structured_content["material_code"] == "POM-C"

        price = await client.call_tool("price_cut", {**args, "tolerance_mm": 0.05})
        assert not price.is_error
        assert price.structured_content["precision_cost"] > 0

        created = await client.call_tool(
            "create_quote",
            {"customer_email": "buyer@example.test", "lines": [args]},
        )
        assert not created.is_error
        assert created.structured_content["number"].startswith("Q-")


async def test_input_errors_are_returned_to_the_model(engine):
    async with Client(build_server(engine)) as client:
        r = await client.call_tool("get_material", {"query": "unobtainium"})
    assert r.is_error
    assert "Known codes" in r.content[0].text
