"""New in 7.3: the list of tools, as every program gets it from the server."""
import asyncio
import json

from mcp import Client, StdioServerParameters

from agent import HERE, environment


async def main():
    # The server starts as with the agent. The person is in the start, not in the list.
    server = StdioServerParameters(command="uv", args=["run", "server.py", "--person", "alex"],
                                   cwd=HERE, env=environment())
    async with Client(server) as client:
        listing = await client.list_tools()
    for tool in listing.tools:
        entry = {"name": tool.name, "description": tool.description,
                 "input_schema": tool.input_schema}
        print(json.dumps(entry, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
