# Copyright 2025 Individual Contributor: Kaichen Zhang
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPClientDemo:
    def __init__(self, server_path: str):
        self.server_path = server_path
        self.llm = None

    async def run(self):
        server_params = StdioServerParameters(command="python", args=[self.server_path])
        async with stdio_client(server=server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                tools = (await session.list_tools()).tools

                functions = []
                for tool in tools:
                    functions.append(
                        {
                            "name": tool.name,
                            "description": tool.description or "",
                            "parameters": tool.inputSchema
                            or {
                                "type": "object",
                                "properties": {"city_name": {"type": "string", "description": "城市名称"}},
                                "required": ["city_name"],
                            },
                        }
                    )
                    print(functions[-1])

                return functions

    async def run_tool(self, tool_name: str, tool_args: dict):
        server_params = StdioServerParameters(command="python", args=[self.server_path])
        async with stdio_client(server=server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                result = await session.call_tool(tool_name, tool_args)
                return result


async def main():
    client = MCPClientDemo(server_path="examples/video_tools/mcp_server.py")
    result = await client.run()
    result = await client.run_tool("crop_video", {"video_path": "../test.mp4", "start_time": 10.0, "end_time": 20.0})
    return result



if __name__ == "__main__":
    result = asyncio.run(main())
