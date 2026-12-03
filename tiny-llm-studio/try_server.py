
"""
Task Manager MCP Server
Supports MCP Streamable HTTP and STDIO.

HTTP:
    python try_server.py
    URL: http://127.0.0.1:8765/mcp

STDIO:
    python try_server.py --stdio

Environment:
    API_BASE_URL
    API_BEARER_TOKEN
    API_KEY
    API_KEY_HEADER
    API_TIMEOUT
    MCP_HOST
    MCP_PORT
"""

import asyncio
import json
import os
import sys
import logging

from urllib.parse import quote

import httpx
import uvicorn

import mcp.types as types

from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server


# =====================================================
# CONFIGURATION
# =====================================================

BASE_URL = os.environ.get(
    "API_BASE_URL",
    "https://example.com"
).rstrip("/")

TIMEOUT = float(os.environ.get("API_TIMEOUT", "30"))

HOST = os.environ.get("MCP_HOST", "127.0.0.1")

PORT = int(os.environ.get("MCP_PORT", "8765"))


# =====================================================
# OPENAPI GENERATED TOOLS
# =====================================================

TOOLS = [
    {
        "name": "get__tasks",
        "description": "List all tasks - Retrieves a list of all available tasks.",
        "method": "GET",
        "path": "/tasks",
        "params": [],
        "body": None,
        "inputSchema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "post__tasks",
        "description": "Create a new task",
        "method": "POST",
        "path": "/tasks",
        "params": [],
        "body": {
            "prop": "body",
            "kind": "json"
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "body": {
                    "type": "object",
                    "required": ["title"],
                    "properties": {
                        "title": {
                            "type": "string"
                        }
                    },
                    "description": "Request body"
                }
            },
            "required": ["body"]
        }
    },
    {
        "name": "get__tasks_taskId",
        "description": "Get a task by ID",
        "method": "GET",
        "path": "/tasks/{taskId}",
        "params": [
            {
                "name": "taskId",
                "in": "path"
            }
        ],
        "body": None,
        "inputSchema": {
            "type": "object",
            "properties": {
                "taskId": {
                    "type": "integer"
                }
            },
            "required": ["taskId"]
        }
    }
]


TOOLS_BY_NAME = {
    tool["name"]: tool
    for tool in TOOLS
}


# =====================================================
# AUTHENTICATION
# =====================================================

def get_auth_headers():

    headers = {}

    bearer_token = os.environ.get("API_BEARER_TOKEN")

    api_key = os.environ.get("API_KEY")

    api_key_header = os.environ.get(
        "API_KEY_HEADER",
        "X-API-Key"
    )

    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    if api_key:
        headers[api_key_header] = api_key

    return headers


# =====================================================
# API REQUEST EXECUTION
# =====================================================

async def call_api(tool, args):

    if not BASE_URL:
        return "Error: API_BASE_URL is not configured."

    path = tool["path"]

    query = {}

    headers = get_auth_headers()

    # Process API parameters

    for param in tool["params"]:

        name = param["name"]

        if name not in args:
            continue

        value = args[name]

        if param["in"] == "path":

            path = path.replace(
                "{" + name + "}",
                quote(str(value), safe="")
            )

        elif param["in"] == "query":

            query[name] = value

        elif param["in"] == "header":

            headers[name] = str(value)

    # Check missing path parameters

    if "{" in path:
        return f"Error: Missing path parameter in {path}"

    # Process request body

    kwargs = {}

    body = tool.get("body")

    if body and body["prop"] in args:

        body_data = args[body["prop"]]

        if body["kind"] == "form":

            kwargs["data"] = body_data

        else:

            kwargs["json"] = body_data

    # Execute HTTP request

    try:

        async with httpx.AsyncClient(
            timeout=TIMEOUT
        ) as client:

            response = await client.request(
                method=tool["method"],
                url=BASE_URL + path,
                params=query,
                headers=headers,
                **kwargs
            )

    except httpx.HTTPError as exc:

        return f"API Request Failed: {exc!r}"

    # Process response

    try:

        response_data = json.dumps(
            response.json(),
            indent=2
        )

    except ValueError:

        response_data = response.text

    return (
        f"HTTP Status: {response.status_code}\n\n"
        f"Response:\n{response_data}"
    )


# =====================================================
# MCP HANDLER: LIST TOOLS
# =====================================================

async def handle_list_tools(
    ctx: ServerRequestContext,
    params: types.PaginatedRequestParams | None
) -> types.ListToolsResult:

    return types.ListToolsResult(

        tools=[

            types.Tool(
                name=tool["name"],
                description=tool["description"],

                input_schema=tool["inputSchema"]
            )

            for tool in TOOLS

        ]
    )


# =====================================================
# MCP HANDLER: CALL TOOL
# =====================================================

async def handle_call_tool(
    ctx: ServerRequestContext,
    params: types.CallToolRequestParams
) -> types.CallToolResult:

    tool_name = params.name

    arguments = params.arguments or {}

    tool = TOOLS_BY_NAME.get(tool_name)

    if tool is None:

        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=f"Unknown MCP tool: {tool_name}"
                )
            ],
            is_error=True
        )

    try:

        result = await call_api(
            tool,
            arguments
        )

        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=result
                )
            ],
            is_error=False
        )

    except Exception as exc:

        logging.exception("MCP tool execution failed")

        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=f"Tool execution error: {exc}"
                )
            ],
            is_error=True
        )


# =====================================================
# INITIALIZE MCP SERVER
# =====================================================

server = Server(
    "task-manager-api-mcp",

    on_list_tools=handle_list_tools,

    on_call_tool=handle_call_tool
)


# =====================================================
# HTTP TRANSPORT
# =====================================================

def run_http():

    print("\n====================================")
    print("       TASK MANAGER MCP SERVER")
    print("====================================")

    print(f"MCP URL:  http://{HOST}:{PORT}/mcp")

    print(f"API URL:  {BASE_URL}")

    print("Transport: Streamable HTTP")

    print("====================================\n")

    # Create official Streamable HTTP ASGI application

    app = server.streamable_http_app()

    # Start HTTP server

    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info"
    )


# =====================================================
# STDIO TRANSPORT
# =====================================================

async def run_stdio():

    logging.info("Starting MCP server using STDIO")

    async with stdio_server() as (read, write):

        await server.run(
            read,
            write,
            server.create_initialization_options()
        )


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    if "--stdio" in sys.argv:

        asyncio.run(run_stdio())

    else:

        run_http()
