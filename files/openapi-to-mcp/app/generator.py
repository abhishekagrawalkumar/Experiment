"""Turn selected operations into MCP server source files. Add new languages to LANGUAGES."""
import pprint
import re
from typing import Callable

PY_SERVER_TEMPLATE = '''"""MCP server generated from the OpenAPI spec: __TITLE__

Run:  python server.py
Env:  API_BASE_URL, API_BEARER_TOKEN, API_KEY, API_KEY_HEADER
"""
import asyncio
import json
import os
from urllib.parse import quote

import httpx
import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

BASE_URL = os.environ.get("API_BASE_URL", __BASE_URL__).rstrip("/")
TIMEOUT = float(os.environ.get("API_TIMEOUT", "30"))

TOOLS = __TOOLS__

TOOLS_BY_NAME = {t["name"]: t for t in TOOLS}
server = Server(__SERVER_NAME__)


def _auth_headers() -> dict:
    headers = {}
    if os.environ.get("API_BEARER_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["API_BEARER_TOKEN"]
    if os.environ.get("API_KEY"):
        headers[os.environ.get("API_KEY_HEADER", "X-API-Key")] = os.environ["API_KEY"]
    return headers


async def _call_api(tool: dict, args: dict) -> str:
    if not BASE_URL:
        return "Error: API_BASE_URL is not set. Export it or edit BASE_URL in server.py."

    path, query, headers = tool["path"], {}, _auth_headers()
    for p in tool["params"]:
        if p["name"] not in args:
            continue
        value = args[p["name"]]
        if p["in"] == "path":
            path = path.replace("{" + p["name"] + "}", quote(str(value), safe=""))
        elif p["in"] == "query":
            query[p["name"]] = value
        elif p["in"] == "header":
            headers[p["name"]] = str(value)

    if "{" in path:
        return f"Error: missing path parameter in {path}"

    kwargs = {}
    body = tool.get("body")
    if body and body["prop"] in args:
        if body["kind"] == "form":
            kwargs["data"] = args[body["prop"]]
        else:
            kwargs["json"] = args[body["prop"]]

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.request(tool["method"], BASE_URL + path, params=query, headers=headers, **kwargs)
    except httpx.HTTPError as exc:
        return f"Request failed: {exc!r}"

    try:
        text = json.dumps(resp.json(), indent=2)
    except ValueError:
        text = resp.text
    return f"HTTP {resp.status_code}\\n{text}"


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(name=t["name"], description=t["description"], inputSchema=t["inputSchema"])
        for t in TOOLS
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict | None) -> list[types.TextContent]:
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        raise ValueError(f"Unknown tool: {name}")
    return [types.TextContent(type="text", text=await _call_api(tool, arguments or {}))]


async def main() -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
'''


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-") or "api"


def _python_files(title: str, base_url: str, ops: list[dict], server_name: str) -> dict[str, str]:
    tools = [
        {
            "name": o["id"],
            "description": o["description"],
            "method": o["method"],
            "path": o["path"],
            "params": o["params"],
            "body": o["body"],
            "inputSchema": o["input_schema"],
        }
        for o in ops
    ]
    server_py = (
        PY_SERVER_TEMPLATE.replace("__TITLE__", title.replace('"""', "'''"))
        .replace("__BASE_URL__", repr(base_url))
        .replace("__SERVER_NAME__", repr(server_name))
        .replace("__TOOLS__", pprint.pformat(tools, width=100, sort_dicts=False))
    )

    rows = "\n".join(f"| `{o['id']}` | `{o['method']}` | `{o['path']}` | {o['summary'].replace('|', '/')} |" for o in ops)
    readme = f"""# {title} - MCP Server

Auto-generated MCP (Model Context Protocol) server exposing **{len(ops)}** API operation(s) as tools.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python server.py
```

Requires Python 3.10+.

## Configuration (environment variables)

| Variable | Purpose | Default |
|---|---|---|
| `API_BASE_URL` | Base URL of the target API | `{base_url or '(none - must be set)'}` |
| `API_BEARER_TOKEN` | Sent as `Authorization: Bearer <token>` | unset |
| `API_KEY` | API key value | unset |
| `API_KEY_HEADER` | Header name used for `API_KEY` | `X-API-Key` |
| `API_TIMEOUT` | Request timeout in seconds | `30` |

## Use with Claude Desktop

Add to `claude_desktop_config.json`:

```json
{{
  "mcpServers": {{
    "{server_name}": {{
      "command": "python",
      "args": ["/absolute/path/to/server.py"],
      "env": {{
        "API_BASE_URL": "{base_url or 'https://api.example.com'}",
        "API_BEARER_TOKEN": "your-token"
      }}
    }}
  }}
}}
```

Test interactively with the MCP Inspector: `npx @modelcontextprotocol/inspector python server.py`

## Tools

| Tool | Method | Path | Description |
|---|---|---|---|
{rows}
"""
    return {"server.py": server_py, "requirements.txt": "mcp>=1.2.0,<2\nhttpx>=0.27\n", "README.md": readme}


LANGUAGES: dict[str, Callable] = {"python": _python_files}


def generate(language: str, title: str, base_url: str, ops: list[dict], server_name: str) -> dict[str, str]:
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported language '{language}'. Available: {', '.join(LANGUAGES)}")
    return LANGUAGES[language](title, base_url, ops, server_name)
