# example_mcp_server.py
# A tiny MCP server (standard library only) so you can test tool calling right away.
#
#   HTTP  : python example_mcp_server.py            -> connect with http://127.0.0.1:8765/mcp
#   stdio : python example_mcp_server.py --stdio    -> connect with command "python example_mcp_server.py --stdio"
#
# Tools: get_time, add_numbers, multiply_numbers, reverse_text

import json
import sys
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

NUM2 = {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}

TOOLS = [
    {"name": "get_time", "description": "Get the current local date and time.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "add_numbers", "description": "Add two numbers.", "inputSchema": NUM2},
    {"name": "multiply_numbers", "description": "Multiply two numbers.", "inputSchema": NUM2},
    {"name": "reverse_text", "description": "Reverse a piece of text.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
]


def fmt(x):
    return str(int(x)) if float(x).is_integer() else str(x)


def run_tool(name, args):
    if name == "get_time":
        return datetime.now().strftime("It is %A, %d %B %Y, %I:%M %p")
    if name == "add_numbers":
        return f"{fmt(args['a'])} + {fmt(args['b'])} = {fmt(args['a'] + args['b'])}"
    if name == "multiply_numbers":
        return f"{fmt(args['a'])} x {fmt(args['b'])} = {fmt(args['a'] * args['b'])}"
    if name == "reverse_text":
        return str(args["text"])[::-1]
    raise KeyError(name)


def handle(msg):
    """Return a JSON-RPC response dict, or None for notifications."""
    method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if mid is None:
        return None
    ok = lambda r: {"jsonrpc": "2.0", "id": mid, "result": r}
    err = lambda c, m: {"jsonrpc": "2.0", "id": mid, "error": {"code": c, "message": m}}

    if method == "initialize":
        return ok({"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                   "capabilities": {"tools": {}}, "serverInfo": {"name": "example-server", "version": "1.0"}})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": TOOLS})
    if method == "tools/call":
        try:
            text = run_tool(params.get("name"), params.get("arguments") or {})
            return ok({"content": [{"type": "text", "text": text}], "isError": False})
        except KeyError as e:
            return err(-32602, f"Unknown tool or missing argument: {e}")
        except Exception as e:
            return ok({"content": [{"type": "text", "text": f"Error: {e}"}], "isError": True})
    return err(-32601, f"Method not found: {method}")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            msg = json.loads(body)
        except ValueError:
            self.send_response(400)
            self.end_headers()
            return
        resp = handle(msg)
        if resp is None:
            self.send_response(202)
            self.end_headers()
            return
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        if msg.get("method") == "initialize":
            self.send_header("Mcp-Session-Id", uuid.uuid4().hex)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_DELETE(self):
        self.send_response(200)
        self.end_headers()


if __name__ == "__main__":
    if "--stdio" in sys.argv:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            resp = handle(json.loads(line))
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    else:
        print("Example MCP server listening on http://127.0.0.1:8765/mcp  (Ctrl+C to stop)")
        HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
