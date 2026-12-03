# mcp_client.py
# A small, dependency-light MCP (Model Context Protocol) client.
# Supports:
#   - "http"  : Streamable HTTP servers, e.g. http://127.0.0.1:8765/mcp
#   - "stdio" : local servers started as a command, e.g. python example_mcp_server.py --stdio
# Speaks plain JSON-RPC 2.0: initialize -> tools/list -> tools/call.

import itertools
import json
import os
import queue
import shlex
import subprocess
import threading
import time

import httpx

PROTOCOL = "2025-06-18"


class MCPError(Exception):
    pass


class _HTTP:
    def __init__(self, url, auth=None):
        self.url = url
        self.session = None
        self.version = None
        self.headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if auth:
            self.headers["Authorization"] = auth
        self.client = httpx.Client(timeout=30, follow_redirects=True)

    def _post(self, payload):
        h = dict(self.headers)
        if self.session:
            h["Mcp-Session-Id"] = self.session
        if self.version and payload.get("method") != "initialize":
            h["MCP-Protocol-Version"] = self.version
        try:
            r = self.client.post(self.url, json=payload, headers=h)
        except httpx.HTTPError as e:
            raise MCPError(f"Cannot reach MCP server: {e}")
        if r.status_code >= 400:
            raise MCPError(f"MCP server returned HTTP {r.status_code}: {r.text[:200]}")
        sid = r.headers.get("mcp-session-id")
        if sid:
            self.session = sid
        return r

    def request(self, rid, method, params):
        r = self._post({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        msgs = []
        if "text/event-stream" in r.headers.get("content-type", ""):
            for block in r.text.replace("\r\n", "\n").split("\n\n"):
                data = "\n".join(l[5:].lstrip() for l in block.split("\n") if l.startswith("data:"))
                if data.strip():
                    try:
                        msgs.append(json.loads(data))
                    except ValueError:
                        pass
        else:
            try:
                body = r.json()
            except ValueError:
                raise MCPError("MCP server did not return JSON")
            msgs = body if isinstance(body, list) else [body]
        for m in msgs:
            if isinstance(m, dict) and m.get("id") == rid and ("result" in m or "error" in m):
                return m
        raise MCPError("No response received from MCP server")

    def notify(self, method, params=None):
        self._post({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def close(self):
        try:
            if self.session:
                self.client.delete(self.url, headers={**self.headers, "Mcp-Session-Id": self.session})
        except Exception:
            pass
        self.client.close()


class _Stdio:
    def __init__(self, command):
        args = shlex.split(command, posix=(os.name != "nt"))
        if not args:
            raise MCPError("Empty command")
        try:
            self.proc = subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", bufsize=1,
            )
        except OSError as e:
            raise MCPError(f"Could not start command: {e}")
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.strip()
            if line:
                try:
                    self.q.put(json.loads(line))
                except ValueError:
                    pass
        self.q.put(None)

    def _send(self, obj):
        try:
            self.proc.stdin.write(json.dumps(obj) + "\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise MCPError(f"Cannot write to MCP server process: {e}")

    def request(self, rid, method, params, timeout=30):
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise MCPError("MCP server timed out")
            try:
                m = self.q.get(timeout=remaining)
            except queue.Empty:
                raise MCPError("MCP server timed out")
            if m is None:
                raise MCPError("MCP server process exited")
            if m.get("id") == rid and ("result" in m or "error" in m):
                return m

    def notify(self, method, params=None):
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def close(self):
        try:
            self.proc.terminate()
        except Exception:
            pass


class MCPClient:
    def __init__(self, kind, target, auth=None):
        self.kind, self.target = kind, target
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.tools = []
        self.server_info = {}
        if kind == "http":
            self.t = _HTTP(target, auth)
        elif kind == "stdio":
            self.t = _Stdio(target)
        else:
            raise MCPError("kind must be 'http' or 'stdio'")

    def _rpc(self, method, params=None):
        with self._lock:
            resp = self.t.request(next(self._ids), method, params)
        if "error" in resp:
            err = resp["error"]
            raise MCPError(f"{method}: {err.get('message', err) if isinstance(err, dict) else err}")
        return resp.get("result", {})

    def connect(self):
        try:
            res = self._rpc("initialize", {
                "protocolVersion": PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "tiny-llm-studio", "version": "1.0"},
            })
            self.server_info = res.get("serverInfo", {})
            if isinstance(self.t, _HTTP):
                self.t.version = res.get("protocolVersion", PROTOCOL)
            with self._lock:
                self.t.notify("notifications/initialized")
            self.refresh_tools()
        except Exception:
            self.close()
            raise

    def refresh_tools(self):
        tools, cursor = [], None
        while True:
            res = self._rpc("tools/list", {"cursor": cursor} if cursor else {})
            tools += res.get("tools", [])
            cursor = res.get("nextCursor")
            if not cursor:
                break
        self.tools = tools
        return tools

    def call_tool(self, name, arguments):
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        parts = []
        for item in res.get("content", []):
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(f"[{item.get('type', 'unknown')} content]")
        if not parts and res.get("structuredContent") is not None:
            parts.append(json.dumps(res["structuredContent"]))
        return "\n".join(parts) or "(tool returned no output)", bool(res.get("isError"))

    def close(self):
        try:
            self.t.close()
        except Exception:
            pass
