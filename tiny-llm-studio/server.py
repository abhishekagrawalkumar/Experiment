# server.py
# Run:  python server.py     then open http://localhost:8000

import difflib
import json
import re
import threading
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

import llm
from mcp_client import MCPClient, MCPError

BASE = Path(__file__).parent
CKPT = BASE / "saved_model" / "model.pt"

app = FastAPI(title="Tiny LLM Studio")

S = {
    "status": "idle",  # idle | training | ready | error
    "step": 0, "total": 0, "loss": None, "losses": [], "error": None, "examples": 0,
    "model": None, "tok": None, "info": None,
    "mcp": None,
}


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def _train_job(pairs, cfg):
    def progress(step, total, loss):
        S["step"], S["total"], S["loss"] = step, total, round(loss, 4)
        S["losses"].append(round(loss, 4))

    try:
        model, tok, info = llm.train_model(pairs, cfg, progress)
        llm.save_checkpoint(CKPT, model, tok, info)
        S.update(model=model, tok=tok, info=info, status="ready")
    except Exception as e:  # noqa
        S.update(status="error", error=str(e))


@app.post("/api/train")
async def train(
    file: UploadFile = File(...),
    steps: int = Form(3000),
    embedding_dim: int = Form(64),
    n_heads: int = Form(4),
    n_layers: int = Form(3),
    lr: float = Form(1e-3),
    batch_size: int = Form(32),
):
    if S["status"] == "training":
        raise HTTPException(409, "Training is already running.")
    raw = await file.read()
    try:
        pairs = llm.parse_dataset(file.filename or "data.txt", raw)
    except Exception as e:
        raise HTTPException(400, f"Could not read the dataset: {e}")
    if embedding_dim % n_heads:
        raise HTTPException(400, "Embedding size must be divisible by the number of heads.")

    cfg = dict(steps=steps, embedding_dim=embedding_dim, n_heads=n_heads, n_layers=n_layers, lr=lr, batch_size=batch_size)
    S.update(status="training", step=0, total=steps, loss=None, losses=[], error=None,
             examples=len(pairs), model=None, tok=None, info=None)
    threading.Thread(target=_train_job, args=(pairs, cfg), daemon=True).start()
    return {"ok": True, "examples": len(pairs)}


@app.post("/api/load-saved")
def load_saved():
    if not CKPT.exists():
        raise HTTPException(404, "No saved model found.")
    model, tok, info = llm.load_checkpoint(CKPT)
    S.update(model=model, tok=tok, info=info, status="ready", error=None)
    return {"ok": True}


@app.post("/api/reset")
def reset():
    if S["status"] == "training":
        raise HTTPException(409, "Wait for training to finish.")
    S.update(status="idle", model=None, tok=None, info=None, error=None, losses=[], step=0, loss=None)
    return {"ok": True}


@app.get("/api/sample-dataset")
def sample_dataset():
    return FileResponse(BASE / "sample_dataset.jsonl", filename="sample_dataset.jsonl")


# ----------------------------------------------------------------------------
# Status
# ----------------------------------------------------------------------------
def _mcp_status():
    m = S["mcp"]
    if not m:
        return {"connected": False, "tools": []}
    return {
        "connected": True, "kind": m.kind, "target": m.target,
        "server": (m.server_info or {}).get("name", ""),
        "tools": [{"name": t["name"], "description": t.get("description", ""),
                   "schema": t.get("inputSchema", {})} for t in m.tools],
    }


@app.get("/api/status")
def status():
    return {
        "status": S["status"], "step": S["step"], "total": S["total"], "loss": S["loss"],
        "losses": S["losses"][-400:], "error": S["error"], "examples": S["examples"],
        "info": S["info"], "has_saved": CKPT.exists(), "mcp": _mcp_status(),
    }


# ----------------------------------------------------------------------------
# MCP
# ----------------------------------------------------------------------------
class MCPConnectReq(BaseModel):
    kind: str
    target: str
    auth: Optional[str] = None


@app.post("/api/mcp/connect")
def mcp_connect(req: MCPConnectReq):
    if not req.target.strip():
        raise HTTPException(400, "Enter a server URL or command.")
    if S["mcp"]:
        S["mcp"].close()
        S["mcp"] = None
    try:
        client = MCPClient(req.kind, req.target.strip(), (req.auth or "").strip() or None)
        client.connect()
    except MCPError as e:
        raise HTTPException(400, str(e))
    S["mcp"] = client
    return _mcp_status()


@app.post("/api/mcp/disconnect")
def mcp_disconnect():
    if S["mcp"]:
        S["mcp"].close()
        S["mcp"] = None
    return {"ok": True}


def _norm(s):
    return re.sub(r"[\s_\-]", "", s.lower())


def match_tool(name, tools):
    for t in tools:
        if _norm(t["name"]) == _norm(name):
            return t
    close = difflib.get_close_matches(_norm(name), [_norm(t["name"]) for t in tools], n=1, cutoff=0.8)
    if close:
        return next(t for t in tools if _norm(t["name"]) == close[0])
    return None


NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def fill_arguments(tool, message):
    """Fill the tool's arguments from the user's message using its JSON schema."""
    schema = tool.get("inputSchema") or {}
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    nums = NUM_RE.findall(message)
    quoted = [a or b for a, b in re.findall(r'"([^"]+)"|“([^”]+)”', message)]
    text = quoted[0] if quoted else NUM_RE.sub("", message).strip()

    args, ni = {}, 0
    for name, spec in props.items():
        t = spec.get("type")
        if t in ("number", "integer"):
            if ni < len(nums):
                v = float(nums[ni])
                args[name] = int(v) if (t == "integer" or v.is_integer()) else v
                ni += 1
        elif t == "string":
            if text:
                args[name] = text
    missing = [r for r in required if r not in args]
    return args, missing


# ----------------------------------------------------------------------------
# Chat
# ----------------------------------------------------------------------------
class ChatReq(BaseModel):
    message: str
    temperature: float = 0.4


def run_tool(tool_name, message, explicit_args=None):
    mcp = S["mcp"]
    if mcp is None:
        return {"reply": f"I wanted to use the tool \"{tool_name}\", but no MCP server is connected. "
                         f"Connect one in the sidebar and ask again.",
                "tool": {"name": tool_name, "status": "no_server"}}
    tool = match_tool(tool_name, mcp.tools)
    if tool is None:
        return {"reply": f"I wanted to use a tool called \"{tool_name}\", but the connected server doesn't have it.",
                "tool": {"name": tool_name, "status": "unknown"}}
    if explicit_args is not None:
        args, missing = explicit_args, []
    else:
        args, missing = fill_arguments(tool, message)
    if missing:
        return {"reply": f"I need a value for: {', '.join(missing)}. Try rephrasing, e.g. with numbers or text in \"quotes\".",
                "tool": {"name": tool["name"], "arguments": args, "status": "missing_args"}}
    try:
        result, is_error = mcp.call_tool(tool["name"], args)
    except MCPError as e:
        return {"reply": f"The tool call failed: {e}", "tool": {"name": tool["name"], "arguments": args, "status": "error"}}
    return {"reply": result,
            "tool": {"name": tool["name"], "arguments": args, "result": result,
                     "status": "error" if is_error else "ok"}}


@app.post("/api/chat")
def chat(req: ChatReq):
    if S["status"] != "ready" or S["model"] is None:
        raise HTTPException(400, "Train or load a model first.")
    msg = req.message.strip()
    if not msg:
        raise HTTPException(400, "Empty message.")

    # Manual commands: "/tools" and "/tool name {json}"
    if msg == "/tools":
        tools = S["mcp"].tools if S["mcp"] else []
        if not tools:
            return {"reply": "No MCP tools available. Connect a server first."}
        return {"reply": "Available tools:\n" + "\n".join(f"- {t['name']}: {t.get('description', '')}" for t in tools)}
    if msg.startswith("/tool "):
        parts = msg[6:].strip().split(None, 1)
        try:
            args = json.loads(parts[1]) if len(parts) > 1 else {}
        except ValueError:
            return {"reply": "Arguments must be valid JSON, e.g. /tool add_numbers {\"a\": 2, \"b\": 3}"}
        return run_tool(parts[0], msg, args)

    model, tok, info = S["model"], S["tok"], S["info"]
    prompt = llm.build_prompt(tok, msg, info["block_size"])
    out = model.generate(prompt, temperature=req.temperature)
    kind, value = llm.interpret(tok, out)
    if kind == "call":
        return run_tool(value, msg)
    return {"reply": value or "I'm not sure how to answer that yet. Try adding more examples like it to your dataset."}


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


if __name__ == "__main__":
    print("Open http://localhost:8000 in your browser")
    uvicorn.run(app, host="127.0.0.1", port=8000)
