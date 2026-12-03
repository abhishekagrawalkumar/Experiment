# Tiny LLM Studio

Train a small GPT-style model from scratch on YOUR dataset (no pretrained weights, no external LLM),
chat with it in the browser, and let it call tools on an MCP server.

## Run

```bash
pip install -r requirements.txt
python server.py
```
Open http://localhost:8000, upload a dataset (or click "Download sample dataset" first), train, then chat.

## Try MCP tools
In a second terminal: `python example_mcp_server.py`
In the web app sidebar: connect to `http://127.0.0.1:8765/mcp`
(or choose "Local command" and use `python example_mcp_server.py --stdio`).
Then ask: "what time is it", "add 12 and 30", "multiply 6 by 7", `reverse "chai"`.

## Dataset format
One user message + the reply you want, per example.
  JSONL : {"user": "hello", "assistant": "Hello! How can I help?"}
  Tool  : {"user": "what time is it", "tool": "get_time"}   (or assistant: "CALL: get_time")
  CSV   : user,assistant
  TXT   : "User: ..." / "Assistant: ..." lines, or alternating lines

## How tool use works
The model learns from your data WHEN to call a tool (it outputs <call> tool_name).
The server then fills the arguments from your message using the tool's JSON schema
(numbers in order, text in "quotes") and calls the MCP server.
Tip: add many phrasings per tool to your dataset.

## Files
transformer_blocks.py  attention / feed-forward / block (your original, improved)
llm.py                 tokenizer, dataset parser, TinyGPT, training, generation
mcp_client.py          MCP client (Streamable HTTP + stdio)
server.py              FastAPI backend
static/index.html      web UI
example_mcp_server.py  demo MCP server
sample_dataset.jsonl   starter dataset
