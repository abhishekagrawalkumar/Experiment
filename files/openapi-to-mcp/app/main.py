import io
import json
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from .generator import LANGUAGES, generate, slugify
from .parser import SpecError, extract_operations, get_base_url, load_spec

MAX_BYTES = 10 * 1024 * 1024
ALLOWED_EXT = (".json", ".yaml", ".yml")

app = FastAPI(title="OpenAPI to MCP Converter")


async def _read_spec(file: UploadFile) -> tuple[dict, str]:
    if not (file.filename or "").lower().endswith(ALLOWED_EXT):
        raise HTTPException(400, "Unsupported file type. Use .json, .yaml or .yml.")
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 10 MB.")
    try:
        return load_spec(raw, file.filename), file.filename
    except SpecError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/parse")
async def parse(file: UploadFile = File(...)):
    spec, _ = await _read_spec(file)
    ops = extract_operations(spec)
    info = spec.get("info", {})
    return {
        "title": info.get("title", "API"),
        "version": info.get("version", ""),
        "base_url": get_base_url(spec),
        "languages": list(LANGUAGES),
        "operations": [
            {k: o[k] for k in ("id", "method", "path", "summary", "tags")} for o in ops
        ],
    }


@app.post("/api/generate")
async def generate_server(
    file: UploadFile = File(...),
    selected: str = Form(...),
    language: str = Form("python"),
    base_url: str = Form(""),
):
    spec, _ = await _read_spec(file)
    try:
        wanted = set(json.loads(selected))
    except (ValueError, TypeError):
        raise HTTPException(400, "'selected' must be a JSON list of operation ids.")
    ops = [o for o in extract_operations(spec) if o["id"] in wanted]
    if not ops:
        raise HTTPException(400, "Select at least one API operation.")

    title = spec.get("info", {}).get("title", "API")
    name = slugify(title) + "-mcp"
    try:
        files = generate(language, title, base_url.strip() or get_base_url(spec), ops, name)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname, content in files.items():
            zf.writestr(f"{name}/{fname}", content)
    return Response(
        buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{name}.zip"'},
    )


app.mount("/", StaticFiles(directory=Path(__file__).parent.parent / "static", html=True), name="static")
