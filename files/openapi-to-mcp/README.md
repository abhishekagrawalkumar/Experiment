# OpenAPI to MCP converter

Upload an OpenAPI 3.x / Swagger 2.0 file (.json, .yaml, .yml), pick the operations you want,
choose a language (Python for now) and download a zip with `server.py`, `requirements.txt` and `README.md`.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000

## API

- `POST /api/parse` (multipart `file`) -> title, base_url, languages, operations
- `POST /api/generate` (multipart `file`, `selected` = JSON list of operation ids, `language`, `base_url`) -> zip

## Add a language

Write a function in `app/generator.py` returning `{filename: content}` and register it in `LANGUAGES`.
