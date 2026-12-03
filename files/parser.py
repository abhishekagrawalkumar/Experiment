"""Parse OpenAPI 3.x / Swagger 2.0 specs into a flat list of operations."""
import json
import re
from typing import Any

import yaml

HTTP_METHODS = ("get", "post", "put", "patch", "delete", "head", "options")
SKIP_HEADERS = {"authorization", "content-type", "accept"}
DROP_SCHEMA_KEYS = {"xml", "externalDocs", "example", "examples", "discriminator"}


class SpecError(ValueError):
    pass


def load_spec(raw: bytes, filename: str) -> dict:
    text = raw.decode("utf-8-sig", errors="replace")
    try:
        if filename.lower().endswith(".json"):
            spec = json.loads(text)
        else:
            spec = yaml.safe_load(text)
    except Exception as exc:
        raise SpecError(f"Could not parse {filename}: {exc}")
    if not isinstance(spec, dict) or not ("openapi" in spec or "swagger" in spec):
        raise SpecError("This doesn't look like an OpenAPI or Swagger document (missing 'openapi' or 'swagger' field).")
    if not isinstance(spec.get("paths"), dict) or not spec["paths"]:
        raise SpecError("The spec has no 'paths' to convert.")
    return spec


def _resolve_ref(spec: dict, ref: str) -> Any:
    node: Any = spec
    for part in ref[2:].split("/"):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    return node


def deref(spec: dict, node: Any, seen: tuple = (), depth: int = 0) -> Any:
    """Inline local $refs; guards against recursive schemas."""
    if depth > 30:
        return {}
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            if not ref.startswith("#/"):
                return {}
            if ref in seen:
                return {"type": "object", "description": f"(recursive reference to {ref.split('/')[-1]})"}
            try:
                return deref(spec, _resolve_ref(spec, ref), seen + (ref,), depth + 1)
            except (KeyError, TypeError):
                return {}
        return {k: deref(spec, v, seen, depth + 1) for k, v in node.items() if k not in DROP_SCHEMA_KEYS}
    if isinstance(node, list):
        return [deref(spec, v, seen, depth + 1) for v in node]
    return node


def get_base_url(spec: dict) -> str:
    if "openapi" in spec:
        servers = spec.get("servers") or []
        if servers and isinstance(servers[0], dict):
            url = servers[0].get("url", "")
            for key, var in (servers[0].get("variables") or {}).items():
                url = url.replace("{" + key + "}", str(var.get("default", "")))
            return url.rstrip("/")
        return ""
    host = spec.get("host", "")
    if not host:
        return ""
    scheme = (spec.get("schemes") or ["https"])[0]
    return f"{scheme}://{host}{spec.get('basePath', '')}".rstrip("/")


def _tool_name(op: dict, method: str, path: str) -> str:
    raw = op.get("operationId") or f"{method}_{path}"
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_")
    return (name or f"{method}_operation")[:64]


def _param_schema(p: dict) -> dict:
    if isinstance(p.get("schema"), dict):
        schema = dict(p["schema"])
    else:  # Swagger 2.0 style
        schema = {k: p[k] for k in ("type", "format", "items", "enum", "default") if k in p}
    schema.setdefault("type", "string")
    if p.get("description"):
        schema["description"] = p["description"]
    return schema


def extract_operations(spec: dict) -> list[dict]:
    is_v3 = "openapi" in spec
    ops: list[dict] = []
    used: set[str] = set()

    for path, item in spec["paths"].items():
        if not isinstance(item, dict):
            continue
        item = deref(spec, item)
        shared = item.get("parameters", [])
        for method in HTTP_METHODS:
            op = item.get(method)
            if not isinstance(op, dict):
                continue

            merged: dict[tuple, dict] = {}
            for p in list(shared) + list(op.get("parameters", [])):
                if isinstance(p, dict) and "name" in p and "in" in p:
                    merged[(p["name"], p["in"])] = p

            props: dict[str, Any] = {}
            required: list[str] = []
            params: list[dict] = []
            form_props: dict[str, Any] = {}
            body = None

            for (name, loc), p in merged.items():
                if loc in ("path", "query", "header"):
                    if loc == "header" and name.lower() in SKIP_HEADERS:
                        continue
                    props[name] = _param_schema(p)
                    params.append({"name": name, "in": loc})
                    if p.get("required") or loc == "path":
                        required.append(name)
                elif loc == "body":  # Swagger 2.0
                    body = {"kind": "json", "schema": p.get("schema", {}), "required": bool(p.get("required"))}
                elif loc == "formData":
                    form_props[name] = _param_schema(p)

            if is_v3 and isinstance(op.get("requestBody"), dict):
                content = op["requestBody"].get("content", {})
                if "application/json" in content:
                    body = {"kind": "json", "schema": content["application/json"].get("schema", {}),
                            "required": bool(op["requestBody"].get("required"))}
                elif content:
                    ctype = next(iter(content))
                    body = {"kind": "form" if "form" in ctype else "json",
                            "schema": content[ctype].get("schema", {}),
                            "required": bool(op["requestBody"].get("required"))}
            if form_props:
                body = {"kind": "form", "schema": {"type": "object", "properties": form_props}, "required": False}

            body_meta = None
            if body is not None:
                prop = "request_body" if "body" in props else "body"
                schema = dict(body["schema"] or {"type": "object"})
                schema.setdefault("description", "Request body")
                props[prop] = schema
                if body["required"]:
                    required.append(prop)
                body_meta = {"prop": prop, "kind": body["kind"]}

            name = _tool_name(op, method, path)
            base, n = name, 2
            while name in used:
                name = f"{base[:60]}_{n}"
                n += 1
            used.add(name)

            summary = op.get("summary") or ""
            desc = " - ".join(x.strip() for x in (summary, op.get("description") or "") if x and x.strip())
            desc = (desc or f"{method.upper()} {path}")[:1000]

            ops.append({
                "id": name,
                "method": method.upper(),
                "path": path,
                "summary": summary or f"{method.upper()} {path}",
                "description": desc,
                "tags": op.get("tags") or [],
                "params": params,
                "body": body_meta,
                "input_schema": {"type": "object", "properties": props, "required": sorted(set(required))},
            })
    return ops
