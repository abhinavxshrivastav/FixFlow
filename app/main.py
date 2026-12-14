"""REST API (Stage 4): POST /v1/troubleshoot, GET /health, GET /v1/devices.

POST /v1/troubleshoot also takes an optional "device" (a device-type id from GET /v1/devices, e.g. "washer");
without it the device is detected from the complaint. meta.device / meta.device_group report which was used.

Always answers with JSON. Bad input -> 400/422 with the normal envelope and meta.fallback="invalid_request";
unexpected errors -> 500 with meta.fallback="internal_error". /health is 503 until the catalog index,
embedding model and cache are loaded.
"""
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from . import catalog, devices, embed, pipeline, i18n

log = logging.getLogger("troubleshoot")
STATE = {"ready": False, "started": None}
UI_DIR = Path(__file__).resolve().parents[1] / "ui"


def _error_envelope(query: str, fallback: str, t0: float) -> dict:
    return {"query": query, "query_variations": [], "response": {"contexts": []},
            "meta": {"latency_ms": int((time.perf_counter() - t0) * 1000), "cache_hit": False,
                     "model": pipeline.MODEL_NAME, "cost_usd": 0.0, "fallback": fallback}}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    t = time.perf_counter()
    embed.warmup()
    catalog.get()
    pipeline.get_cache()
    STATE.update(ready=True, started=round(time.perf_counter() - t, 2))
    log.info("ready in %ss", STATE["started"])
    yield


app = FastAPI(title="Smart Guided Troubleshooting Engine", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    if not STATE["ready"]:
        return JSONResponse({"status": "starting"}, status_code=503)
    return {"status": "ok"}


@app.post("/v1/troubleshoot")
async def troubleshoot(request: Request):
    t0 = time.perf_counter()
    try:
        body = json.loads(await request.body() or b"{}")
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JSONResponse(_error_envelope("", "invalid_request", t0), status_code=400)
    if not isinstance(body, dict) or not isinstance(body.get("query"), str) or not body["query"].strip():
        q = body.get("query") if isinstance(body, dict) and isinstance(body.get("query"), str) else ""
        return JSONResponse(_error_envelope(q, "invalid_request", t0), status_code=422)
    siis = body.get("siis_response")
    if siis is not None and not isinstance(siis, (str, dict)):
        siis = json.dumps(siis)
    device = body.get("device")
    if device is not None and (not isinstance(device, str) or devices.get(device) is None):
        return JSONResponse(_error_envelope(body["query"], "invalid_request", t0), status_code=422)
    lang = body.get("lang")
    if lang is not None and lang not in i18n.LANGS:
        return JSONResponse(_error_envelope(body["query"], "invalid_request", t0), status_code=422)
    debug = request.query_params.get("debug", "").lower() in ("1", "true", "yes")
    try:
        return JSONResponse(pipeline.troubleshoot(body["query"], siis, debug=debug, device=device, lang=lang))
    except Exception:  # never leak a stack trace or a non-JSON body
        log.exception("pipeline failure")
        return JSONResponse(_error_envelope(body["query"], "internal_error", t0), status_code=500)


@app.get("/v1/devices")
def list_devices():
    """Supported device types and their groups; pass an id as "device" to POST /v1/troubleshoot."""
    from . import kb
    cat = catalog.get()
    counts = kb.article_counts()
    return {"default": devices.default().id,
            "devices": [{"id": d.id, "name": d.noun, "short": d.short, "group": d.group, "has_actions": cat.has_group(d.group),
                         "articles": counts.get(d.group, 0)} for d in devices.all_devices()]}


@app.get("/v1/kb/search")
def kb_search(q: str = "", device: str = ""):
    """Demo helper (not part of the Theme 02 contract): best-matching knowledge-base articles for a complaint,
    only among articles for the complaint's device group."""
    from . import kb
    if not q.strip():
        return {"results": []}
    q = q[:2000]
    in_lang = i18n.detect_lang(q)
    q_en = i18n.understand(q, in_lang)[0] if in_lang != "en" else q      # Hindi / Hinglish: search with the English pivot
    dt, source = devices.resolve_with_source(q_en, device or None)
    results = kb.search(q_en, group=dt.group)
    if in_lang != "en":
        for r in results:
            r["title_hi"] = i18n.stored_translation(r["title"]) or r["title"]
    return {"device": dt.id, "device_group": dt.group, "device_source": source, "input_lang": in_lang, "query_en": q_en,
            "results": results}


@app.get("/v1/samples")
def samples():
    """Demo helper (not part of the Theme 02 contract): official input lines with their reference texts."""
    from . import kit
    out = []
    for q in kit.input_queries():
        row = kit.match_siis(q)
        out.append({"id": (row or {}).get("id"), "query": q, "siis_response": (row or {}).get("siis_response")})
    # our TV / washing machine complaints (no article: the UI finds it in the knowledge base); appended so the
    # official samples keep their indices (?sample=N demo links)
    d4 = Path(__file__).resolve().parents[1] / "eval" / "datasets" / "d4_devices.json"
    if d4.exists():
        for c in json.loads(d4.read_text(encoding="utf-8"))["dev"]:
            out.append({"id": None, "device": c["device"], "query": c["query"], "siis_response": None})
    d5 = Path(__file__).resolve().parents[1] / "eval" / "datasets" / "d5_hindi.json"
    if d5.exists():                              # Hindi / Hinglish complaints (dev set)
        for c in json.loads(d5.read_text(encoding="utf-8"))["dev"]:
            if c["lang"] == "hi" or any(w in c["query"] for w in (" nahi ", " hai")):
                out.append({"id": None, "device": "hindi" if c["lang"] == "hi" else "hinglish", "query": c["query"], "siis_response": None})
    for name in ("d7_appliances.json", "d8_oven_ac.json"):   # fridge, dishwasher, microwave, oven, AC (dev, English)
        p = Path(__file__).resolve().parents[1] / "eval" / "datasets" / name
        if p.exists():
            for c in json.loads(p.read_text(encoding="utf-8"))["dev"]:
                if c["articles"] and not c.get("lang"):
                    out.append({"id": None, "device": c["device"], "query": c["query"], "siis_response": None})
    return {"samples": out}


@app.get("/")
def root():
    index = UI_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"service": "Smart Guided Troubleshooting Engine", "endpoints": ["POST /v1/troubleshoot", "GET /health", "GET /docs"]}
