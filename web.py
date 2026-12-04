"""FastAPI app: chat UI, document upload, and JSON API.

Run:  uvicorn web:app --reload   then open http://127.0.0.1:8000
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import rag

BASE = Path(__file__).parent
PUBLIC_DEMO = rag.PUBLIC_DEMO
# Public demo: no embedder (no Ollama calls) and only the built-in synthetic documents are loaded.
store = rag.VectorStore(embedder=None if PUBLIC_DEMO else rag.OllamaEmbedder())  # semantic search if nomic-embed-text is installed
store.load_from_disk(include_uploads=not PUBLIC_DEMO)

READ_ONLY_DETAIL = "Uploads and deletions are disabled in the public demo."

app = FastAPI(title="RAG Document Assistant", version="2.0.0")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    provider: Optional[str] = None
    k: int = Field(4, ge=1, le=10)
    diagnostics: bool = False
    rewrite: bool = False  # ask the model for related search terms first (one extra call)
    history: List[str] = Field(default_factory=list, max_length=6)  # earlier questions for follow-ups


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (BASE / "templates" / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict:
    if PUBLIC_DEMO:
        semantic = {"model": None, "available": False, "embedded_chunks": 0}
    else:
        embed_status = rag.ollama_status(model=rag.EMBED_MODEL)
        semantic = {
            "model": rag.EMBED_MODEL,
            "available": embed_status["model_installed"],
            "embedded_chunks": store.embedded_chunk_count(),
        }
    return {
        "status": "ok",
        "default_provider": rag.DEFAULT_PROVIDER,
        "providers": provider_status(),
        "documents": len(store.list_documents()),
        "chunks": store.chunk_count(),
        "semantic": semantic,
        "mode": {"public_demo": PUBLIC_DEMO, "uploads_enabled": not PUBLIC_DEMO},
    }


def provider_status() -> dict:
    """Report which providers are usable, without exposing secrets or keys."""
    if PUBLIC_DEMO:
        return {"extractive": {"available": True, "label": "Passages only (no LLM)", "note": ""}}
    ollama = rag.ollama_status()
    if not ollama["reachable"]:
        ollama_note = "Ollama not running"
    elif not ollama["model_installed"]:
        ollama_note = f"run: ollama pull {rag.OLLAMA_MODEL}"
    else:
        ollama_note = ""
    return {
        "extractive": {"available": True, "label": "Passages only (no LLM)", "note": ""},
        "ollama": {
            "available": ollama["reachable"] and ollama["model_installed"],
            "label": f"Ollama · {rag.OLLAMA_MODEL} (local)",
            "note": ollama_note,
        },
        "openai": {
            "available": bool(os.environ.get("OPENAI_API_KEY")),
            "label": f"OpenAI · {rag.OPENAI_MODEL} (optional, paid)",
            "note": "" if os.environ.get("OPENAI_API_KEY") else "set OPENAI_API_KEY to enable",
        },
    }


@app.post("/api/ask")
def ask(body: AskRequest) -> dict:
    provider_name = body.provider or rag.DEFAULT_PROVIDER
    try:
        provider = rag.get_provider(provider_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    try:
        return rag.answer_question(body.question, store, provider, k=body.k, diagnostics=body.diagnostics,
                                   rewrite=body.rewrite and not PUBLIC_DEMO, history=body.history)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/ask")
def ask_get(q: str, k: int = 4, provider: Optional[str] = None, diagnostics: bool = False) -> dict:
    """GET variant kept for curl-friendly testing."""
    return ask(AskRequest(question=q, k=k, provider=provider, diagnostics=diagnostics))


@app.get("/api/documents")
def list_documents() -> dict:
    return {"documents": store.list_documents(), "allowed_types": sorted(rag.ALLOWED_EXTENSIONS)}


@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)) -> JSONResponse:
    if PUBLIC_DEMO:
        raise HTTPException(status_code=403, detail=READ_ONLY_DETAIL)
    filename = rag.safe_filename(file.filename or "document")
    if store.is_builtin(filename):
        raise HTTPException(status_code=409, detail="A built-in sample document already uses this name. Rename the file and try again.")
    data = await file.read(rag.MAX_UPLOAD_BYTES + 1)
    try:
        text = rag.extract_text(filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    rag.UPLOAD_DIR.mkdir(exist_ok=True)
    (rag.UPLOAD_DIR / filename).write_bytes(data)
    chunks = store.add_document(filename, text)
    return JSONResponse({"name": filename, "chunks": chunks}, status_code=201)


@app.delete("/api/documents/{name}")
def delete_document(name: str) -> dict:
    if PUBLIC_DEMO:
        raise HTTPException(status_code=403, detail=READ_ONLY_DETAIL)
    name = rag.safe_filename(name)
    if store.is_builtin(name):
        raise HTTPException(status_code=403, detail="Built-in sample documents cannot be removed.")
    if not store.remove_document(name):
        raise HTTPException(status_code=404, detail="Document not found.")
    upload = rag.UPLOAD_DIR / name
    if upload.exists():
        upload.unlink()
    return {"deleted": name}
