# RAG Document Assistant

Upload PDF, TXT, or Markdown files and ask questions about them. Answers cite the passages they came from. Questions the documents can't answer are flagged instead of guessed.

Runs fully locally by default: answers come from a free local model (**Ollama**, `gemma3:4b`). If Ollama is not running, it falls back to showing the matching passages. **OpenAI** is an optional paid provider.

## Live demo vs. full app

- **[Live demo](https://rag-document-assistant-np94.onrender.com/)** is a read-only public copy (`PUBLIC_DEMO=true`, `LLM_PROVIDER=extractive`). It answers only from three built-in synthetic sample documents, returns passages with citations, and calls no AI model. Uploads and deletes return 403. It runs on Render's free tier, so the first visit after idle may take a minute to wake up.
- **Full app** (this repository, run locally) adds document upload, local Ollama answers with `gemma3:4b`, and optional embeddings. Private documents stay on your machine.

## Architecture

```
            ┌──────────── Ingestion ────────────┐
 PDF/TXT/MD → extract text → chunk (120 words, 30 overlap) → BM25 index ─┐
                                                                             ▼
            ┌──────────── Query ────────────────┐              in-memory index
 question  → BM25 scores (+ optional nomic-embed-text) ◄────────────────┘
                 │
                 ▼  gate: rare query term matched, or embedding ≥ EMBED_MIN_SCORE?
                    no → "not found in documents"
 ┌──────────── Answer provider ─────────────┐
 │ ollama  (default, local, gemma3:4b)       │ → cited answer [1], [2]
 │ extractive (fallback, no LLM)             │ → passages with citations
 │ openai  (needs OPENAI_API_KEY)            │ → cited answer [1], [2]
 └───────────────────────────────────────────┘
                 │  provider error? → falls back to passages and shows the warning
                 ▼
     FastAPI (web.py) → chat UI (templates/, static/) and JSON API
```

| File | Purpose |
| --- | --- |
| `rag.py` | Text extraction, chunking, vector index, providers, pipeline, CLI |
| `web.py` | FastAPI app: chat UI, document upload, JSON API |
| `templates/index.html`, `static/` | Responsive chat interface (light and dark) |
| `eval.py`, `eval_questions.json` | Retrieval, grounding, and answer evaluation |
| `docs/` | Built-in sample documents |

## Setup

Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the web app

```bash
uvicorn web:app --reload
```

Open http://127.0.0.1:8000. Upload a document with the sidebar button or drag-and-drop it. Choose a model from the dropdown. Uploads are stored in `uploads/` (git-ignored) and reloaded on restart.

`uvicorn` binds to 127.0.0.1 by default, so only your machine can reach it. Do not bind it to a public address without adding authentication first (see Deploy).

## Run with Docker

Docker was not installed on the machine where this was developed, so these steps have **not been run**.

```bash
# 1. Ollama on the host, reachable from the container (listens on all interfaces; use a trusted network)
OLLAMA_HOST=0.0.0.0 ollama serve
# 2. Build and run the app, published to localhost only
docker build -t rag-document-assistant .
docker run --rm -p 127.0.0.1:8000:8000 rag-document-assistant
```

Open http://127.0.0.1:8000. `.dockerignore` excludes `uploads/`, PDFs, `.venv/`, and `.env`, so private documents are not baked into the image. Uploads made in the container disappear when it stops unless you mount a volume (`-v "$PWD/uploads:/app/uploads"`). To use OpenAI instead, pass `-e OPENAI_API_KEY` (optional, paid).

### JSON API

| Method | Path | Description |
| --- | --- | --- |
| GET | `/api/health` | Providers available and document counts. No secrets. |
| POST | `/api/ask` | Body `{"question": "...", "provider": "ollama", "k": 4}` |
| GET | `/api/ask?q=...&k=4` | Same as POST, for curl testing |
| GET | `/api/documents` | List loaded documents |
| POST | `/api/documents` | Upload a PDF, TXT, or MD file (multipart `file`, 5 MB max). Returns 400 for unsupported, unreadable, or empty files, and 409 if the name matches a sample document. Re-uploading the same name replaces the earlier version. |
| DELETE | `/api/documents/{name}` | Remove an uploaded document (sample documents are protected) |

## Choose an answer provider

Ollama is the default. Set `LLM_PROVIDER` to change it, or pick one in the UI.

**Passages only (fallback).** No setup. Shows the matching passages with citations. The app uses this automatically when Ollama is unreachable, and shows a warning.

**Ollama (free, local, default).**

```bash
# Install from https://ollama.com, then:
ollama pull gemma3:4b
export LLM_PROVIDER=ollama          # optional, this is the default
export OLLAMA_MODEL=gemma3:4b       # optional
export OLLAMA_BASE_URL=http://localhost:11434   # optional
```

**OpenAI (optional, paid).**

```bash
export OPENAI_API_KEY=sk-...        # never commit this; keep it in your shell or .env
export OPENAI_MODEL=gpt-4o-mini     # optional
```

If the chosen model is unavailable, the app returns the passages and shows the error, so the answer is never blank.

## Command line

```bash
python rag.py "What does a vector database store?"
python rag.py "Why should pipeline jobs be idempotent?" --provider ollama
```

## Evaluation

`eval_questions.json` has 13 in-document questions, each with its expected source and keywords, plus 4 unrelated questions.

```bash
python eval.py --provider extractive   # passage mode, no LLM needed
python eval.py --provider ollama    # score a generative model
```

It reports:

- **Recall@3**: the expected source document is among the top 3 retrieved chunks.
- **Keyword coverage**: expected keywords appear in the answer text.
- **Fully correct answers**: source found and all keywords present.
- **Correctly rejected**: unrelated questions return no passages.

Results on the sample docs:

| Metric | Passages (`extractive`) | Ollama `gemma3:4b` |
| --- | --- | --- |
| Recall@3 | 13/13 (100%) | 13/13 (100%) |
| Keyword coverage | 24/24 (100%) | 23/24 (96%) |
| Fully correct answers | 13/13 (100%) | 12/13 (92%) |
| Unrelated questions rejected | 4/4 (100%) | 4/4 (100%) |

The Ollama run is one sample; answers vary between runs. Keyword checks can flag a correct answer that uses different wording.

These are small, hand-written tests on three short documents. They are not a benchmark for larger collections. Keyword checks do not judge fluency or whether a generative model paraphrases correctly.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | Default provider: `ollama`, `extractive`, or `openai` |
| `RAG_KEYWORD_MAX_DF` | `0.5` | A query term counts as rare if it appears in at most this share of chunks |
| `RAG_EMBED_MIN_SCORE` | `0.6` | Embedding similarity needed to accept a passage (uncalibrated; used only if `nomic-embed-text` is installed) |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Optional embedding model |
| `OLLAMA_MODEL` / `OLLAMA_BASE_URL` | `gemma3:4b` / `http://localhost:11434` | Ollama settings |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | unset / `gpt-4o-mini` | OpenAI settings |
| `PUBLIC_DEMO` | `false` | Set to `true` for a read-only public demo (see below) |

## Public demo mode

Set `PUBLIC_DEMO=true` to run a read-only demo that is safe to expose publicly:

- Only the three built-in synthetic documents in `docs/` are loaded. Files in `uploads/` are ignored.
- Uploads and deletes return HTTP 403 on the server, not only in the UI.
- Answers use the extractive provider only. Ollama, OpenAI, and query rewriting are disabled, and no model or embedding service is called.
- The UI shows a read-only banner and hides the upload zone.

With `PUBLIC_DEMO` unset, the app behaves as before. Tests: `python -m unittest test_public_demo` (9 tests, synthetic documents only). Run it in its own process, not with `test_retrieval`, because the mode is read at import time. These check the restrictions in the API. Browser checks covered the banner, the built-in question, and the cited answer. The mobile drawer, Enter key, and Render deployment have not been tested.

Render environment variables for the demo: `PUBLIC_DEMO=true`, `LLM_PROVIDER=extractive`. Do not set `OPENAI_API_KEY`.

## Deploy

The app is a standard FastAPI service with **no authentication**. Anyone who can reach it can upload and delete documents and ask questions. Before a public deployment, do the following:

1. **Keep it read-only and public-safe.** Preload only synthetic or public demo documents, and do not expose upload or delete routes. Add an auth layer (for example, a reverse proxy with login, or a platform's built-in access control) before allowing uploads.
2. **Never publish private documents.** Personal resumes must not be uploaded to a public instance or committed to a repository.
3. **Keep answers local or disclose the provider.** Ollama runs on your machine and is not reachable from a hosted app unless you expose it, which is not recommended. Hosted OpenAI calls send document text to OpenAI and cost money.

Deployment options (costs change; check current pricing):

| Option | Cost | Notes |
| --- | --- | --- |
| Run locally or on a home machine behind your own network | Free | Full local stack, including Ollama. Best for private documents. |
| Render or Railway free/hobby tier (Docker) | Free tier, may sleep; paid tiers cost money | Works with the Dockerfile. Set `LLM_PROVIDER=extractive` or `openai`, because Ollama is not hosted there. |
| Fly.io or a small VPS | Usually low monthly cost | Can host Ollama too, but a 4B model needs about 4 GB RAM and is slow without a GPU. |
| OpenAI provider | Pay per use | Optional. Requires `OPENAI_API_KEY`; do not commit the key. |

Use `--host 0.0.0.0 --port $PORT` only behind a platform proxy that enforces the protections above. The `uploads/` folder is on the host's disk and is not encrypted; use an ephemeral host for sensitive documents.

## Verification status

Tested on an Apple M5 MacBook Air (16 GB), Python 3.9 virtual environment, with Ollama `gemma3:4b` and `nomic-embed-text`:

- Answers from `gemma3:4b`, the extractive fallback, and the fallback when Ollama is unreachable.
- Uploads: TXT, MD, and text-based PDF return 201. Empty text, a corrupted PDF, and an unsupported `.docx` return 400. A name that matches a built-in document returns 409. Re-uploading a name replaces the earlier version without duplicating chunks.
- Questions about built-in and uploaded content return cited answers; off-topic questions are rejected.
- Persistence: after a restart, uploaded documents reload from `uploads/`.
- Public demo tests (`python -m unittest test_public_demo`): 9 tests, all passing.
- Regression tests (`python -m unittest test_retrieval`): 13 tests on synthetic documents, all passing. They cover company and location names, possessives, stemming, section headings, generic verbs, follow-up joining, response metadata, multi-number citations such as `[1, 2]`, and off-topic rejection.
- Evaluation on the built-in documents (`python eval.py`): 13 in-document and 4 unrelated questions. Results are reported per run; the Gemma run varies between runs.
- Browser test (local server, Chrome): a cited answer to an in-document question, a follow-up question resolved from history, and an off-topic question rejected with "I couldn't find that in your documents." Sending used the Send button only.

Not yet tested:

- Mobile-width layout and the sidebar drawer in a real browser.
- Upload and deletion from the browser UI (the API paths are tested).
- OpenAI provider (optional; no key configured, so not run).
- Docker build and run (Docker was not installed when this was written).
- Any public deployment.

## Limitations

- Keyword retrieval (BM25) misses paraphrases that share no words with the document. The optional `nomic-embed-text` path works here, but its threshold (`EMBED_MIN_SCORE` 0.6) is not calibrated on a labeled set.
- Related-term expansion uses a fixed list (`RELATED_GROUPS`). Query rewriting with Gemma is optional and adds one LLM call.
- The evaluation sets are small (13 in-document, 4 unrelated questions). They do not establish accuracy on other documents.
- Generic verbs (for example "work", "use") are excluded from queries and chunks by a fixed list, because small collections give them misleadingly high rarity.
- The index lives in memory and is rebuilt on start-up. This suits a small collection, not millions of documents.
- PDF text extraction works on text-based PDFs; line-break hyphenation can split words (for example "r enewals"), which weakens keyword matching. Scanned PDFs need OCR first.
- There is no user login. Anyone who can reach the server can upload and delete uploaded files. Keep it bound to localhost or add authentication first.
- Not a multi-user service: uploads are shared by everyone who uses the instance, and there are no per-user documents.
