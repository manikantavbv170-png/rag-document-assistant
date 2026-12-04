"""RAG core: text extraction, chunking, hybrid retrieval, and answer providers.

Pipeline: document -> text -> overlapping chunks -> index
  - keyword index: BM25 over stemmed, stopword-free tokens (always on)
  - semantic index: Ollama embeddings (optional; used only when the embedding model is installed)
-> hybrid retrieval with an explicit acceptance gate -> answer provider -> cited answer.
"""
from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("rag")

BASE_DIR = Path(__file__).parent
DOC_DIR = BASE_DIR / "docs"          # built-in sample documents
UPLOAD_DIR = BASE_DIR / "uploads"    # user uploads (git-ignored)
ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
CHUNK_WORDS = 120
OVERLAP_WORDS = 30

# Keyword gate: a chunk is accepted when it contains a query term that is rare in
# the corpus (appears in at most this fraction of chunks). Common words such as
# "work" or "data" alone never make a chunk relevant.
KEYWORD_MAX_DF_RATIO = float(os.environ.get("RAG_KEYWORD_MAX_DF", "0.5"))
# Semantic gate: cosine similarity between query and chunk embeddings. Uncalibrated
# default; tune with eval.py before relying on it.
EMBED_MIN_SCORE = float(os.environ.get("RAG_EMBED_MIN_SCORE", "0.6"))
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
BM25_K1 = 1.5
BM25_B = 0.75
# Entity metadata: header words that appear in at most this many chunks count as names.
ENTITY_MAX_CHUNKS = 3
# Candidates kept for gating and reranking before the final top-k is chosen.
POOL_SIZE = int(os.environ.get("RAG_POOL_SIZE", "20"))
# Reranking: "weighted" (score blend) or "rrf" (reciprocal rank fusion).
FUSION = os.environ.get("RAG_FUSION", "weighted").lower()
RRF_K = 60
SECTION_BONUS = 0.1

NO_MATCH_MESSAGE = (
    "I couldn't find anything in your documents that answers this question. "
    "Try rephrasing it, or upload a document that covers the topic."
)
SYSTEM_PROMPT = (
    "You answer questions using only the numbered passages provided. "
    "Cite passages inline as [1], [2], and so on. If the passages do not contain "
    "the answer, reply exactly: I couldn't find that in your documents."
)
# Local-first defaults: Ollama with gemma3:4b, falling back to passage-only mode.
# PUBLIC_DEMO=true: read-only public mode. Only built-in synthetic docs are loaded, uploads and
# deletes are refused, and no model is called (extractive passages only).
PUBLIC_DEMO = os.environ.get("PUBLIC_DEMO", "false").strip().lower() in ("1", "true", "yes", "on")
DEFAULT_PROVIDER = "extractive" if PUBLIC_DEMO else os.environ.get("LLM_PROVIDER", "ollama").lower()
OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3:4b")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for
from further had has have having he her here hers him his how i if in into is it its
it's i'm just me more most my no nor not now of off on once only or other our out over
own same she should so some such than that the their them then there these they this
those through to too under until up very was we were what when where which while who
whom why will with would you your yours
""".split())


class ProviderError(RuntimeError):
    """Raised when an LLM or embedding provider cannot produce a result."""


@dataclass
class Chunk:
    source: str
    text: str
    tokens: Counter = field(default_factory=Counter, repr=False)
    embedding: Optional[List[float]] = field(default=None, repr=False)
    section: str = ""
    section_terms: frozenset = field(default_factory=frozenset, repr=False)


@dataclass
class Hit:
    chunk: Chunk
    score: float


# ---------------------------------------------------------------- ingestion

# Section headings: markdown lines ("## Experience") or all-caps labels ending in a
# colon ("EDUCATION:"), at line start or inline. PDF text often runs labels inline.
HEADING_RE = re.compile(r"(^#{1,6}[ \t]+[^\n]+$|(?:(?<=\s)|^)[A-Z][A-Z&/ ]{3,40}:)", re.M)


def chunk_text(text: str, source: str) -> List[Chunk]:
    """Split text into sections at headings, then into overlapping word windows per section.

    Every chunk records its section heading and that heading's terms, so a question such
    as "educational background" can match the section even when the passage body does not
    repeat the word.
    """
    marks = [(m.start(), m.group(0).strip().strip("#: \t")) for m in HEADING_RE.finditer(text)]
    if not marks or marks[0][0] != 0:
        marks = [(0, "")] + marks
    ends = [m[0] for m in marks[1:]] + [len(text)]
    step = CHUNK_WORDS - OVERLAP_WORDS
    chunks: List[Chunk] = []
    for (start, heading), end in zip(marks, ends):
        words = text[start:end].split()
        section_terms = frozenset(tokenize(heading))
        for w in range(0, len(words), step):
            piece = words[w:w + CHUNK_WORDS]
            chunks.append(Chunk(source=source, text=" ".join(piece), section=heading, section_terms=section_terms))
            if w + CHUNK_WORDS >= len(words):
                break
    return chunks


def safe_filename(name: str) -> str:
    """Reduce an uploaded filename to a safe basename."""
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return base or "document"


def extract_text(filename: str, data: bytes) -> str:
    """Return plain text from a TXT, Markdown, or PDF file."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Upload a PDF, TXT, or Markdown file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("File is larger than 5 MB.")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ValueError("PDF support needs the pypdf package. Run: pip install pypdf")
        try:
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:  # pypdf raises several exception types
            raise ValueError(f"Could not read this PDF: {exc}")
    else:
        text = data.decode("utf-8", errors="replace")
    text = text.strip()
    if not text:
        raise ValueError("No readable text was found in this file.")
    return text


# ---------------------------------------------------------------- tokenization

def normalize_text(text: str) -> str:
    """Strip possessives ("Manikanta's" -> "Manikanta") and dots in abbreviations ("B.Tech" -> "BTech")."""
    text = re.sub(r"['\u2019]s\b", "", text)
    return re.sub(r"(?<=[A-Za-z])\.(?=[A-Za-z])", "", text)


def _stem(token: str) -> str:
    """Small suffix stripper, applied identically to documents and queries.

    Handles plurals (pipelines -> pipeline), -ing/-ed (indexing -> index), and -al
    (educational -> education). It is deliberately conservative: stems must keep at
    least three characters.
    """
    if token.endswith(("ies", "ied")) and len(token) > 4:
        return token[:-3] + "y"
    for suffix in ("ing", "ed", "al", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3 and not token.endswith("ss"):
            return token[: -len(suffix)]
    return token


# Generic words with no topic meaning. IDF cannot down-weight them in a small corpus
# (e.g. "work" appears in only 2 of 37 chunks), so they are excluded here.
GENERIC_TERMS = frozenset("""
work works working worked use uses used using make makes making get gets give gives
take takes tell tells know find show need want help many much thing things way also
won win wins who background details detail information info describe explain list
please say said does did
""".split())

# Related-term groups for query expansion. Curated and small on purpose: expansion
# adds recall for synonyms (education -> degree) without letting generic words in.
RELATED_GROUPS = [
    "education educational degree university college school academic qualification graduate "
    "bachelor master diploma study studied student ms btech",
    "employer company employment job role client experience",
    "skill technology tool stack proficiency",
    "certification certified certificate license",
    "contact email phone address location located",
    "summary profile overview objective",
]

EXPANSION_WEIGHT = 0.5  # related and LLM-suggested terms count half as much as query terms


def tokenize(text: str) -> List[str]:
    """Normalize, lowercase, drop stopwords and generic words, and stem."""
    out: List[str] = []
    for word in re.findall(r"[a-z0-9]+", normalize_text(text).lower()):
        if len(word) < 2 and not word.isdigit():
            continue
        if word in STOPWORDS or word in GENERIC_TERMS:
            continue
        stem = _stem(word)
        if stem in STOPWORDS or stem in GENERIC_TERMS:
            continue
        out.append(stem)
    return out


def query_terms(question: str) -> List[str]:
    """Unique query terms in order of first appearance."""
    return list(dict.fromkeys(tokenize(question)))


RELATED: Dict[str, frozenset] = {}
for _line in RELATED_GROUPS:
    _stems = {_stem(w) for w in _line.split()}
    for _s in _stems:
        RELATED[_s] = frozenset(_stems - {_s})


def header_terms(text: str) -> set:
    """Capitalized words in the first two lines: candidate entity names (person, company, title)."""
    lines = [ln for ln in text.splitlines() if ln.strip()][:2]
    caps = re.findall(r"\b[A-Z][A-Za-z]+\b", " ".join(lines))
    return set(tokenize(" ".join(caps)))



# ---------------------------------------------------------------- embeddings

class OllamaEmbedder:
    """Embeddings from a local Ollama model (default nomic-embed-text). Free and offline."""

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, timeout: int = 60):
        self.model = model or EMBED_MODEL
        self.base_url = (base_url or OLLAMA_URL).rstrip("/")
        self.timeout = timeout
        # nomic-embed-text expects task prefixes; other models do not.
        is_nomic = "nomic" in self.model
        self._doc_prefix = "search_document: " if is_nomic else ""
        self._query_prefix = "search_query: " if is_nomic else ""

    def _embed(self, inputs: List[str]) -> List[List[float]]:
        payload = {"model": self.model, "input": inputs}
        req = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ProviderError(f"Ollama returned HTTP {exc.code} for embedding model '{self.model}'. Is it pulled?")
        except (urllib.error.URLError, OSError) as exc:
            raise ProviderError(f"Could not reach Ollama at {self.base_url} for embeddings. ({exc})")
        vectors = body.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(inputs):
            raise ProviderError("Ollama returned an unexpected embedding response.")
        return vectors

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        out: List[List[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = [self._doc_prefix + t for t in texts[start:start + batch_size]]
            out.extend(self._embed(batch))
        return out

    def embed_query(self, text: str) -> List[float]:
        return self._embed([self._query_prefix + text])[0]


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------- retrieval

class VectorStore:
    """Hybrid index: weighted BM25 plus optional embedding similarity.

    diagnose() pipeline:
      1. analyze the question into entity terms (names found in a document header),
         intent terms (everything else), and expansion terms (related and LLM-suggested)
      2. score every chunk with BM25 (term weights) and, if available, embeddings
      3. candidate pool: the top POOL_SIZE chunks by combined score
      4. gate: a candidate is accepted only if it matches an intent or expansion term
         that is rare in the corpus, or its embedding similarity passes EMBED_MIN_SCORE.
         A name alone never passes the gate when the question has an intent term.
      5. rerank accepted candidates (weighted fusion or RRF) with intent coverage and a
         section-heading bonus.
    """

    def __init__(self, embedder: Optional[OllamaEmbedder] = None) -> None:
        self._lock = threading.Lock()
        self._embedder = embedder
        self._documents: Dict[str, List[Chunk]] = {}
        self._headers: Dict[str, set] = {}
        self._builtin: set = set()
        self._chunks: List[Chunk] = []
        self._df: Counter = Counter()
        self._avgdl = 0.0
        self._entities: frozenset = frozenset()

    @property
    def semantic_enabled(self) -> bool:
        return self._embedder is not None

    def add_document(self, name: str, text: str, builtin: bool = False) -> int:
        chunks = chunk_text(text, name)
        for c in chunks:
            c.tokens = Counter(tokenize(c.text))
        if self._embedder is not None:
            try:
                vectors = self._embedder.embed_documents([c.text for c in chunks])
                for c, v in zip(chunks, vectors):
                    c.embedding = v
            except ProviderError as exc:
                logger.warning("Embeddings skipped for %s: %s", name, exc)
        with self._lock:
            self._documents[name] = chunks
            self._headers[name] = header_terms(text)
            if builtin:
                self._builtin.add(name)
            self._reindex()
            return len(chunks)

    def remove_document(self, name: str) -> bool:
        with self._lock:
            if name not in self._documents or name in self._builtin:
                return False
            del self._documents[name]
            self._headers.pop(name, None)
            self._reindex()
            return True

    def is_builtin(self, name: str) -> bool:
        return name in self._builtin

    def list_documents(self) -> List[dict]:
        with self._lock:
            return [
                {"name": name, "chunks": len(chunks), "builtin": name in self._builtin}
                for name, chunks in sorted(self._documents.items())
            ]

    def entities(self) -> List[str]:
        with self._lock:
            return sorted(self._entities)

    def chunk_count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def embedded_chunk_count(self) -> int:
        with self._lock:
            return sum(1 for c in self._chunks if c.embedding is not None)

    def load_from_disk(self, include_uploads: bool = True) -> None:
        """Index built-in sample docs and, optionally, previously uploaded files."""
        for path in sorted(DOC_DIR.glob("*.md")) + sorted(DOC_DIR.glob("*.txt")):
            self.add_document(path.name, path.read_text(encoding="utf-8"), builtin=True)
        if include_uploads and UPLOAD_DIR.exists():
            for path in sorted(UPLOAD_DIR.iterdir()):
                if path.suffix.lower() in ALLOWED_EXTENSIONS:
                    try:
                        self.add_document(path.name, extract_text(path.name, path.read_bytes()))
                    except ValueError:
                        continue  # skip files that can no longer be read

    def _reindex(self) -> None:
        """Rebuild corpus statistics. Caller must hold the lock."""
        self._chunks = [c for chunks in self._documents.values() for c in chunks]
        self._df = Counter()
        for c in self._chunks:
            self._df.update(c.tokens.keys())
        total = sum(sum(c.tokens.values()) for c in self._chunks)
        self._avgdl = total / len(self._chunks) if self._chunks else 0.0
        # Entities: capitalized header words that occur in few chunks (a name, not a common word).
        self._entities = frozenset(
            t for terms in self._headers.values() for t in terms
            if 0 < self._df[t] <= ENTITY_MAX_CHUNKS
        )

    def _bm25(self, chunk: Chunk, weights: Dict[str, float], n: int, df: Counter, avgdl: float) -> float:
        dl = sum(chunk.tokens.values())
        score = 0.0
        for t, w in weights.items():
            tf = chunk.tokens.get(t, 0)
            if not tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            norm = tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / avgdl) if avgdl else tf + BM25_K1
            score += w * idf * tf * (BM25_K1 + 1) / norm
        return score

    @staticmethod
    def _is_entity(term: str, entities: frozenset) -> bool:
        # "mani" should count as the entity "manikanta": a prefix of at least four letters.
        return term in entities or (len(term) >= 4 and any(e.startswith(term) for e in entities))

    def analyze_query(self, question: str, entities: frozenset, extra_terms=()) -> dict:
        """Split the question into entity, intent, and expansion terms with weights."""
        primary = query_terms(question)
        entity = [t for t in primary if self._is_entity(t, entities)]
        intent = [t for t in primary if t not in entity]
        weights: Dict[str, float] = {t: 1.0 for t in primary}
        expansion: List[str] = []
        related_source = intent if intent else primary
        for t in related_source:
            for r in sorted(RELATED.get(t, ())):
                if r not in weights and not self._is_entity(r, entities):
                    weights[r] = EXPANSION_WEIGHT
                    expansion.append(r)
        for t in (x for e in extra_terms for x in tokenize(e)):
            if t not in weights and not self._is_entity(t, entities):
                weights[t] = EXPANSION_WEIGHT
                expansion.append(t)
        # Gate terms: intent plus expansion when there is intent; otherwise the entity itself.
        gate = (intent + expansion) if intent else list(primary)
        return {"primary": primary, "entity": entity, "intent": intent,
                "expansion": expansion, "weights": weights, "gate": gate}

    def diagnose(self, question: str, k: int = 4, pool: int = POOL_SIZE, extra_terms=(),
                 fusion: Optional[str] = None, show: int = 10) -> dict:
        """Score the corpus, gate a candidate pool, rerank, and return hits plus diagnostics."""
        fusion = (fusion or FUSION).lower()
        with self._lock:
            chunks = list(self._chunks)
            df = Counter(self._df)
            avgdl = self._avgdl
            entities = self._entities
        n = len(chunks)
        plan = self.analyze_query(question, entities, extra_terms)
        primary = plan["primary"]
        result = {
            "query_terms": primary,
            "entity_terms": plan["entity"],
            "intent_terms": plan["intent"],
            "expansion_terms": plan["expansion"],
            "fusion": fusion,
            "semantic": False,
            "semantic_error": None,
            "chunks_searched": n,
            "candidate_pool": min(pool, n),
            "keyword_max_df": KEYWORD_MAX_DF_RATIO,
            "embed_min_score": EMBED_MIN_SCORE,
            "hits": [],
            "candidates": [],
        }
        if not chunks or not primary:
            return result

        qvec = None
        if self._embedder is not None and any(c.embedding is not None for c in chunks):
            try:
                qvec = self._embedder.embed_query(question)
                result["semantic"] = True
            except ProviderError as exc:
                result["semantic_error"] = str(exc)

        weights = plan["weights"]
        raw = [self._bm25(c, weights, n, df, avgdl) for c in chunks]
        max_raw = max(raw) if raw else 0.0
        vectors = [_cosine(qvec, c.embedding) if qvec is not None and c.embedding is not None else None
                   for c in chunks]
        # Stage 1: broad candidate pool before any gating.
        pre = [(r / max_raw if max_raw > 0 else 0.0) + (max(v, 0.0) if v is not None else 0.0)
               for r, v in zip(raw, vectors)]
        order = sorted(range(n), key=lambda i: pre[i], reverse=True)[:pool]

        rare_cutoff = max(1.0, KEYWORD_MAX_DF_RATIO * n)
        intent_terms = plan["intent"]
        scored_terms = intent_terms + plan["expansion"]
        rows = []
        for i in order:
            c = chunks[i]
            v = vectors[i]
            matched = [t for t in primary if t in c.tokens]
            gate_hits = [t for t in plan["gate"] if t in c.tokens and df[t] <= rare_cutoff]
            # A rare token alone (a year, a name) is not enough when the question has a topic:
            # the passage must also match a non-numeric topic term (intent or related term).
            topic_ok = not intent_terms or any(t in c.tokens and not t.isdigit() for t in scored_terms)
            keyword_ok = bool(gate_hits) and topic_ok
            vector_ok = v is not None and v >= EMBED_MIN_SCORE
            if keyword_ok:
                reason = "keyword: rare term(s) " + ", ".join(gate_hits)
            elif gate_hits:
                reason = "rare term(s) matched but no topic term (only " + ", ".join(gate_hits) + ")"
            elif vector_ok:
                reason = f"semantic: similarity {v:.2f} >= {EMBED_MIN_SCORE}"
            elif any(t in c.tokens for t in plan["gate"]):
                reason = "only common term(s) matched: " + ", ".join(t for t in plan["gate"] if t in c.tokens)
            elif matched:
                reason = "only the name matched (no topic term in this passage)"
            else:
                reason = "no query term matched"
            keyword = raw[i] / max_raw if max_raw > 0 else 0.0
            coverage = (sum(1 for t in intent_terms if t in c.tokens) / len(intent_terms)) if intent_terms else 0.0
            section_hit = any(t in c.section_terms for t in scored_terms)
            rows.append({
                "chunk": c, "source": c.source, "text": c.text, "section": c.section,
                "keyword": keyword, "coverage": coverage, "section_hit": section_hit,
                "vector": v, "matched_terms": matched, "accepted": keyword_ok or vector_ok,
                "reason": reason, "bm25": round(raw[i], 3), "pre": pre[i],
            })

        accepted = [r for r in rows if r["accepted"]]
        if fusion == "rrf" and accepted:
            # Reciprocal Rank Fusion over keyword and vector rankings of accepted candidates.
            by_kw = sorted(accepted, key=lambda r: r["keyword"], reverse=True)
            for rank, r in enumerate(by_kw, 1):
                r["rank_kw"] = rank
            with_vec = [r for r in accepted if r["vector"] is not None]
            for rank, r in enumerate(sorted(with_vec, key=lambda r: r["vector"], reverse=True), 1):
                r["rank_vec"] = rank
            for r in accepted:
                score = 1.0 / (RRF_K + r["rank_kw"])
                if "rank_vec" in r:
                    score += 1.0 / (RRF_K + r["rank_vec"])
                r["score"] = score + (SECTION_BONUS / RRF_K if r["section_hit"] else 0.0) + 1e-4 * r["coverage"]
        else:
            for r in accepted:
                vec_part = 0.3 * max(r["vector"], 0.0) if r["vector"] is not None else 0.0
                r["score"] = (0.5 * r["keyword"] + 0.2 * r["coverage"] + vec_part
                              + (SECTION_BONUS if r["section_hit"] else 0.0))
        for r in rows:
            r.setdefault("score", r["pre"])
        rows.sort(key=lambda r: (r["accepted"], r["score"]), reverse=True)

        hits = [Hit(r["chunk"], r["score"]) for r in rows if r["accepted"]][:k]
        result["hits"] = hits
        result["candidates"] = [
            {
                "source": r["source"], "section": r["section"], "accepted": r["accepted"],
                "reason": r["reason"], "keyword": round(r["keyword"], 3), "bm25": r["bm25"],
                "coverage": round(r["coverage"], 3), "section_hit": r["section_hit"],
                "vector": None if r["vector"] is None else round(r["vector"], 3),
                "score": round(r["score"], 4), "matched_terms": r["matched_terms"],
                "preview": r["text"][:160],
            }
            for r in rows[:show]
        ]
        return result

    def search(self, question: str, k: int = 4) -> List[Hit]:
        return self.diagnose(question, k=k)["hits"]


# ---------------------------------------------------------------- providers

def build_user_prompt(question: str, hits: List[Hit]) -> str:
    context = "\n\n".join(f"[{i + 1}] (source: {h.chunk.source})\n{h.chunk.text}" for i, h in enumerate(hits))
    return f"Passages:\n\n{context}\n\nQuestion: {question}"


class ExtractiveProvider:
    """No-LLM fallback: returns the matching passages with citations."""

    name = "extractive"
    model = None

    def generate(self, question: str, hits: List[Hit]) -> str:
        lines = ["The most relevant passages in your documents:"]
        for i, h in enumerate(hits, 1):
            lines.append(f"\n[{i}] {h.chunk.text}")
        return "\n".join(lines)


class OllamaProvider:
    """Free local LLM through Ollama's HTTP API (https://ollama.com)."""

    name = "ollama"

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, timeout: int = 180):
        self.model = model or OLLAMA_MODEL
        self.base_url = (base_url or OLLAMA_URL).rstrip("/")
        self.timeout = timeout

    def generate(self, question: str, hits: List[Hit]) -> str:
        # Gemma's chat template has no system role, so the rules go in the user turn.
        return self.complete(SYSTEM_PROMPT + "\n\n" + build_user_prompt(question, hits))

    def complete(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ProviderError(f"Ollama returned HTTP {exc.code}. Check that model '{self.model}' is pulled.")
        except (urllib.error.URLError, OSError) as exc:
            raise ProviderError(f"Could not reach Ollama at {self.base_url}. Is it running? ({exc})")
        try:
            return body["message"]["content"].strip()
        except (KeyError, TypeError):
            raise ProviderError("Ollama returned an unexpected response.")


class OpenAIProvider:
    """Optional hosted LLM. Requires OPENAI_API_KEY in the environment."""

    name = "openai"

    def __init__(self, model: Optional[str] = None):
        if not os.environ.get("OPENAI_API_KEY"):
            raise ProviderError("OPENAI_API_KEY is not set.")
        self.model = model or OPENAI_MODEL

    def generate(self, question: str, hits: List[Hit]) -> str:
        from openai import OpenAI  # imported lazily so the app runs without the package

        try:
            client = OpenAI()
            response = client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(question, hits)},
                ],
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            raise ProviderError(f"OpenAI request failed: {type(exc).__name__}")


def ollama_status(base_url: Optional[str] = None, model: Optional[str] = None) -> dict:
    """Check whether the Ollama server answers and whether the model is pulled."""
    base = (base_url or OLLAMA_URL).rstrip("/")
    model = model or OLLAMA_MODEL
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=2) as resp:
            names = [m.get("name", "") for m in json.loads(resp.read().decode("utf-8")).get("models", [])]
    except Exception:
        return {"reachable": False, "model_installed": False, "models": []}
    installed = model in names or f"{model}:latest" in names
    return {"reachable": True, "model_installed": installed, "models": names}


def get_provider(name: Optional[str] = None):
    """Pick a provider from the argument or LLM_PROVIDER (ollama | openai | extractive)."""
    if PUBLIC_DEMO:
        return ExtractiveProvider()  # no model or external API calls in public mode
    name = (name or DEFAULT_PROVIDER).lower()
    if name == "ollama":
        return OllamaProvider()
    if name == "openai":
        return OpenAIProvider()
    if name == "extractive":
        return ExtractiveProvider()
    raise ValueError(f"Unknown provider '{name}'. Use extractive, ollama, or openai.")


# ---------------------------------------------------------------- pipeline

REWRITE_PROMPT = (
    "List 6 short keywords that could appear in a document that answers the question below. "
    "Include synonyms and closely related terms. Reply with only comma-separated keywords.\n\n"
    "Question: {question}"
)
FOLLOW_UP_WORDS = re.compile(r"\b(he|him|his|she|her|hers|it|its|they|them|their|that|this|those|these|there)\b", re.I)


def llm_query_terms(question: str, provider) -> List[str]:
    """Ask the local LLM for related search keywords. Returns [] if the provider cannot do it."""
    if not hasattr(provider, "complete"):
        return []
    try:
        text = provider.complete(REWRITE_PROMPT.format(question=question))
    except ProviderError:
        return []
    terms = re.split(r"[,\n;]", text[:300])
    return [t.strip() for t in terms if t.strip()][:6]


def standalone_question(question: str, history: Optional[List[str]]) -> str:
    """Join a short follow-up such as "What about his degree?" to the previous question."""
    if not history:
        return question
    if len(query_terms(question)) <= 2 or FOLLOW_UP_WORDS.search(question):
        return f"{history[-1]} {question}"
    return question


CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def parse_citations(answer: str) -> set:
    """Return passage numbers cited as [1], [1, 2] or [1; 3]."""
    nums = set()
    for group in CITATION_RE.findall(answer):
        nums.update(int(n) for n in re.findall(r"\d+", group))
    return nums


def answer_question(question: str, store: VectorStore, provider, k: int = 4, diagnostics: bool = False,
                    rewrite: bool = False, history: Optional[List[str]] = None) -> dict:
    """Retrieve passages, generate a cited answer, and report how it was produced.

    rewrite:  ask the provider for related search terms before retrieval (one extra LLM call).
    history:  earlier user questions, used to resolve short follow-ups.
    """
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty.")
    started = time.perf_counter()
    retrieval_query = standalone_question(question, history)
    extra = llm_query_terms(retrieval_query, provider) if rewrite else []
    found = store.diagnose(retrieval_query, k=k, extra_terms=extra)
    hits = found["hits"]
    result = {
        "question": question,
        "retrieval_query": retrieval_query,
        "provider": provider.name,
        "model": getattr(provider, "model", None),
        "answer": NO_MATCH_MESSAGE,
        "grounded": False,
        "warning": None,
        "retrieved": [],      # sources of passages sent to the model (or shown)
        "cited_passages": [], # passage ids the answer references with [n]
        "citations": [],      # sources the answer actually cites
        "passages": [],
    }
    if hits:
        result["passages"] = [
            {"id": i, "source": h.chunk.source, "section": h.chunk.section,
             "score": round(h.score, 4), "text": h.chunk.text}
            for i, h in enumerate(hits, 1)
        ]
        result["retrieved"] = sorted({h.chunk.source for h in hits})
        try:
            answer = provider.generate(question, hits)
            result["answer"] = answer
            cited_nums = parse_citations(answer)
            cited = [p for p in result["passages"] if p["id"] in cited_nums]
            result["cited_passages"] = [p["id"] for p in cited]
            result["citations"] = sorted({p["source"] for p in cited})
            # Grounded means passages were found and the model did not refuse.
            refused = answer.strip().lower().startswith("i couldn't find that")
            result["grounded"] = not refused
        except ProviderError as exc:
            # Fall back to passages so the user still gets a useful, cited reply.
            result["warning"] = str(exc)
            result["provider"] = "extractive"
            result["model"] = None
            result["answer"] = ExtractiveProvider().generate(question, hits)
            result["grounded"] = True
            result["cited_passages"] = [p["id"] for p in result["passages"]]
            result["citations"] = result["retrieved"]
    if extra:
        result["query_rewrite"] = extra
    if diagnostics:
        result["diagnostics"] = {key: found[key] for key in (
            "query_terms", "entity_terms", "intent_terms", "expansion_terms", "fusion", "semantic",
            "semantic_error", "chunks_searched", "candidate_pool", "keyword_max_df",
            "embed_min_score", "candidates")}
    result["latency_ms"] = round((time.perf_counter() - started) * 1000)
    return result


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Ask a question about the sample documents.")
    parser.add_argument("question")
    parser.add_argument("--provider", default=None, help="extractive | ollama | openai")
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--semantic", action="store_true", help="also use Ollama embeddings")
    args = parser.parse_args()
    store = VectorStore(embedder=OllamaEmbedder() if args.semantic else None)
    store.load_from_disk(include_uploads=False)
    result = answer_question(args.question, store, get_provider(args.provider), k=args.k)
    print(result["answer"])
    if result["citations"]:
        print("\nSources:", ", ".join(result["citations"]))


if __name__ == "__main__":
    _cli()
