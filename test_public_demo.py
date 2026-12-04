"""Regression tests for PUBLIC_DEMO=true (read-only public mode). Run alone: python -m unittest test_public_demo
Do not run with test_retrieval in the same process: PUBLIC_DEMO is read at import time.

Uses only the built-in sample documents. Nothing is uploaded or written to disk.
"""
import os
import unittest
import uuid

os.environ["PUBLIC_DEMO"] = "true"  # must be set before web/rag are imported
os.environ["OPENAI_API_KEY"] = "test-key-not-used"  # proves OpenAI stays disabled in public mode

import rag  # noqa: E402
import web  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _no_model_calls(*args, **kwargs):
    raise AssertionError("public demo must not call a model or embedding service")


class PublicDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(web.app)
        cls.builtin_names = {p.name for p in rag.DOC_DIR.glob("*.md")} | {p.name for p in rag.DOC_DIR.glob("*.txt")}

    def test_mode_flag_is_on(self):
        self.assertTrue(rag.PUBLIC_DEMO)
        self.assertEqual(rag.DEFAULT_PROVIDER, "extractive")

    def test_health_reports_read_only_mode(self):
        data = self.client.get("/api/health").json()
        self.assertEqual(data["mode"], {"public_demo": True, "uploads_enabled": False})
        self.assertEqual(set(data["providers"]), {"extractive"})
        self.assertFalse(data["semantic"]["available"])
        self.assertEqual(data["semantic"]["embedded_chunks"], 0)
        self.assertNotIn("test-key-not-used", str(data))

    def test_only_builtin_documents_are_loaded(self):
        listed = self.client.get("/api/documents").json()["documents"]
        names = {d["name"] for d in listed}
        self.assertEqual(names, self.builtin_names)
        self.assertTrue(all(d["builtin"] for d in listed))

    def test_upload_is_refused_and_not_written(self):
        probe = f"public_demo_probe_{uuid.uuid4().hex}.txt"
        self.assertFalse((rag.UPLOAD_DIR / probe).exists())
        res = self.client.post("/api/documents", files={"file": (probe, b"synthetic probe text", "text/plain")})
        self.assertEqual(res.status_code, 403)
        self.assertIn("disabled", res.json()["detail"])
        self.assertFalse((rag.UPLOAD_DIR / probe).exists())
        self.assertNotIn(probe, {d["name"] for d in self.client.get("/api/documents").json()["documents"]})

    def test_delete_is_refused_for_builtin_and_unknown_names(self):
        builtin = sorted(self.builtin_names)[0]
        for name in (builtin, "no_such_file.txt"):
            res = self.client.delete(f"/api/documents/{name}")
            self.assertEqual(res.status_code, 403, name)
        self.assertEqual({d["name"] for d in self.client.get("/api/documents").json()["documents"]}, self.builtin_names)

    def test_ask_forces_extractive_and_never_calls_models(self):
        original = (rag.OllamaProvider.generate, rag.OllamaProvider.complete, rag.OllamaEmbedder.embed_query,
                    rag.OpenAIProvider.generate, rag.ollama_status)
        rag.OllamaProvider.generate = _no_model_calls
        rag.OllamaProvider.complete = _no_model_calls
        rag.OllamaEmbedder.embed_query = _no_model_calls
        rag.OpenAIProvider.generate = _no_model_calls
        rag.ollama_status = _no_model_calls
        try:
            for provider in ("ollama", "openai", "extractive", None):
                body = {"question": "What is retrieval-augmented generation?", "rewrite": True}
                if provider:
                    body["provider"] = provider
                res = self.client.post("/api/ask", json=body)
                self.assertEqual(res.status_code, 200, provider)
                data = res.json()
                self.assertEqual(data["provider"], "extractive", provider)
                self.assertIsNone(data["model"], provider)
                self.assertFalse(data.get("query_rewrite"), provider)  # rewriting needs a model
        finally:
            (rag.OllamaProvider.generate, rag.OllamaProvider.complete, rag.OllamaEmbedder.embed_query,
             rag.OpenAIProvider.generate, rag.ollama_status) = original

    def test_builtin_question_is_answered_with_builtin_citation(self):
        data = self.client.post("/api/ask", json={"question": "What is retrieval-augmented generation?"}).json()
        self.assertTrue(data["grounded"])
        self.assertTrue(set(data["citations"]) <= self.builtin_names)
        self.assertTrue(data["citations"])

    def test_off_topic_question_is_rejected(self):
        data = self.client.post("/api/ask", json={"question": "What is the capital of France?"}).json()
        self.assertFalse(data["grounded"])

    def test_provider_factory_returns_extractive_for_any_name(self):
        for name in ("ollama", "openai", "anything", None):
            self.assertIsInstance(rag.get_provider(name), rag.ExtractiveProvider)


if __name__ == "__main__":
    unittest.main()
