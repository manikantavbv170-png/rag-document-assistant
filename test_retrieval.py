"""Regression tests for keyword retrieval, using synthetic documents only.

Run with: .venv/bin/python -m unittest test_retrieval -v
"""
import unittest

import rag

# Synthetic stand-in for a resume. Names and companies are invented.
SYNTHETIC_RESUME = """
Jordan Example
Data Engineer

Experience
Client: Northwind Analytics, Pune, India, June 2014 - April 2016
Built nightly ETL pipelines in Airflow and loaded data into Snowflake.
Client: Contoso Health, Austin, Texas, May 2017 - present
Designed streaming ingestion with Kafka and Azure Data Factory.

EDUCATION:
Example State University, Bachelor of Science in Computer Science, 2014
Example Tech Institute, Master of Science in Data Analytics, 2018
"""

# Generic background document that shares common words such as "work" and "data".
SYNTHETIC_GUIDE = """
Teams work with data in many ways. A good data process makes work repeatable.
Store raw data first, then transform it. Use clear naming so people can find things.
"""


class RetrievalRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = rag.VectorStore(embedder=None)
        cls.store.add_document("resume.pdf", SYNTHETIC_RESUME)
        cls.store.add_document("guide.md", SYNTHETIC_GUIDE)

    def top_source(self, question):
        hits = self.store.search(question, k=3)
        return hits[0].chunk.source if hits else None

    def test_company_name_is_found(self):
        self.assertEqual(self.top_source("Northwind"), "resume.pdf")

    def test_location_is_found(self):
        self.assertEqual(self.top_source("Where is Contoso Health located?"), "resume.pdf")

    def test_generic_verb_does_not_trigger_unrelated_document(self):
        # "work" is generic; only "northwind" should justify the resume chunk.
        hits = self.store.search("Did Jordan work at Northwind?", k=3)
        sources = {h.chunk.source for h in hits}
        self.assertIn("resume.pdf", sources)
        self.assertNotIn("guide.md", sources)

    def test_unrelated_question_is_rejected(self):
        self.assertEqual(self.store.search("What is the capital of France?", k=3), [])

    def test_generic_terms_are_removed_from_tokens(self):
        self.assertEqual(rag.tokenize("work"), [])
        self.assertNotIn("work", rag.query_terms("Did he work with Northwind?"))

    def test_possessive_is_not_a_token(self):
        self.assertIn("jordan", rag.tokenize("Jordan's"))
        self.assertNotIn("s", rag.tokenize("Jordan's"))

    def test_educational_background_finds_education_section(self):
        hits = self.store.search("What is Jordan's educational background?", k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.source, "resume.pdf")
        self.assertIn("Example State University", hits[0].chunk.text)

    def test_related_terms_are_expanded(self):
        self.assertIn("education", rag.tokenize("educational"))

    def test_section_heading_is_recorded(self):
        chunks = rag.chunk_text(SYNTHETIC_RESUME, "resume.pdf")
        self.assertTrue(any(c.section == "EDUCATION" for c in chunks))

    def test_follow_up_joins_previous_question(self):
        q = rag.standalone_question("What about his degree?", ["Where did Jordan study?"])
        self.assertIn("Where did Jordan study?", q)
        self.assertIn("degree", q)

    def test_standalone_question_without_history_is_unchanged(self):
        self.assertEqual(rag.standalone_question("What about his degree?", None),
                         "What about his degree?")

    def test_answer_metadata_for_grounded_and_rejected(self):
        provider = rag.ExtractiveProvider()
        found = rag.answer_question("What is Jordan's educational background?", self.store, provider)
        self.assertTrue(found["grounded"])
        self.assertIn("resume.pdf", found["retrieved"])
        rejected = rag.answer_question("What is the capital of France?", self.store, provider)
        self.assertFalse(rejected["grounded"])
        self.assertEqual(rejected["retrieved"], [])
        self.assertEqual(rejected["cited_passages"], [])

    def test_multi_number_citations_are_parsed(self):
        self.assertEqual(rag.parse_citations("Chunks work well [1, 2]."), {1, 2})
        self.assertEqual(rag.parse_citations("Fact [3]; other [1;4]"), {1, 3, 4})
        self.assertEqual(rag.parse_citations("No citation here."), set())


if __name__ == "__main__":
    unittest.main()
