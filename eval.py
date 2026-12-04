"""Evaluates retrieval and answer quality on eval_questions.json.

Retrieval:  Recall@k - does the expected source document appear in the top k chunks?
Grounding:  unrelated questions must return no passages (no hallucinated context).
Answers:    keyword coverage - do the expected keywords appear in the answer text?
            Uses the extractive provider by default (no LLM needed). Pass
            --provider ollama or --provider openai to score a generative model.

Usage: python eval.py [--k 3] [--provider extractive]
"""
import argparse
import json
from pathlib import Path

import rag

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--provider", default="extractive")
    args = parser.parse_args()

    cases = json.loads((HERE / "eval_questions.json").read_text(encoding="utf-8"))
    store = rag.VectorStore()
    store.load_from_disk(include_uploads=False)
    provider = rag.get_provider(args.provider)

    doc_cases = [c for c in cases if not c.get("unrelated")]
    unrelated = [c for c in cases if c.get("unrelated")]

    hits_at_k = 0
    kw_total = kw_found = 0
    answers_ok = 0
    print(f"Provider: {args.provider}\n")
    for case in doc_cases:
        result = rag.answer_question(case["question"], store, provider, k=args.k)
        sources = set(result["citations"])
        found = case["source"] in sources
        hits_at_k += found

        answer = result["answer"].lower()
        keywords = case.get("keywords", [])
        matched = [kw for kw in keywords if kw.lower() in answer]
        kw_total += len(keywords)
        kw_found += len(matched)
        ok = found and len(matched) == len(keywords)
        answers_ok += ok
        status = "PASS" if ok else "FAIL"
        print(f"{status} - {case['question']}")
        if not ok:
            print(f"      source found: {found} (expected {case['source']}, got {sorted(sources)})")
            print(f"      keywords: {matched} of {keywords}")

    rejected = 0
    for case in unrelated:
        result = rag.answer_question(case["question"], store, provider, k=args.k)
        ok = not result["passages"]
        rejected += ok
        print(f"{'PASS' if ok else 'FAIL'} - unrelated: {case['question']}")

    n = len(doc_cases)
    print("\nRetrieval")
    print(f"  Recall@{args.k}:            {hits_at_k}/{n} = {hits_at_k / n:.0%}")
    print("Answers (in-document questions)")
    print(f"  Keyword coverage:      {kw_found}/{kw_total} = {kw_found / kw_total:.0%}")
    print(f"  Fully correct answers: {answers_ok}/{n} = {answers_ok / n:.0%}")
    print("Unrelated questions")
    print(f"  Correctly rejected:    {rejected}/{len(unrelated)} = {rejected / len(unrelated):.0%}")


if __name__ == "__main__":
    main()
