"""Score the saved answers with DeepEval, using a Groq model as judge.

  python evaluation/eval_rag.py            # all questions
  python evaluation/eval_rag.py --limit 2  # quick check

Progress is saved after every score. A score is redone if its answer has changed.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from deepeval.metrics import (AnswerRelevancyMetric, ContextualPrecisionMetric,
                              ContextualRecallMetric, ContextualRelevancyMetric,
                              FaithfulnessMetric)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from langchain_groq import ChatGroq

load_dotenv()

HERE = Path(__file__).resolve().parent
JUDGE = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")
THRESHOLD = 0.7
METRICS = [AnswerRelevancyMetric, FaithfulnessMetric, ContextualRelevancyMetric,
           ContextualPrecisionMetric, ContextualRecallMetric]


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self):
        self.model = ChatGroq(model=JUDGE, temperature=0, max_retries=8,
                              api_key=os.environ["GROQ_API_KEY"])

    def load_model(self):
        return self.model

    def get_model_name(self):
        return f"Groq {JUDGE}"

    def _llm(self, schema):
        if schema is None:
            return self.model
        return self.model.with_structured_output(schema, method="json_schema", strict=False)

    def generate(self, prompt, schema=None):
        result = self._llm(schema).invoke(prompt)
        return result if schema else result.content

    async def a_generate(self, prompt, schema=None):
        result = await self._llm(schema).ainvoke(prompt)
        return result if schema else result.content


def load(name, default=None):
    """Read a JSON file from the evaluation folder (see --dir)."""
    path = HERE / name
    if not path.exists():
        if default is None:
            sys.exit(f"{name} not found")
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save(name, data):
    (HERE / name).write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    global HERE
    HERE = args.dir
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is missing from .env")

    dataset = load("dataset.json")[:args.limit]
    answers = load("generated_answers.json")
    missing = [d["question"] for d in dataset if d["question"] not in answers]
    if missing:
        sys.exit(f"{len(missing)} questions have no answer. Run generate_answers.py first.")

    results = load("metric_results.json", {})
    judge = GroqJudge()
    scores = {m.__name__: [] for m in METRICS}

    for i, item in enumerate(dataset, 1):
        question = item["question"]
        saved = answers[question]
        context = saved["retrieval_context"] or ["(nothing retrieved)"]
        stamp = hashlib.sha256(json.dumps(
            [JUDGE, item["expected_answer"], saved["actual_output"], context]
        ).encode()).hexdigest()[:16]
        case = LLMTestCase(input=question, actual_output=saved["actual_output"],
                           expected_output=item["expected_answer"], retrieval_context=context)
        done = results.setdefault(question, {})
        print(f"\n[{i}/{len(dataset)}] {question}")

        for metric_class in METRICS:
            name = metric_class.__name__
            if done.get(name, {}).get("stamp") != stamp:
                metric = metric_class(threshold=THRESHOLD, model=judge, async_mode=False)
                try:
                    metric.measure(case)
                except Exception as e:
                    print(f"  {name}: FAILED ({str(e)[:150]})")
                    continue
                done[name] = {"score": metric.score, "reason": metric.reason, "stamp": stamp}
                save("metric_results.json", results)
            scores[name].append(done[name]["score"])
            print(f"  {name}: {done[name]['score']:.2f}")

    summary = {
        name: {"average_score": round(sum(s) / len(s), 4),
               "passed": sum(x >= THRESHOLD for x in s),
               "completed_questions": len(s), "total_questions": len(dataset)}
        for name, s in scores.items() if s
    }
    save("evaluation_summary.json", summary)
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()