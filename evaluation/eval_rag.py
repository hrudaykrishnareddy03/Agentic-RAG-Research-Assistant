
import os
import json

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric
)


# --------------------------------------------------
# 1. Environment configuration
# --------------------------------------------------

load_dotenv()

DATASET_PATH = "evaluation/dataset.json"
ANSWERS_PATH = "evaluation/generated_answers.json"
RESULTS_PATH = "evaluation/metric_results.json"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from .env")


# --------------------------------------------------
# 2. Custom Groq model for DeepEval
# --------------------------------------------------

class GroqJudge(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
            api_key=GROQ_API_KEY
        )

    def load_model(self):
        return self.model

    def get_model_name(self):
        return "Groq GPT-OSS 120B"

    def generate(self, prompt: str, schema=None):

        if schema is not None:
            structured_model = self.model.with_structured_output(
                schema,
                method="json_schema",
                strict=False
            )

            return structured_model.invoke(prompt)

        response = self.model.invoke(prompt)
        return response.content

    async def a_generate(self, prompt: str, schema=None):

        if schema is not None:
            structured_model = self.model.with_structured_output(
                schema,
                method="json_schema",
                strict=False
            )

            return await structured_model.ainvoke(prompt)

        response = await self.model.ainvoke(prompt)
        return response.content


# --------------------------------------------------
# 3. Load evaluation dataset
# --------------------------------------------------

print("Loading evaluation dataset...")

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

# Evaluate first 6 questions
dataset = dataset[:6]

print(f"Total questions selected: {len(dataset)}")


# --------------------------------------------------
# 4. Load previously generated answers
# --------------------------------------------------

print("\nLoading saved answers...")

if not os.path.exists(ANSWERS_PATH):
    raise FileNotFoundError(
        "generated_answers.json not found. "
        "Generate answers before running evaluation."
    )

with open(ANSWERS_PATH, "r", encoding="utf-8") as file:
    saved_answers = json.load(file)


# --------------------------------------------------
# 5. Create DeepEval test cases
# --------------------------------------------------

test_cases = []

for index, item in enumerate(dataset):

    question = item["question"]

    if question not in saved_answers:
        raise ValueError(
            f"Missing generated answer for question: {question}"
        )

    saved_item = saved_answers[question]

    actual_answer = saved_item["actual_output"]
    retrieval_context = saved_item["retrieval_context"]

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        expected_output=item["expected_answer"],
        retrieval_context=retrieval_context
    )

    test_cases.append(test_case)

    print(f"Loaded answer {index + 1}/{len(dataset)}")


# --------------------------------------------------
# 6. Initialize Groq judge
# --------------------------------------------------

print("\nInitializing Groq evaluation model...")

judge_model = GroqJudge()

print("Groq judge initialized successfully.")


# --------------------------------------------------
# 7. Define evaluation metrics
# --------------------------------------------------

metrics = [

    AnswerRelevancyMetric(
        threshold=0.7,
        model=judge_model,
        async_mode=False
    ),

    FaithfulnessMetric(
        threshold=0.7,
        model=judge_model,
        async_mode=False
    ),

    ContextualRelevancyMetric(
        threshold=0.7,
        model=judge_model,
        async_mode=False
    ),

    ContextualPrecisionMetric(
        threshold=0.7,
        model=judge_model,
        async_mode=False
    ),

    ContextualRecallMetric(
        threshold=0.7,
        model=judge_model,
        async_mode=False
    )
]


# --------------------------------------------------
# 8. Load previous evaluation results
# --------------------------------------------------

if os.path.exists(RESULTS_PATH):

    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        metric_results = json.load(file)

    print("\nPrevious evaluation results loaded.")

else:
    metric_results = {}


# --------------------------------------------------
# 9. Run sequential evaluation with checkpointing
# --------------------------------------------------

print("\nStarting Groq-based DeepEval evaluation...")

for index, test_case in enumerate(test_cases):

    question = test_case.input

    print(f"\n{'=' * 55}")
    print(f"Test case {index + 1}/{len(test_cases)}")
    print("Question:", question)

    if question not in metric_results:
        metric_results[question] = {}

    for metric in metrics:

        metric_name = metric.__class__.__name__

        # Skip completed metrics
        if metric_name in metric_results[question]:

            print(f"\nSkipping {metric_name} - already completed")
            continue

        print(f"\nRunning {metric_name}...")

        try:

            # Synchronous evaluation using Groq
            metric.measure(test_case)

            score = metric.score
            reason = metric.reason

            metric_results[question][metric_name] = {
                "score": score,
                "reason": reason
            }

            # Save after every successful metric
            with open(RESULTS_PATH, "w", encoding="utf-8") as file:

                json.dump(
                    metric_results,
                    file,
                    indent=4,
                    ensure_ascii=False,
                    default=str
                )

            print(f"Score: {score}")
            print(f"Reason: {reason}")

        except Exception as error:

            print(f"\nError during {metric_name}: {error}")
            print("Completed results have been saved.")
            print("Fix the issue and rerun the script to resume.")

            raise


# --------------------------------------------------
# 10. Calculate average metric scores
# --------------------------------------------------

print("\n" + "=" * 55)
print("FINAL EVALUATION SUMMARY")
print("=" * 55)

metric_averages = {}

for metric in metrics:

    metric_name = metric.__class__.__name__

    scores = []

    for question in metric_results:

        result = metric_results[question].get(metric_name)

        if result and isinstance(result.get("score"), (int, float)):
            scores.append(result["score"])

    if scores:

        average = sum(scores) / len(scores)

        metric_averages[metric_name] = {
            "average_score": round(average, 4),
            "completed_questions": len(scores)
        }

        print(
            f"{metric_name}: "
            f"{average:.4f} ({len(scores)} questions)"
        )


# --------------------------------------------------
# 11. Save final summary
# --------------------------------------------------

SUMMARY_PATH = "evaluation/evaluation_summary.json"

with open(SUMMARY_PATH, "w", encoding="utf-8") as file:

    json.dump(
        metric_averages,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nEvaluation completed!")
print(f"Detailed results: {RESULTS_PATH}")
print(f"Average scores: {SUMMARY_PATH}")
