import os
import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from ragas.run_config import RunConfig
from ragas import evaluate, EvaluationDataset
from ragas.llms import llm_factory

from ragas.metrics import (
    Faithfulness,
    ContextPrecision,
    ContextRecall,
    AnswerRelevancy
)
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

# 1. LOAD ENVIRONMENT VARIABLES
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file")


# 2. DEFINE FILE PATHS
BASE_DIR = Path(__file__).resolve().parent

EVAL_FILE = BASE_DIR / "eval_data3.json"
RESULT_FILE = BASE_DIR / "ragas_results3.json"


# 3. LOAD EXISTING EVALUATION DATA
print("\nLoading existing evaluation data...")

if not EVAL_FILE.exists():
    raise FileNotFoundError(
        f"Evaluation data not found: {EVAL_FILE}\n"
        "Run test_output_retriever.py first."
    )

with open(EVAL_FILE, "r", encoding="utf-8") as file:
    eval_data = json.load(file)

print(f"Loaded {len(eval_data)} evaluation records.")

if not eval_data:
    raise ValueError("Evaluation dataset is empty.")



# 4. INITIALIZE OLLAMA EVALUATOR
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

evaluator_llm = llm_factory(
    "qwen-eval",
    provider="openai",
    client=client,
    max_tokens=4096
)

print("Gemini evaluator initialized.")


# 5. DEFINE RAGAS METRICS
faithfulness = Faithfulness(llm=evaluator_llm)

context_precision = ContextPrecision(llm=evaluator_llm)

context_recall = ContextRecall(llm=evaluator_llm)


answer_relevancy = AnswerRelevancy(llm=evaluator_llm, embeddings=embeddings)
# 6. CREATE EVALUATION DATASET
eval_dataset = EvaluationDataset.from_list(eval_data)

print("\nRAGAS dataset created successfully.")


# 7. RUN RAGAS EVALUATION
print("\nStarting RAGAS evaluation...")
# RATE LIMIT CONFIGURATION
run_config = RunConfig(max_workers=1, timeout=600)

results = evaluate(
    dataset=eval_dataset,
    metrics=[faithfulness, context_precision, context_recall, answer_relevancy],
    llm=evaluator_llm,
    run_config=run_config
)

# 8. DISPLAY RESULTS
print("\n" + "=" * 60)
print("RAGAS EVALUATION RESULTS")
print("=" * 60)

print(results)


# 9. SAVE RESULTS AS JSON
final_results = results.scores   # list of scores, one per question

with open(RESULT_FILE, "w") as file:
    json.dump(final_results, file, indent=4)

print("Results saved to", RESULT_FILE)