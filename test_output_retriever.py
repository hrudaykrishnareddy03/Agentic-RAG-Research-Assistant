import json
from pathlib import Path

from dotenv import load_dotenv

from agent import agent


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
TEST_FILE = BASE_DIR / "test_questions.json"
EVAL_FILE = BASE_DIR / "eval_data3.json"


def get_text(content):
    # Gemini can return a string or a list of blocks
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return content


with open(TEST_FILE, "r", encoding="utf-8") as file:
    test_questions = json.load(file)

print(f"Loaded {len(test_questions)} test questions.")

eval_data = []

for index, item in enumerate(test_questions, start=1):
    question = item["question"]
    print(f"\nQuestion {index}/{len(test_questions)}: {question}")

    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]}
        )

        answer = ""
        contexts = []

        for message in result["messages"]:
            if message.type == "ai" and not message.tool_calls:
                answer = get_text(message.content)

            if message.type == "tool" and message.name == "retrieve_from_pdf":
                text = get_text(message.content)
                if text.strip():
                    contexts.append(text)

        if not answer or not contexts:
            print("Skipped: no answer or PDF tool not called.")
            continue

        eval_data.append({
            "user_input": question,
            "reference": item["ground_truth"],
            "response": answer,
            "retrieved_contexts": contexts
        })
        print("Done.")

    except Exception as error:
        print(f"Error: {error}")

with open(EVAL_FILE, "w", encoding="utf-8") as file:
    json.dump(eval_data, file, indent=4, ensure_ascii=False)

print(f"\nSaved {len(eval_data)} of {len(test_questions)} records to {EVAL_FILE}")