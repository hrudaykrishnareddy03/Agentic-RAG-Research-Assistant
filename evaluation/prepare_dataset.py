import os
import json
import re
import time
import argparse
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("--dir", default=os.path.dirname(os.path.abspath(__file__)))
parser.add_argument("--samples", type=int, default=12)
args = parser.parse_args()
HERE = args.dir
PDF_PATH = os.path.join(HERE, "research.pdf")
OUTPUT_PATH = os.path.join(HERE, "dataset.json")

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    temperature=0
)

# Load PDF
loader = PyPDFLoader(PDF_PATH)
pages = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(pages)

# Select chunks spread across the document
number_of_samples = min(args.samples, len(chunks))

if number_of_samples == 0:
    raise ValueError("No text found in the PDF.")

if number_of_samples == 1:
    selected_chunks = [chunks[0]]
else:
    indexes = [
        round(i * (len(chunks) - 1) / (number_of_samples - 1))
        for i in range(number_of_samples)
    ]
    selected_chunks = [chunks[i] for i in indexes]

dataset = []

for index, chunk in enumerate(selected_chunks):

    print(f"Generating question {index + 1}/{number_of_samples}")

    prompt = f"""
    You are creating an evaluation dataset for a research paper QA system.

    Use ONLY the research passage below.

    Generate:
    1. One clear question that can be answered using this passage.
    2. One accurate reference answer based only on the passage.

    Avoid vague questions.
    The question must make sense on its own: never write "the passage",
    "the authors" or "the described experiments"; name the method or paper.
    Do not use outside knowledge.
    Do not invent facts.

    Return valid JSON only:
    {{
        "question": "...",
        "expected_answer": "..."
    }}

    RESEARCH PASSAGE:
    {chunk.page_content}
    """
    result = llm.invoke(prompt)
    time.sleep(5)  # stay under the free-tier request limit
    response = result.content

    if isinstance(response, list):
        response = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in response
        )

    response = response.strip()

    # Extract JSON
    match = re.search(r"\{.*\}", response, re.DOTALL)

    if not match:
        print("Could not parse response. Skipping.")
        continue

    try:
        item = json.loads(match.group())

        dataset.append({
            "question": item["question"],
            "expected_answer": item["expected_answer"],
            "source_context": chunk.page_content,
            "source_page": chunk.metadata.get("page", -1) + 1
        })

    except (json.JSONDecodeError, KeyError):
        print("Invalid generated item. Skipping.")

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(dataset, file, indent=4, ensure_ascii=False)

print(f"\nDataset created: {len(dataset)} questions")
print(f"Saved to: {OUTPUT_PATH}")