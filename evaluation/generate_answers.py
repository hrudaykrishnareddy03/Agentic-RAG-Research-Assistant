"""Answer the dataset questions with the real app pipeline (documents only, no web).

  Add --dir evaluation/large to use the PDF and dataset in another folder.

  python evaluation/generate_answers.py --retrieval-only   # hit rate at k=4 and 8, no API key
  python evaluation/generate_answers.py                    # also generate answers (Gemini)
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import agent  # noqa: E402
import library  # noqa: E402


def norm(text):
    return re.sub(r"\s+", " ", text).lower().strip()


def is_hit(source, chunks):
    """True if one retrieved chunk holds at least half of the source passage."""
    source = norm(source)
    pieces = [source[i:i + 80] for i in range(0, max(len(source) - 80, 1), 80)]
    return any(sum(p in norm(c) for p in pieces) >= len(pieces) / 2 for c in chunks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--dir", type=Path, default=HERE)
    args = parser.parse_args()
    DATASET = args.dir / "dataset.json"
    ANSWERS = args.dir / "generated_answers.json"
    PDF = args.dir / "research.pdf"
    library.MAX_PAGES = 1000  # evaluate the whole PDF, not only the app's page limit

    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    sid = library.new_session()
    session = library.get_session(sid)
    print(f"Indexed {library.add_pdf(session, PDF.name, str(PDF))} chunks")

    for k in (4, 8):
        missed = [i for i, item in enumerate(dataset, 1)
                  if not is_hit(item["source_context"],
                                [d.page_content for d in
                                 library.search_library(session, item["question"], k=k)])]
        print(f"hit@{k}: {len(dataset) - len(missed)}/{len(dataset)}  missed: {missed}")
    if args.retrieval_only:
        return

    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("GOOGLE_API_KEY is missing from .env")

    # record the chunks the agent actually retrieves
    retrieved = []
    search = agent.search_library

    def recording_search(s, query):
        docs = search(s, query)
        retrieved.extend(d.page_content for d in docs)
        return docs

    agent.search_library = recording_search

    answers = {}
    for i, item in enumerate(dataset, 1):
        question = item["question"]
        print(f"[{i}/{len(dataset)}] {question}")
        retrieved.clear()
        session["history"], session["evidence"] = [], []  # each question stands alone
        try:
            for event in agent.run_turn(session, question, key, True, False):
                if event[0] == "final":
                    answer = event[1]
        except Exception as e:
            sys.exit(f"Stopped: {agent.friendly_error(e)}\n{e}")
        chunks = list(dict.fromkeys(retrieved))
        answers[question] = {"actual_output": answer, "retrieval_context": chunks,
                             "retrieval_hit": is_hit(item["source_context"], chunks)}
        ANSWERS.write_text(json.dumps(answers, indent=4, ensure_ascii=False), encoding="utf-8")

    hits = sum(a["retrieval_hit"] for a in answers.values())
    print(f"Saved {len(answers)} answers. Agent retrieved the source passage for {hits}.")


if __name__ == "__main__":
    main()