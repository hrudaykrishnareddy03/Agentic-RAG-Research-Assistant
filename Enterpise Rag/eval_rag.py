import json
import sys
from rag_core import HybridRetriever, chunk_documents

# Minimum quality gates (fail the PR if we regress)
MIN_HIT_RATE = 0.80
MIN_MRR = 0.70


def main():
    docs = [
        {"source": "billing.md", "text": "Annual plans include a 30-day refund window from purchase date. Refunds require ticket ID BILL-404."}
    ]
    chunks = chunk_documents(docs, chunk_size=80, overlap=10)
    retriever = HybridRetriever(chunks)

    with open("eval_dataset.json") as f:
        dataset = json.load(f)

    answerable_cases = [d for d in dataset if d["expected_answerable"]]
    hits = 0
    reciprocal_ranks = []

    for item in answerable_cases:
        results = retriever.retrieve(item["query"], top_k_each=5, final_k=3)
        retrieved_ids = [c.chunk_id for c in results]
        expected = set(item["expected_chunk_ids"])

        if any(cid in expected for cid in retrieved_ids):
            hits += 1

        rr = 0.0
        for rank, cid in enumerate(retrieved_ids, start=1):
            if cid in expected:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    hit_rate = hits / max(1, len(answerable_cases))
    mrr = sum(reciprocal_ranks) / max(1, len(answerable_cases))

    print(f"Hit@3: {hit_rate:.2f} (gate >= {MIN_HIT_RATE:.2f})")
    print(f"MRR@3: {mrr:.2f} (gate >= {MIN_MRR:.2f})")

    if hit_rate < MIN_HIT_RATE or mrr < MIN_MRR:
        print("FAIL: RAG retrieval regressed below CI gate.")
        sys.exit(1)
    print("PASS: RAG retrieval cleared CI gate.")


if __name__ == "__main__":
    main()