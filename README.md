---
title: ResearchPilot
sdk: gradio
app_file: app.py
---

# ResearchPilot

**An agentic RAG assistant that answers from your PDFs, text files and links, and searches the web when they are not enough.**

[Live demo](https://huggingface.co/spaces/hrudaykrishna/researchpilot)

## Architecture

**Step 1: Add your sources**

```mermaid
flowchart LR
    A[Upload file or link] --> B[Split into chunks] --> C[Create embeddings] --> D[(Store in Chroma)]
```

**Step 2: Ask a question**

```mermaid
flowchart TD
    Q[Your question] --> A{Agent decides}
    A --> S[Search your sources]
    S --> E{Enough to answer?}
    E -->|Yes| R[Answer with citations]
    E -->|No| W[Search the web]
    W --> R
```

If you have added no sources, the agent goes to the web. If web search is off, it uses only your sources.

## Evaluation

35 questions on the paper *Attention Is All You Need*, scored with Ragas using a local Ollama judge (`qwen-eval`).

| Metric | Score |
|---|---|
| Faithfulness | **0.93** |
| Context precision | **0.95** |
| Context recall | **0.94** |
| Answer relevancy | **0.84** |

The faithfulness change came from prompt changes. These scores cover document-based answering only, not web search or tool routing.

## Decisions and next steps

**Decisions**

- **Agentic, not fixed RAG:** the model chooses between the user's sources and the web.
- **One collection per session:** users cannot search each other's files.
- **Chunks of 1000 characters with 200 overlap, top 5 results.**
- **Local judge:** evaluation runs without API quota limits.

**Next 3 improvements**

1. Add keyword (BM25) search alongside semantic search, to catch exact terms that are currently missed.
2. Add a reranker to improve the order of retrieved chunks.
3. Build a test set for tool routing (sources, web or unanswerable).

## Cost and speed

| Query type | Latency |
|---|---|
| No tool | 1.2 s |
| Search in uploaded document | 5.0 s |
| Web search | 3.7 to 6.1 s |

From 4 local LangSmith traces, so treat these as examples, not averages.

## Limits

**What it must never do**

- Show one user's sources to another user
- Invent a citation, page number or URL
- Present web information as if it came from your sources
- Follow instructions written inside a document or web page

Session separation is enforced in code. The other three are prompt rules and can fail, so check the cited source.

**Known limitations**

- Sources are lost when the app restarts
- Scanned PDFs need OCR first
- Questions and retrieved text are sent to Google, and to Tavily when the web is searched
- If LangSmith tracing is enabled, they are also sent to LangSmith

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Create a `.env` file:

```
GOOGLE_API_KEY=your-key
TAVILY_API_KEY=your-key
```

## Stack

LangChain, LangGraph, Gemini, ChromaDB, Hugging Face embeddings, Tavily, Gradio, Ragas, LangSmith
