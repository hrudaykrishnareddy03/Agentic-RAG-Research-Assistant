---
title: ResearchPilot
emoji: 🔎
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# ResearchPilot

Agentic RAG research assistant. Upload PDFs and it answers from them; otherwise it searches the web. Every answer is cited and fact-checked against the retrieved evidence.

**Stack:** FastAPI, LangChain agent, Gemini, ChromaDB, MiniLM embeddings, Tavily.
Bring your own Gemini key (kept in the browser tab, never stored). Set `TAVILY_API_KEY` as a Space secret.

Run locally: `pip install -r requirements.txt` then `uvicorn main:app --port 7860`.
