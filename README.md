---
title: ResearchPilot
emoji: 🔎
colorFrom: gray
colorTo: green
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
---

# ResearchPilot

Agentic RAG research assistant built with Gradio. Upload PDFs and it answers from them; otherwise it searches the web. Every answer is cited and fact-checked against the retrieved evidence.

**Stack:** Gradio, LangChain agent, Gemini, ChromaDB, MiniLM embeddings, Tavily.

Bring your own Gemini key (typed into the page, never stored). Set `TAVILY_API_KEY` as a Space secret for web search.

Run locally: `pip install -r requirements.txt` then `python app.py` and open http://localhost:7860.