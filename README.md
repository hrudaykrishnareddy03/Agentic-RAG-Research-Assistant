---
title: ResearchPilot
emoji: 📄
colorFrom: gray
colorTo: green
sdk: gradio
sdk_version: 6.0.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# ResearchPilot

A research assistant that answers from your PDFs and the open web, in a running conversation.

- Agent decides per question: search your documents, search the web, or answer from the conversation.
- Local embeddings (all-MiniLM-L6-v2) with ChromaDB, Tavily web search, Gemini for reasoning.
- Every answer is checked against the retrieved text, and lists the sources it consulted.
- Bring your own Gemini API key. It is used for your requests only and never stored.

Stack: Python, LangChain, Gemini, ChromaDB, Hugging Face embeddings, Tavily, Gradio.