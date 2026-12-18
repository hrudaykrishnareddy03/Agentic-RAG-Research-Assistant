---
title: ResearchPilot AI
emoji: 🔎
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
---

# ResearchPilot AI — Multi-Tool Agentic RAG Research Assistant

ResearchPilot AI answers research questions using an uploaded PDF, web search, or both. It uses a LangChain agent to select tools and a separate Gemini critic call to check the generated answer against the evidence retrieved during that request.

## Features

- Optional PDF upload and document question answering.
- PDF parsing, recursive text chunking, Hugging Face sentence embeddings, and Chroma vector search.
- Tavily web search for questions that need external information.
- Agentic tool selection: PDF retrieval first when a PDF is supplied, with web search available as a supplement.
- Separate critic verification that flags unsupported claims and produces a safer answer.
- Inline evidence labels and a source list.
- Gradio interface designed for Hugging Face Spaces.

## Architecture

```text
Question + optional PDF
        |
        v
Gradio app (app.py)
        |
        v
LangChain agent (rag_pipeline.py)
        |
        +---- PDF retrieval: PyPDFLoader -> chunks -> embeddings -> Chroma
        |
        +---- Web search: Tavily
        |
        v
Draft answer with evidence labels
        |
        v
Gemini critic (one separate verification call)
        |
        v
Verified / qualified answer + sources + disclaimer
```

## Repository files

- `app.py`: Gradio user interface.
- `config.py`: environment variables and configuration.
- `rag_pipeline.py`: PDF retrieval, web search, agent orchestration, and critic.
- `requirements.txt`: Python dependencies.
- `.env.example`: local environment-variable template.

## Run locally

Python 3.10 or newer is recommended.

1. Clone the repository:

   ```bash
   git clone https://github.com/hrudaykrishnareddy03/Agentic-RAG-Research-Assistant.git
   cd Agentic-RAG-Research-Assistant
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create `.env` from `.env.example` and add valid API keys:

   ```env
   GOOGLE_API_KEY=your_key
   TAVILY_API_KEY=your_key
   ```

5. Start the app:

   ```bash
   python app.py
   ```

## Deploy to Hugging Face Spaces

1. Create a new Space and select **Gradio** as the SDK.
2. Upload or push the repository files to the Space.
3. In Space Settings, add these secrets:
   - `GOOGLE_API_KEY`
   - `TAVILY_API_KEY`
4. The Space installs dependencies from `requirements.txt` and launches `app.py`.

Do not commit `.env` or API keys. Use Hugging Face Space Secrets for deployed credentials.

## How verification works

The critic receives the user's question, the agent's draft, and the evidence collected from the tools. It checks material claims and returns:

- whether the claims are supported,
- a list of unsupported claims,
- a safer answer limited to the retrieved evidence,
- a short explanation of its decision.

The critic is an automated check, not a guarantee of truth. Always open and inspect the original sources.

## Important implementation notes

- PDF indexing is created for each request; this avoids sharing one user's uploaded document with another user.
- The embedding model is loaded once per running app process and uses CPU inference.
- The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`.
- The app requires both Gemini and Tavily API keys in this version.
- The web tool returns search snippets and URLs; the app does not independently crawl every linked page.
- Large PDFs may take longer to process and may exceed the memory or time limits of a free Space.

## Disclaimer

ResearchPilot AI is an experimental research assistant. Its answers and critic assessments can be incomplete or wrong. Check original documents and web sources before relying on the output.
