---
title: ResearchPilot
sdk: gradio
app_file: app.py
---

# ResearchPilot – Agentic RAG Research Assistant

ResearchPilot is an AI-powered research assistant that helps users find answers from uploaded PDF documents or external web sources.

The application uses an agent-based workflow to decide how to retrieve information based on the user's question. When a PDF is provided, it retrieves relevant content from the document. When document-based information is unavailable, it uses web search to gather additional context.

The generated response is then checked against the retrieved evidence to improve its reliability and reduce unsupported claims.

## Live Demo

Try the application: https://huggingface.co/spaces/hrudaykrishna/researchpilot

## Features

- **PDF-based Question Answering:** Upload a PDF and ask questions about its contents.
- **Agentic Retrieval:** Uses a LangChain agent to select the appropriate retrieval approach.
- **Semantic Search:** Converts document chunks into embeddings and retrieves relevant information using ChromaDB.
- **Web Search:** Uses Tavily to retrieve external information when needed.
- **Answer Generation:** Uses Google Gemini to generate responses based on the retrieved context.
- **Response Verification:** Includes a critic step that checks whether the generated answer is supported by the retrieved evidence.
- **Source References:** Provides citations and references to help users trace the information behind an answer.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Interface | Gradio |
| LLM | Google Gemini |
| Agent Framework | LangChain |
| Vector Database | ChromaDB |
| Embedding Model | MiniLM |
| Web Search | Tavily |
| Deployment | Hugging Face Spaces |

## How It Works

The application follows a retrieval and answer-generation workflow.

1. The user enters a question and can optionally upload a PDF.
2. The agent determines the appropriate retrieval approach.
3. If a PDF is provided, the document is processed and divided into smaller chunks.
4. MiniLM generates embeddings for the document chunks, which are stored in ChromaDB.
5. The system retrieves relevant information from the vector database.
6. If external information is required, Tavily is used for web search.
7. Google Gemini generates an answer using the retrieved context.
8. A critic step evaluates whether the generated claims are supported by the available evidence.
9. The final response is returned with relevant references.

## Project Structure

```text
Agentic-RAG-Research-Assistant/
│
├── app.py
├── rag_pipeline.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
│
└── assets/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/hrudaykrishnareddy03/Agentic-RAG-Research-Assistant.git

cd Agentic-RAG-Research-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment.

Windows:

```powershell
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

The application requires a Google Gemini API key and a Tavily API key for web search.

- Enter your Gemini API key through the application interface.
- Configure `TAVILY_API_KEY` as an environment variable.

Create a `.env` file:

```env
TAVILY_API_KEY=your_tavily_api_key
```

On Hugging Face Spaces, configure the Tavily key using the Space secrets settings.

API keys should not be committed to the repository.

### 5. Run the application

```bash
python app.py
```

Open the following address in your browser:

```text
http://localhost:7860
```

## What I Learned

Building ResearchPilot helped me understand how different components of a RAG application work together.

Some of the key areas I worked on include:

- Building document ingestion and retrieval pipelines.
- Working with embedding models and vector databases.
- Integrating LLMs with external tools.
- Implementing agent-based retrieval workflows.
- Improving answer reliability through evidence verification.
- Deploying an AI application using Hugging Face Spaces.

## Author

**Hruday Krishna Reddy Banka**

B.Tech Computer Science and Engineering

GitHub: https://github.com/hrudaykrishnareddy03

Project Demo: https://huggingface.co/spaces/hrudaykrishna/researchpilot
