from functools import lru_cache
from typing import List
from uuid import uuid4

from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from tavily import TavilyClient

from config import (
    GOOGLE_API_KEY,
    TAVILY_API_KEY,
    GEMINI_MODEL,
    HF_EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RETRIEVAL_K,
    MAX_WEB_RESULTS,
)


class CriticVerdict(BaseModel):
    """Structured output from the evidence critic."""

    is_supported: bool = Field(
        description="True only when the material factual claims are supported by the evidence."
    )
    unsupported_claims: List[str] = Field(
        default_factory=list,
        description="Material claims that are missing evidence or contradict the evidence.",
    )
    safe_answer: str = Field(
        description=(
            "A corrected answer using only supported information. "
            "If evidence is insufficient, explicitly say so."
        )
    )
    reasoning: str = Field(
        description="Brief explanation of the verification decision."
    )


@lru_cache(maxsize=1)
def get_embeddings():
    """Load the Hugging Face sentence-transformer once per app process."""
    return HuggingFaceEmbeddings(
        model_name=HF_EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_llm():
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.1,
        max_retries=2,
    )


def _message_to_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _build_pdf_retriever(pdf_path):
    """Load, split, embed, and index the uploaded PDF for this request."""
    pages = PyPDFLoader(pdf_path).load()
    pages = [page for page in pages if page.page_content.strip()]
    if not pages:
        raise ValueError("The uploaded PDF contains no extractable text.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("Could not create text chunks from the uploaded PDF.")

    # An in-memory Chroma collection is sufficient for a per-upload session.
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=f"researchpilot_{uuid4().hex}",
    )
    return vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})


def _format_sources(sources):
    if not sources:
        return "No external or document sources were successfully retrieved."

    lines = ["### Sources"]
    for source in sources:
        label = source["label"]
        title = source["title"]
        location = source.get("location", "")
        url = source.get("url", "")
        if url:
            lines.append(f"- **[{label}] {title}** — {location} ([open source]({url}))")
        else:
            lines.append(f"- **[{label}] {title}** — {location}")
    return "\n".join(lines)


def answer_question(question: str, pdf_path: str = None) -> str:
    """
    Run the agent, collect its evidence, then make one separate critic call.

    If a PDF is supplied, the agent can retrieve from it and use web search
    when document evidence is insufficient. Without a PDF, web search is used.
    """
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is not configured.")
    if not TAVILY_API_KEY:
        raise RuntimeError("TAVILY_API_KEY is not configured.")

    llm = get_llm()
    tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

    retrieved_evidence = []
    sources = []
    source_keys = {}

    def register_source(key, title, location="", url=""):
        if key in source_keys:
            return source_keys[key]
        label = f"S{len(sources) + 1}"
        source_keys[key] = label
        sources.append(
            {
                "label": label,
                "title": title,
                "location": location,
                "url": url,
            }
        )
        return label

    tools = []

    if pdf_path:
        retriever = _build_pdf_retriever(pdf_path)

        @tool
        def retrieve_from_pdf(query: str) -> str:
            """Search the user-uploaded PDF and return relevant passages with page citations."""
            docs = retriever.invoke(query)
            if not docs:
                return "No relevant passages were found in the uploaded PDF."

            results = []
            for doc in docs:
                page_number = int(doc.metadata.get("page", 0)) + 1
                start_index = doc.metadata.get("start_index", "")
                key = ("pdf", page_number, start_index, doc.page_content[:80])
                label = register_source(
                    key=key,
                    title="Uploaded PDF",
                    location=f"Page {page_number}",
                )
                passage = doc.page_content.strip()
                retrieved_evidence.append(
                    f"[{label}] Uploaded PDF, page {page_number}:\n{passage}"
                )
                results.append(f"[{label}] Page {page_number}\n{passage}")

            return "\n\n".join(results)

        tools.append(retrieve_from_pdf)

    @tool
    def web_search(query: str) -> str:
        """Search the web for relevant information and return snippets with source URLs."""
        response = tavily_client.search(
            query=query,
            max_results=MAX_WEB_RESULTS,
            search_depth="advanced",
            include_answer=False,
        )
        results = response.get("results", [])
        if not results:
            return "The web search did not return relevant results."

        formatted = []
        for item in results:
            url = item.get("url", "")
            title = item.get("title") or url or "Web result"
            content = item.get("content", "")
            key = ("web", url)
            label = register_source(
                key=key,
                title=title,
                location=url,
                url=url,
            )
            retrieved_evidence.append(
                f"[{label}] {title}\nURL: {url}\nEvidence: {content}"
            )
            formatted.append(
                f"[{label}] {title}\nURL: {url}\nSnippet: {content}"
            )

        return "\n\n".join(formatted)

    tools.append(web_search)

    if pdf_path:
        tool_instructions = (
            "A PDF was uploaded. First use retrieve_from_pdf for document-related "
            "questions. If the PDF does not contain enough evidence, use web_search "
            "to supplement the answer. Clearly distinguish PDF evidence from web evidence."
        )
    else:
        tool_instructions = (
            "No PDF was uploaded. Use web_search to research the question. "
            "Do not invent sources or pretend to have searched if the tool fails."
        )

    system_prompt = f"""
You are ResearchPilot AI, a careful research assistant.

{tool_instructions}

Rules:
1. Use the available tools to gather evidence before answering.
2. Base factual claims on retrieved evidence.
3. Cite claims inline using the exact source labels, such as [S1] or [S2].
4. Never invent citations, page numbers, URLs, quotations, or facts.
5. If evidence is insufficient or sources disagree, say so explicitly.
6. Separate facts from reasonable interpretation.
7. Provide a clear, structured answer with useful headings when appropriate.
8. Do not claim that a statement is verified merely because it sounds plausible.
"""

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    agent_result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]}
    )
    messages = agent_result.get("messages", [])
    draft = ""
    for message in reversed(messages):
        if getattr(message, "type", "") == "ai" and getattr(message, "content", None):
            draft = _message_to_text(message.content)
            break

    if not draft:
        draft = "The research agent did not produce an answer."

    evidence_text = "\n\n".join(retrieved_evidence)
    if not evidence_text:
        evidence_text = (
            "NO RETRIEVED EVIDENCE. The tools returned no usable passages or "
            "search results. Do not treat the draft as verified."
        )

    critic = llm.with_structured_output(CriticVerdict)
    critic_prompt = f"""
You are an independent evidence critic. Check the draft answer claim by claim.

USER QUESTION:
{question}

DRAFT ANSWER:
{draft}

RETRIEVED EVIDENCE:
{evidence_text}

Instructions:
- Check each material factual claim against the retrieved evidence.
- A claim is supported only if the evidence directly supports it.
- A source title or URL alone is not evidence for a claim.
- Do not use outside knowledge to approve a claim.
- Mark claims unsupported when evidence is absent, vague, or contradictory.
- In safe_answer, preserve supported information and remove or qualify unsupported claims.
- Preserve valid source labels such as [S1].
- If there is no usable evidence, say that the available evidence is insufficient.
- Do not invent facts or citations.
"""

    verdict = critic.invoke(critic_prompt)

    if verdict.is_supported:
        final_answer = draft
        verification = (
            "**Critic verification:** The material factual claims were supported "
            "by the retrieved evidence."
        )
    else:
        final_answer = verdict.safe_answer.strip() or (
            "The available evidence was insufficient to verify this answer."
        )
        unsupported = "\n".join(
            f"- {claim}" for claim in verdict.unsupported_claims
        ) or "- The draft contained claims that could not be verified."
        verification = (
            "**Critic verification:** Some claims were not adequately supported "
            "and were removed or qualified in the final answer.\n\n"
            f"**Flagged claims:**\n{unsupported}\n\n"
            f"**Critic note:** {verdict.reasoning}"
        )

    return (
        f"{final_answer}\n\n"
        f"---\n\n"
        f"{verification}\n\n"
        f"{_format_sources(sources)}\n\n"
        "_Disclaimer: AI-generated research may be incomplete or incorrect. "
        "Verify important claims using the original sources._"
    )
